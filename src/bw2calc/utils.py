import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Union

import bw_processing as bwp
import numpy as np
from bw_processing.io_helpers import generic_directory_filesystem
from fsspec import AbstractFileSystem
from fsspec.implementations.zip import ZipFileSystem
from scipy import sparse
from scipy.sparse.linalg import splu

from bw2calc import KLU, PYPARDISO, UMFPACK
from bw2calc.errors import (
    InconsistentGlobalIndex,
    InvalidReferenceFlags,
    SharedIndicesArray,
    SolverNotAvailable,
    UnknownIndicesArray,
)

# In the order "auto" tries them; SuperLU, from scipy, is always available.
DIRECT_SOLVERS = ("pardiso", "umfpack", "klu", "superlu")
INSTALL_HINTS = {
    "pardiso": "install pypardiso (x86_64 only)",
    "umfpack": "install scikit-umfpack, e.g. from conda-forge",
    "klu": "install pyklu, e.g. with `pip install bw2calc[solvers]`",
}


def get_seed(seed=None):
    """Get valid Numpy random seed value"""
    # https://groups.google.com/forum/#!topic/briansupport/9ErDidIBBFM
    random = np.random.RandomState(seed)
    return random.randint(0, 2147483647)


def consistent_global_index(packages, matrix="characterization_matrix"):
    """The ``global_index`` of all resource groups of ``matrix``, or ``None``; raises
    ``InconsistentGlobalIndex`` if they have different values. No longer used by bw2calc,
    which filters each group with its own value (``GlobalIndexFilter``)."""
    global_list = [
        resource.get("global_index")
        for package in packages
        for resource in package.filter_by_attribute("matrix", matrix)
        .filter_by_attribute("kind", "indices")
        .resources
    ]
    if len(set(global_list)) > 1:
        raise InconsistentGlobalIndex(
            f"Multiple global index values found: {global_list}. If multiple LCIA datapackages"
            + " are present, they must use the same value for ``GLO``, the global location, in "
            + " order for filtering for site-generic LCIA to work correctly."
        )
    return global_list[0] if global_list else None


class GlobalIndexFilter:
    """A ``custom_filter`` for ``matrix_utils`` which keeps, in each resource group of
    ``matrix``, only the rows whose column is that group's own ``global_index`` (the global
    location of the project which processed it). Groups without a ``global_index`` are not
    filtered.

    Each group is filtered with its own value, so packages processed in projects whose global
    location has different ids can be used together; ``consistent_global_index`` required one
    value for all of them.

    ``matrix_utils`` calls a filter with a group's indices array only, so the filter finds the
    group by that array, and must have seen the group's package first. Give the packages to
    ``matrix_utils`` through ``through``, which registers each one as it passes::

        fltr = GlobalIndexFilter()
        MappedMatrix(packages=fltr.through(packages), custom_filter=fltr, ...)

    The packages are then iterated only once, so ``packages`` can be a generator.

    Finding the group by its array works because ``filter_by_attribute`` makes no copies, and
    because the arrays are loaded here, so that a proxy isn't loaded again (as another object)
    by a filtered package. An array which was not registered raises ``UnknownIndicesArray``,
    instead of being used unfiltered, which would add regionalized factors to the global ones.
    This happens to a group whose indices ``matrix_utils`` copies first (with ``transpose``,
    which characterization matrices don't use).

    Groups which share one indices array object (possible only for datapackages built in
    memory from the same array; arrays loaded from disk are separate objects) can't be told
    apart. Registering such an array again with a different ``global_index`` raises
    ``SharedIndicesArray``; registering it again with the same value (e.g. the same package
    twice) is fine."""

    def __init__(self, matrix: str = "characterization_matrix"):
        self.matrix = matrix
        # ``id`` of indices array: ``global_index`` of its group, or ``None``
        self.by_array: dict[int, int | None] = {}
        # Kept alive, so that their ids can't be given to other arrays
        self.arrays: list[np.ndarray] = []

    def register(self, package: bwp.DatapackageBase) -> None:
        """Load the indices arrays of ``matrix`` in ``package``, and store the ``global_index``
        of each. ``package`` must be the object given to ``matrix_utils``, or one that it was
        filtered from."""
        for resource in (
            package.filter_by_attribute("matrix", self.matrix)
            .filter_by_attribute("kind", "indices")
            .resources
        ):
            array, _ = package.get_resource(resource["name"])
            global_index = resource.get("global_index")
            if id(array) not in self.by_array:
                self.arrays.append(array)
                self.by_array[id(array)] = global_index
            elif self.by_array[id(array)] != global_index:
                raise SharedIndicesArray(
                    f"Resource `{resource['name']}` of `{self.matrix}` has `global_index` "
                    f"{global_index}, but its indices array is the same object as that of a "
                    f"group with `global_index` {self.by_array[id(array)]}. The filter finds "
                    "a group by its indices array, so it can't filter these groups with "
                    "their own values. Give each datapackage its own indices array, e.g. "
                    "`indices_array=indices.copy()`."
                )

    def through(self, packages: Iterable[bwp.DatapackageBase]) -> Iterator[bwp.DatapackageBase]:
        """Yield ``packages`` unchanged, after registering each one."""
        for package in packages:
            self.register(package)
            yield package

    def __call__(self, indices: np.ndarray) -> np.ndarray:
        try:
            index = self.by_array[id(indices)]
        except KeyError:
            raise UnknownIndicesArray(
                f"Indices array for `{self.matrix}` ({len(indices)} rows) isn't an array of the "
                "registered datapackages, so its `global_index` is unknown, and it can't be "
                "filtered to the global location. Give the datapackages to `matrix_utils` "
                "through `GlobalIndexFilter.through`; indices which `matrix_utils` copies "
                "(with `transpose`) are not supported."
            ) from None
        if index is None:
            return np.ones(len(indices), dtype=bool)
        return indices["col"] == index


def global_index_filter(packages, matrix="characterization_matrix") -> GlobalIndexFilter:
    """A ``GlobalIndexFilter`` for ``matrix`` with all ``packages`` already registered."""
    fltr = GlobalIndexFilter(matrix)
    for package in packages:
        fltr.register(package)
    return fltr


def convert_tuple_to_list(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return list(obj)
    return obj


def wrap_functional_unit(dct):
    """Transform functional units for effective logging.
    Turns ``Activity`` objects into their keys."""
    data = []
    for key, amount in dct.items():
        if isinstance(key, int):
            data.append({"id": key, "amount": amount})
        else:
            try:
                data.append({"database": key[0], "code": key[1], "amount": amount})
            except TypeError:
                data.append({"key": key, "amount": amount})
    return data


def get_datapackage(obj):
    if isinstance(obj, bwp.DatapackageBase):
        return obj
    elif isinstance(obj, AbstractFileSystem):
        return bwp.load_datapackage(obj)
    elif isinstance(obj, Path) and obj.suffix.lower() == ".zip":
        return bwp.load_datapackage(ZipFileSystem(obj))
    elif isinstance(obj, Path) and obj.is_dir():
        return bwp.load_datapackage(generic_directory_filesystem(dirpath=obj))
    elif isinstance(obj, str) and obj.lower().endswith(".zip") and Path(obj).is_file():
        return bwp.load_datapackage(ZipFileSystem(Path(obj)))
    elif isinstance(obj, str) and Path(obj).is_dir():
        return bwp.load_datapackage(generic_directory_filesystem(dirpath=Path(obj)))

    else:
        raise TypeError("Unknown input type for loading datapackage: {}: {}".format(type(obj), obj))


def utc_now() -> datetime.datetime:
    """Get current datetime compatible with Py 3.8 to 3.12"""
    if hasattr(datetime, "UTC"):
        return datetime.datetime.now(datetime.UTC)
    else:
        return datetime.datetime.utcnow()


def as_columns(array: Any) -> np.ndarray:
    """Convert ``array`` to a dense 2-d array, treating 1-d input as a single column.

    Accepts lists, NumPy arrays, and SciPy sparse matrices."""
    if sparse.issparse(array):
        array = array.toarray()
    array = np.asarray(array, dtype=float)
    if array.ndim > 2:
        raise ValueError(f"Expected 1-d or 2-d array, got {array.ndim} dimensions")
    return array.reshape(array.shape[0], -1) if array.ndim else array.reshape(1, 1)


def relative_residual(matrix: Any, solution: Any, rhs: Any) -> np.ndarray:
    """Relative residual ``||matrix @ solution - rhs|| / ||rhs||`` for each column of ``rhs``.

    Direct solvers don't always fail loudly on a singular or badly conditioned matrix; they can
    return numbers which look fine but don't solve the system. The residual costs one sparse
    matrix multiplication, so it is cheap insurance against silently wrong results.

    Columns of ``rhs`` which are all zero use the absolute residual instead, as there is nothing
    to be relative to.

    Returns a 1-d array with one value per column of ``rhs``."""
    rhs = as_columns(rhs)
    solution = as_columns(solution)
    residual = np.linalg.norm(matrix @ solution - rhs, axis=0)
    scale = np.linalg.norm(rhs, axis=0)
    return np.divide(residual, scale, out=residual.copy(), where=scale > 0)


def estimate_forward_error(
    matrix: Any, solution: Any, rhs: Any, solve: Callable[[np.ndarray], np.ndarray]
) -> np.ndarray:
    """Estimated relative forward error ``||x - matrix^-1 rhs|| / ||x||`` for each column.

    The error is estimated as ``||solve(rhs - matrix @ x)|| / ||x||``, i.e. the size of one
    step of iterative refinement, where ``solve`` solves with ``matrix``, usually with the
    factorization which gave ``solution``.

    A residual alone can't tell an accurate solution from a wrong one. In badly scaled
    matrices like ecoinvent, with entries up to 1e10, the rounding error of ``matrix @ x`` gives
    relative residuals of 1e-7 for solutions which are accurate to 1e-10. And for a nearly
    singular matrix, a direct solver returns a solution with a tiny backward error, but far
    from the true one. The correction amplifies the residual by ``matrix^-1``, as the error is,
    so it catches the second case without rejecting the first.

    Columns where ``x`` is zero have an error of zero if the correction is zero too, and
    infinity otherwise. Columns where ``x`` has a NaN or infinite entry have an error of NaN,
    whatever ``solve`` returns for their residual, so that they never pass a
    ``error <= tolerance`` check.

    Returns a 1-d array with one value per column of ``rhs``."""
    rhs = as_columns(rhs)
    solution = as_columns(solution)
    with np.errstate(invalid="ignore", over="ignore"):
        correction = as_columns(solve(rhs - matrix @ solution))
        error = np.linalg.norm(correction, axis=0)
        norm = np.linalg.norm(solution, axis=0)
        # Not `norm > 0` alone: an infinite norm would give an error of zero
        usable = np.isfinite(norm) & (norm > 0)
        return np.where(
            usable,
            error / np.where(usable, norm, 1),
            np.where(
                ~np.isfinite(norm) | np.isnan(error), np.nan, np.where(error == 0, 0.0, np.inf)
            ),
        )


def resolve_direct_solver(
    choice: str = "auto",
    *,
    pardiso: Optional[bool] = None,
    umfpack: Optional[bool] = None,
    klu: Optional[bool] = None,
) -> str:
    """The direct solver to use for ``choice``, one of ``"auto"`` or ``DIRECT_SOLVERS``.

    ``"auto"`` picks the first installed solver of PARDISO, UMFPACK, KLU, and SuperLU, which
    is always installed. Any other choice is returned as is, or raises
    ``SolverNotAvailable`` if it isn't installed.

    ``pardiso``, ``umfpack``, and ``klu`` say whether that solver is installed; ``None``
    uses ``PYPARDISO``, ``UMFPACK``, and ``KLU`` from ``bw2calc``. Modules which test for an
    installed solver with their own flags pass them here."""
    installed = {
        "pardiso": PYPARDISO if pardiso is None else pardiso,
        "umfpack": UMFPACK if umfpack is None else umfpack,
        "klu": KLU if klu is None else klu,
        "superlu": True,
    }
    if choice == "auto":
        return next(name for name in DIRECT_SOLVERS if installed[name])
    if choice not in installed:
        raise ValueError(f"Unknown direct solver {choice!r}; use 'auto' or one of {DIRECT_SOLVERS}")
    if not installed[choice]:
        raise SolverNotAvailable(
            f"The direct solver {choice!r} isn't installed; {INSTALL_HINTS[choice]}, or choose "
            "another `CalculationConfig.direct_solver`"
        )
    return choice


def lu_solver(
    matrix: Any,
    copy: bool = True,
    refine: bool = True,
    solver: str = "auto",
    transpose: bool = False,
) -> Callable[[np.ndarray], np.ndarray]:
    """Factorize the square sparse ``matrix`` ``A`` with UMFPACK, KLU, or SuperLU, and return
    a function which solves ``A x = b`` for a 1-d ``b``. Not for PARDISO, which has its own
    factorization.

    ``solver`` is ``"umfpack"``, ``"klu"``, ``"superlu"``, or ``"auto"``, the first of these
    which is installed; see ``resolve_direct_solver``. ``transpose=True`` solves
    ``A^T x = b`` instead.

    UMFPACK and SuperLU factorize ``A^T`` and solve the transposed system ``(A^T)^T x = b``,
    instead of factorizing ``A``. Both are correct, but LU factorization picks a column
    ordering to limit fill-in, and technosphere matrices have far less fill transposed. On
    ecoinvent 3.9 cutoff (21,255 x 21,255), single-threaded, factorizing ``A`` took 52 s
    with SuperLU and 3.2 s with UMFPACK, and ``A^T`` took 1.7 s and 0.3 s, with 8.6x fewer
    nonzeros in the SuperLU factors, so each solve is faster too; see
    https://github.com/brightway-lca/brightway2-calc/issues/176. ``scipy``'s ``spsolve``
    does the same with a CSR matrix, so this is also what ``LCA`` does without
    ``factorize=True``. Don't use ``scipy.sparse.linalg.factorized(A.tocsc())``, which
    factorizes ``A``. With ``transpose=True``, they factorize ``A^T`` too, and solve with it
    directly. pyklu can't solve with the transpose of its factors, so KLU factorizes ``A``,
    or ``A^T`` for ``transpose=True``; its fill-reducing ordering, AMD on the pattern of
    ``A + A^T`` in each block of the block triangular form, is the same for both.

    Matrix formats: SuperLU and UMFPACK both factorize CSC matrices, and UMFPACK fails on
    CSR; see https://github.com/brightway-lca/brightway2-calc/issues/132. The CSC form of
    ``A^T`` has the same arrays as the CSR form of ``A``, which is what ``LCA`` builds, so
    ``matrix.tocsr().T`` is CSC without any conversion. Other formats are converted to CSR
    first. KLU always gets its own CSC copy, with int32 indices.

    :param copy: UMFPACK reads the matrix again in each solve for iterative refinement, so
        by default it gets a copy of ``matrix``. Pass ``False`` for a matrix which is never
        changed after this call, to skip that copy. No copy is needed, or made, if ``refine``
        is ``False``, or with SuperLU or KLU.
    :param refine: UMFPACK's iterative refinement (two steps by default) is most of each
        solve. ``False`` skips it, which is about 3x faster with reference BLAS or OpenBLAS
        but can lose accuracy on badly scaled matrices; see
        https://github.com/brightway-lca/brightway2-calc/issues/184. Ignored by SuperLU and
        KLU, which don't refine."""
    if solver == "pardiso":
        raise ValueError("`lu_solver` doesn't factorize with PARDISO")
    solver = resolve_direct_solver(solver, pardiso=False)
    if solver == "klu":
        return _klu_solver(matrix.T if transpose else matrix)

    # CSC, and a view on `matrix`'s arrays if it is CSR.
    transposed = matrix.tocsr().T
    if transposed.dtype != np.float64 or not transposed.has_canonical_format:
        # Both solvers need float64 values and sorted indices without duplicates, and
        # `splu` sorts in place, which through the view would reorder the arrays of
        # `matrix` too. `IterativeLCA` compares its reference copy to
        # `technosphere_matrix` array by array, so a reordered copy would never match.
        # `LCA` builds canonical float64 matrices, so this copy is for matrices from
        # elsewhere.
        transposed = transposed.astype(np.float64, copy=True)
        transposed.sum_duplicates()
        transposed.sort_indices()

    if solver == "superlu":
        # `splu` copies the values into its factors, and `solve` doesn't read the matrix
        # again, so changes to `matrix` afterwards don't matter.
        factorization = splu(transposed)
        trans = "N" if transpose else "T"
        return lambda b: factorization.solve(b, trans=trans)

    import scikits.umfpack as umfpack  # noqa: PLC0415

    # UMFPACK reads the matrix again in each solve, for iterative refinement, so it needs
    # a copy unless the caller promises not to change `matrix`: Monte Carlo and
    # `IterativeLCA` edit `technosphere_matrix` in place. The conversions above, or
    # `tocsr()` for a non-CSR input, may already have made one. Without refinement, `solve`
    # only reads the factors, so there is nothing to protect.
    if copy and refine and np.may_share_memory(transposed.data, matrix.data):
        transposed = transposed.copy()
    # Always the 64-bit index family "dl", as `scipy` does, never "di" for int32 indices:
    # the 32-bit variant sizes its workspace in int32 and ran out of memory on a
    # 13k x 13k matrix; see scipy/scipy#8278. Convert the indices by assignment: the
    # sparse constructors downcast int64 indices to int32 when they fit.
    transposed.indices = transposed.indices.astype(np.int64)
    transposed.indptr = transposed.indptr.astype(np.int64)
    context = umfpack.UmfpackContext("dl")
    if not refine:
        context.control[umfpack.UMFPACK_IRSTEP] = 0
    context.numeric(transposed)
    # `UMFPACK_At` solves with the transpose of the factorized `A^T`, i.e. `A`.
    system = umfpack.UMFPACK_A if transpose else umfpack.UMFPACK_At

    def solve(b: np.ndarray) -> np.ndarray:
        # Ignoring warnings as `scipy` does; see scipy/scipy#16523.
        with np.errstate(divide="ignore", invalid="ignore"):
            return context.solve(system, transposed, b, autoTranspose=False)

    return solve


def no_pardiso_refinement(solver: Any) -> None:
    """Turn off PARDISO's iterative refinement for later solves with ``solver``, a
    ``pypardiso.PyPardisoSolver`` which has already factorized a matrix.

    pypardiso leaves ``iparm`` at 0, so MKL uses its defaults, up to two refinement steps
    among them, and writes them back into ``iparm`` on the first call. This keeps those
    values (``iparm[0] = 1``) but sets the maximum number of steps, ``iparm[7]``, to 0.
    From MKL 2025.1 on, PARDISO then takes no step. Older versions still take up to two when
    pivots were perturbed (``iparm[13] > 0``); in MKL 2024 and older, 0 is also the default."""
    solver.iparm[0] = 1
    solver.iparm[7] = 0


def _klu_solver(matrix: Any) -> Callable[[np.ndarray], np.ndarray]:
    """Factorize ``matrix`` with KLU (pyklu), and return a function which solves
    ``matrix @ x = b`` for a 1-d or 2-d ``b``."""
    from PyKLU import Klu  # noqa: PLC0415

    # pyklu needs a `csc_matrix`, not a `csc_array`, with int32 indices, and KLU doesn't
    # accept duplicate entries. A copy, so that none of this changes `matrix`; KLU copies
    # the values into its factors, so later changes to `matrix` don't matter either.
    csc = sparse.csc_matrix(matrix, dtype=np.float64, copy=True)
    csc.sum_duplicates()
    if max(csc.nnz, csc.shape[0]) > np.iinfo(np.int32).max:
        raise ValueError("KLU (pyklu) only supports matrices with int32 indices")
    csc.indices = csc.indices.astype(np.int32)
    csc.indptr = csc.indptr.astype(np.int32)
    factorization = Klu(csc)

    # pyklu doesn't report a failed factorization, e.g. of a singular matrix: each solve
    # then prints "klu_solve failed" and returns `b` unchanged. A failed solve leaves a
    # random `b` exactly as it was; a successful one only does if `A b = b`.
    if csc.shape[0]:
        probe = np.random.default_rng(42).random(csc.shape[0])
        if np.array_equal(factorization.solve(probe), probe) and not np.allclose(
            csc @ probe, probe
        ):
            raise RuntimeError("KLU couldn't factorize the matrix; it is probably singular")

    return factorization.solve


def reference_entries(mapped_matrix) -> tuple:
    """Return the matrix ``(rows, cols)`` of the entries flagged as reference (production)
    exchanges in the ``reference_array`` resources of ``mapped_matrix``'s groups.

    Uses ``row_masked`` and ``col_masked``, which are aligned with the flags, and not
    ``row_matrix`` and ``col_matrix``, which aren't once duplicates are aggregated. The
    same entry can appear more than once."""
    rows, cols = [], []
    for group in mapped_matrix.groups:
        if group.empty or not group.has_reference:
            continue
        flags = np.asarray(group.reference_current, dtype=bool)
        rows.append(group.row_masked[flags])
        cols.append(group.col_masked[flags])
    if not rows:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.concatenate(rows).astype(np.int64), np.concatenate(cols).astype(np.int64)


def production_pivot_map(rows: np.ndarray, cols: np.ndarray, shape: tuple) -> np.ndarray:
    """Return the pivot map ``p``, where ``p[j]`` is the row of the reference product of
    column ``j``, from the reference exchange entries ``(rows, cols)``.

    Raises ``InvalidReferenceFlags`` unless ``p`` is a permutation: every column has
    reference entries in exactly one row, and no two columns share a row."""
    n_rows, n_cols = shape
    if n_rows != n_cols:
        raise InvalidReferenceFlags(f"Technosphere matrix is not square: {shape}")
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    # The flags are read from `technosphere_mm`, but `technosphere_matrix` can have been
    # replaced by a smaller matrix since.
    if len(rows) and (
        rows.min() < 0 or cols.min() < 0 or rows.max() >= n_rows or cols.max() >= n_cols
    ):
        raise InvalidReferenceFlags(f"Reference exchange entries don't fit a {shape} matrix")
    # Unique (col, row) pairs as integer keys; `np.unique(..., axis=1)` sorts void
    # records, which is much slower.
    pair_cols, pair_rows = np.divmod(np.unique(cols * n_rows + rows), n_rows)
    rows_per_col = np.bincount(pair_cols, minlength=n_cols)
    unique = rows_per_col[pair_cols] == 1
    pivot_rows = np.full(n_cols, -1, dtype=np.int64)
    pivot_rows[pair_cols[unique]] = pair_rows[unique]

    missing = int((rows_per_col == 0).sum())
    conflicting = int((rows_per_col > 1).sum())
    paired = pivot_rows[pivot_rows >= 0]
    shared = int((np.unique(paired, return_counts=True)[1] > 1).sum())
    problems = [
        message.format(count)
        for count, message in [
            (missing, "{:,} columns have no reference exchange"),
            (conflicting, "{:,} columns have reference exchanges in several rows"),
            (shared, "{:,} rows are the reference product of several columns"),
        ]
        if count
    ]
    if problems:
        raise InvalidReferenceFlags(
            "Reference exchange flags cover {:,} of {:,} columns: {}".format(
                len(paired), n_cols, "; ".join(problems)
            )
        )
    return pivot_rows


class _EntryPositions:
    """Where the values of each resource group of a ``MappedMatrix`` go in ``matrix.data``.

    ``groups`` has one ``(positions, inverse, counts)`` tuple per resource group: ``positions``
    are the indices in ``matrix.data`` the group writes to, or ``None`` for an empty group. For
    a group which sums duplicates, ``positions`` are unique, ``inverse`` gives the index in
    ``positions`` of each of the group's values, and ``counts`` the number of values summed
    into each position; otherwise ``inverse`` is ``None`` and ``counts`` is 1.

    Only valid while the structure of the matrix is the same; see ``matches``."""

    def __init__(self, mapped_matrix):
        matrix = mapped_matrix.matrix
        # Copies, as these arrays can be changed in place
        self.indptr, self.indices = matrix.indptr.copy(), matrix.indices.copy()

        # Stored entries as sorted integer keys, built once for all groups
        n_cols = matrix.shape[1]
        stored_rows = np.repeat(np.arange(matrix.shape[0], dtype=np.int64), np.diff(matrix.indptr))
        keys = stored_rows * n_cols + matrix.indices.astype(np.int64)
        order = np.argsort(keys, kind="stable")
        keys = keys[order]

        def find(rows, cols):
            wanted = np.asarray(rows, dtype=np.int64) * n_cols + np.asarray(cols, dtype=np.int64)
            return order[np.searchsorted(keys, wanted)]

        self.groups = []
        for group in mapped_matrix.groups:
            if group.empty:
                self.groups.append((None, None, None))
            elif group.aggregate:
                self.groups.append(
                    np.unique(
                        find(group.row_masked, group.col_masked),
                        return_inverse=True,
                        return_counts=True,
                    )
                )
            else:
                pos = find(group.row_matrix, group.col_matrix)
                self.groups.append((pos, None, np.ones(len(pos), dtype=np.int64)))

    def matches(self, matrix) -> bool:
        """Whether ``matrix`` still stores the same entries in the same order."""
        return np.array_equal(self.indptr, matrix.indptr) and np.array_equal(
            self.indices, matrix.indices
        )


ROUND_OFF = "round-off"


def snap_cancelled_entries(
    mapped_matrix, tolerance: Union[float, str] = ROUND_OFF, positions: Any = None
) -> tuple:
    """Set the entries of ``mapped_matrix.matrix`` which cancel to round-off residue to zero.

    For example, a process making 1.0 of a product and taking back 0.7, 0.2 and 0.1 sums to
    about 1e-17 instead of 0, which no solver sees as singular. The entries stay stored, so the
    sparsity pattern doesn't change.

    An entry is compared to its *gross*, the sum of the magnitudes of the values that built it.
    With ``tolerance="round-off"``, the default, it is cancelled if its net value could be
    nothing but the round-off error of that sum: at most ``(n - 1) * eps * gross``, where ``n``
    is the number of values and ``eps`` the float64 machine epsilon. This is twice the bound
    on the error of adding ``n`` floats in any order, so a net value above it is certainly not
    zero, and is kept. An entry built from one value is never cancelled. This bound doesn't
    cover errors already in the values, such as allocation factors which were calculated
    elsewhere and don't sum to exactly one. For those, ``tolerance`` can be a float: then an
    entry is cancelled if its net value is at most ``tolerance * gross``, which for 1e-12 also
    drops real values with fewer than about four significant digits left.

    Gross and ``n`` are built the way matrix_utils builds the matrix: values of a group which
    sums duplicates (``sum_intra_duplicates``) are added up per entry, and a group whose package
    has ``sum_inter_duplicates`` adds to those of earlier groups, while one without replaces
    them. ``NaN`` values, which matrix_utils doesn't insert, are skipped. Entries with an
    infinite value are never set to zero.

    ``positions`` is the cache returned by an earlier call on the same ``mapped_matrix``, as
    the positions of each group's entries in ``matrix.data`` don't normally change between
    iterations. It is rebuilt if the stored entries of the matrix did change.

    Returns ``(rows, cols, positions)``: the matrix indices of the entries set to zero, and the
    cache for the next call. Only works on CSR matrices; other formats are left as they are."""
    if isinstance(tolerance, str) and tolerance != ROUND_OFF:
        raise ValueError(f"`tolerance` must be a number or '{ROUND_OFF}', not '{tolerance}'")
    matrix = mapped_matrix.matrix
    empty = np.array([], dtype=np.int64)
    if getattr(matrix, "format", None) != "csr":
        return empty, empty, positions

    if positions is None or not positions.matches(matrix):
        positions = _EntryPositions(mapped_matrix)

    gross = np.zeros(len(matrix.data))
    # Number of values summed into each entry
    count = np.zeros(len(matrix.data), dtype=np.int64)
    for group, (pos, inverse, counts) in zip(mapped_matrix.groups, positions.groups):
        if pos is None or not len(pos):
            continue
        values = np.abs(group.data_current)
        if inverse is not None:
            # Gross of each entry of a group which sums duplicates; much faster than
            # ``np.add.at``, and the work depends on the size of the group, not the matrix
            values = np.bincount(inverse, weights=values, minlength=len(pos))
        keep = ~np.isnan(values)
        pos, values, counts = pos[keep], values[keep], counts[keep]
        if group.package.metadata["sum_inter_duplicates"]:
            # Like ``matrix[row, col] += data`` in matrix_utils
            gross[pos] += values
            count[pos] += counts
        else:
            gross[pos] = values
            count[pos] = counts

    net = matrix.data
    if tolerance == ROUND_OFF:
        # Adding n floats in any order is off by at most (n - 1) * u * gross to first order,
        # with unit round-off u = eps / 2; using eps leaves a factor of two
        limit = np.maximum(count - 1, 0) * np.finfo(np.float64).eps * gross
    else:
        limit = tolerance * gross
    with np.errstate(invalid="ignore"):
        # An infinite value makes gross infinite too; it isn't a cancellation
        cancelled = (net != 0) & (gross > 0) & np.isfinite(gross) & (np.abs(net) <= limit)
    if not cancelled.any():
        return empty, empty, positions
    net[cancelled] = 0.0
    index = np.flatnonzero(cancelled)
    rows = np.searchsorted(matrix.indptr, index, side="right") - 1
    return rows.astype(np.int64), matrix.indices[index].astype(np.int64), positions
