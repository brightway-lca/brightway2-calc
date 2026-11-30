import warnings
from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Union

import numpy as np
import xarray
from scipy import sparse

from bw2calc import PYPARDISO, UMFPACK
from bw2calc.errors import InaccurateSolution, SolverNotAvailable
from bw2calc.fast_supply_arrays import FastSupplyArraysMixin, demands_count
from bw2calc.iterative_lca import IterativeSolverMixin
from bw2calc.multi_lca import MultiLCA
from bw2calc.utils import as_columns, estimate_forward_error, lu_solver, resolve_direct_solver

if PYPARDISO:
    from pypardiso.pardiso_wrapper import PyPardisoError, PyPardisoSolver
else:
    PyPardisoError, PyPardisoSolver = None, None

DIRECTIONS = ("auto", "forward", "adjoint")
LINEAR_SOLVERS = ("direct", "iterative", "auto")
NO_FAST_SOLVER = (
    "`FastScoresOnlyMultiLCA` only supported with PARDISO, UMFPACK, and KLU solvers, with "
    'SuperLU chosen explicitly (`CalculationConfig(direct_solver="superlu")`), or with the '
    'iterative solver in the forward direction (`linear_solver="iterative"`)'
)
SOLVER_LABELS = {"umfpack": "UMFPACK", "klu": "KLU", "superlu": "SuperLU"}
DEFAULT_DIRECTION_WARNING = """The default `direction` of `FastScoresOnlyMultiLCA` will change from "forward" to "auto" in a future release.
This calculation has more demands ({demands}) than impact category combinations ({categories}), so "auto" would use the faster adjoint direction.
The scores are the same, but the adjoint direction doesn't calculate `supply_array`.
Pass `direction="forward"` to keep the current behaviour, or `direction="auto"` to get the speedup now."""  # noqa: E501
RESIDUAL_TOLERANCE_DEPRECATED = (
    "`residual_tolerance` is deprecated, use `adjoint_max_error` instead. The adjoint solve is "
    "now checked by its estimated forward error rather than its relative residual, which "
    "rejected accurate solutions of badly scaled matrices such as ecoinvent "
    "(https://github.com/brightway-lca/brightway2-calc/issues/188)."
)
_UNSET = object()
STOCHASTIC_MATRICES = (
    "technosphere_matrix",
    "biosphere_matrix",
    "characterization_matrix",
    "normalization_matrix",
    "weighting_matrix",
)


class FastScoresOnlyMultiLCA(IterativeSolverMixin, MultiLCA, FastSupplyArraysMixin):
    """Use chunking and pre-calculate as much as possible to optimize speed for multiple LCA
    calculations.

    If using pardiso via pypardiso:

    - Feed multiple demands at once as a tensor into the solver function
    - Skip some identity checks on the technosphere matrix

    Scores can be calculated in two directions, which give the same results:

    - **forward**: solve ``A s = f`` once per demand, then multiply each supply array by the
      characterized biosphere rows ``c^T B``. Cost scales with the number of demands.
    - **adjoint**: solve the transposed system ``A^T Y = B^T C`` once per impact category (or
      normalization and weighting combination). Column ``k`` of ``Y`` is the score of one unit of
      *every* product for impact category ``k``, so the score of any demand ``f`` is ``f^T Y``.
      Cost scales with the number of impact categories, and is much faster when there are many
      more demands than impact categories, e.g. scoring every product in a database.

    The adjoint direction also stores ``product_scores``, the score of one unit of every product
    in the technosphere matrix, labelled with the integer product ids of the datapackages. It
    doesn't calculate supply arrays, so ``supply_array`` isn't available.

    Parameters
    ----------
    chunk_size : int
        Number of demands to solve at once in the forward direction with PARDISO.
    direction : str, optional
        One of ``"auto"``, ``"forward"``, or ``"adjoint"``. ``"auto"`` uses the adjoint direction
        when there are more demands than impact category combinations. The default is currently
        ``"forward"``, but will change to ``"auto"`` in a future release; a ``FutureWarning`` is
        raised if this would change the direction of a calculation. The adjoint direction
        doesn't yet support Monte Carlo or other iterated calculations (``use_arrays`` or
        ``use_distributions``); ``"auto"`` will use the forward direction in this case.
    adjoint_max_error : float, optional
        Maximum estimated relative forward error ``||y - y*|| / ||y||`` of each column of the
        adjoint solution before raising ``InaccurateSolution``; see
        :func:`~bw2calc.utils.estimate_forward_error`.
        ``None`` disables the check. Default 1e-6, as ``max_error`` of the iterative solver.
    residual_tolerance : float, optional
        Deprecated alias of ``adjoint_max_error``.
    linear_solver : str, optional
        How the forward direction solves the technosphere system: ``"direct"`` (default)
        factorizes the matrix once per calculation, and solves all demands with it;
        ``"iterative"`` solves each demand as :class:`~bw2calc.iterative_lca.IterativeLCA`
        does; ``"auto"`` uses ``"iterative"`` for Monte Carlo and other iterated
        calculations with fewer than ``iterative_demand_threshold`` demands, and
        ``"direct"`` otherwise. Not used in the adjoint direction.
    iterative_demand_threshold : int, optional
        Number of demands from which ``linear_solver="auto"`` solves directly. An iterative
        solve costs about 1/8 of a factorization on ecoinvent-sized matrices, so the default
        is 8.

    The other keyword arguments of :class:`~bw2calc.iterative_lca.IterativeLCA`, e.g.
    ``iter_solver``, ``rtol``, ``max_error``, or ``use_guess``, are accepted too, and apply
    to the iterative solver.

    Iterative solving
    -----------------

    With the iterative solver, the first solve is direct, and its factorization is kept as
    the reference factorization. The other demands on the same matrix are solved directly
    with it. In later Monte Carlo iterations, each demand is solved iteratively, with the
    preconditioner and the reference factorization shared by all demands, the forward error
    of each solution checked against the reference factorization, and the fallback stages
    of ``IterativeLCA``. With ``use_guess``, each demand starts from its own solution in the
    previous iteration, which is kept in ``guess`` (one column per demand, so a second copy
    of ``supply_array``; pass ``use_guess=False`` to save this memory with many demands).
    Failures of the iterative stages are counted per demand, so one hard demand is skipped
    without affecting the others, and if a draw needs the direct fallback, it is factorized
    once for all demands. ``solver_stats`` counts the solves done by each stage, over all
    demands.

    Call :meth:`reset_reference` to drop the reference factorization, e.g. after a rejected
    draw became the reference; the next solve is direct again, and becomes the new
    reference.

    """

    def __init__(
        self,
        *args,
        chunk_size: int = 50,
        direction: Optional[str] = None,
        adjoint_max_error: Optional[float] = 1e-6,
        residual_tolerance=_UNSET,
        linear_solver: str = "direct",
        iterative_demand_threshold: int = 8,
        **kwargs,
    ):
        # Extract chunk_size before passing to super() to avoid it being consumed
        # by MultiLCA.__init__, then manually initialize mixin attributes
        super().__init__(*args, **kwargs)
        self.set_chunk_size(chunk_size)
        self.linear_solver = linear_solver
        self.iterative_demand_threshold = iterative_demand_threshold

        self.direction = "forward" if direction is None else direction
        self._default_direction = direction is None
        self.adjoint_max_error = adjoint_max_error
        if residual_tolerance is not _UNSET:
            self.residual_tolerance = residual_tolerance

        # The iterative solver doesn't use `FastSupplyArraysMixin`
        if self.linear_solver != "iterative":
            try:
                solver = resolve_direct_solver(
                    self.calculation_config.direct_solver, pardiso=PYPARDISO, umfpack=UMFPACK
                )
            except SolverNotAvailable:
                # Raised again by the first solve
                solver = None
            if solver in SOLVER_LABELS and not self._superlu_by_default(solver):
                warnings.warn(
                    f"Using {SOLVER_LABELS[solver]} - the speedups in `FastSupplyArraysMixin` "
                    "work better when using PARDISO"
                )

    @property
    def direction(self) -> str:
        return self._direction

    @direction.setter
    def direction(self, value: str) -> None:
        if value not in DIRECTIONS:
            raise ValueError(f"Invalid direction: {value}; must be one of {DIRECTIONS}")
        if value == "adjoint":
            self._check_adjoint_supported()
        self._direction = value
        self._default_direction = False

    @property
    def linear_solver(self) -> str:
        return self._linear_solver

    @linear_solver.setter
    def linear_solver(self, value: str) -> None:
        # Not called `solver`: `_delete_solver_state` deletes a `solver` attribute.
        if value not in LINEAR_SOLVERS:
            raise ValueError(f"Invalid linear_solver: {value}; must be one of {LINEAR_SOLVERS}")
        self._linear_solver = value

    def lci(self) -> None:
        raise NotImplementedError(
            "LCI and LCIA aren't separate in `FastScoresOnlyMultiLCA`; use `next()` to calculate scores."  # noqa: E501
        )

    def lci_calculation(self) -> None:
        raise NotImplementedError(
            "LCI and LCIA aren't separate in `FastScoresOnlyMultiLCA`; use `next()` to calculate scores."  # noqa: E501
        )

    def lcia(self) -> None:
        raise NotImplementedError(
            "LCI and LCIA aren't separate in `FastScoresOnlyMultiLCA`; use `next()` to calculate scores."  # noqa: E501
        )

    def lcia_calculation(self) -> None:
        raise NotImplementedError(
            "LCI and LCIA aren't separate in `FastScoresOnlyMultiLCA`; use `next()` to calculate scores."  # noqa: E501
        )

    def build_precalculated(self) -> None:
        """Multiply the characterization, and normalization and weighting matrices if present, by
        the biosphere matrix. When done outside the calculation loop, this only needs to be done
        once for static calculations, but must be repeated when the matrices are resampled."""
        self.precalculated = self.characterization_matrices @ self.biosphere_matrix
        if hasattr(self, "normalization_matrices"):
            self.precalculated = self.normalization_matrices @ self.precalculated
        if hasattr(self, "weighting_matrices"):
            self.precalculated = self.weighting_matrices @ self.precalculated
        self.precalculated = {
            key: np.asarray(matrix.sum(axis=0)) for key, matrix in self.precalculated.items()
        }

    def after_matrix_iteration(self) -> None:
        """Rebuild ``precalculated`` after the matrices have been resampled.

        ``precalculated`` is a cache of the characterized (and normalized and weighted) biosphere
        rows, built by ``build_precalculated`` from the biosphere, characterization, normalization,
        and weighting matrices. ``calculate`` only builds it when the matrices are first loaded,
        and afterwards computes scores as ``precalculated @ supply_array`` without looking at
        those matrices again.

        During Monte Carlo, ``MultiLCA.__next__`` draws new values for every matrix and then calls
        this hook, if defined, before running the calculation. Without rebuilding here, the cache
        would still hold the values from the first iteration, and only the technosphere
        uncertainty (which enters via ``supply_array``) would be reflected in the scores.

        The rebuild is unconditional instead of checking which matrices are stochastic, as its
        cost is small compared to refactorizing the technosphere matrix in the same iteration.

        """
        # `next()` can be called before the first `calculate()`; in that case nothing was
        # resampled, and `calculate()` will load the matrices and build `precalculated` itself.
        if hasattr(self, "characterization_matrices"):
            self.build_precalculated()

    def _calculation(self) -> xarray.DataArray:
        # Calls lci_calculation() and lcia_calculation in parent class, but we don't have
        # these as separate methods, so need to override to change behaviour.
        return self.calculate()

    def build_demand_array(self, demands: Optional[dict] = None) -> None:
        """Build ``demand_matrix``, a sparse matrix with dimensions ``[demands, products]``.

        Unlike ``MultiLCA``, doesn't build a dense array for each demand, as these take a lot of
        memory when there are many demands, e.g. when scoring every product in a database. The
        forward direction makes them dense one chunk at a time, and the adjoint direction doesn't
        need them at all."""
        demands = self.demands if demands is None else demands
        self.demand_keys = list(demands)

        rows, cols, values = [], [], []
        for row, demand in enumerate(demands.values()):
            for product_id, amount in demand.items():
                rows.append(row)
                cols.append(self.product_index(product_id))
                values.append(amount)
        self.demand_matrix = sparse.csr_matrix(
            (values, (rows, cols)), shape=(len(self.demand_keys), len(self.dicts.product))
        )

    @property
    def demand_arrays(self) -> dict:
        """Dense demand arrays, as in ``MultiLCA``. Built on request from ``demand_matrix``."""
        return {
            key: self.demand_matrix[index].toarray().ravel()
            for index, key in enumerate(self.demand_keys)
        }

    def _load_datapackages(self) -> None:
        self.load_lci_data()
        self.build_demand_array()
        self.load_lcia_data()
        if self.config.get("normalizations"):
            self.load_normalization_data()
        if self.config.get("weightings"):
            self.load_weighting_data()

    def calculate(self) -> xarray.DataArray:
        """The actual LCI calculation.

        Separated from ``lci`` to be reusable in cases where the matrices are already built, e.g.
        ``redo_lci`` and Monte Carlo classes.

        """
        # Checked before loading for the direct solver, so this fails fast; `"auto"` needs
        # the loaded data to decide.
        if self.linear_solver == "direct":
            self._fast_direct_solver()

        if not hasattr(self, "technosphere_matrix"):
            self._load_datapackages()
            self.build_precalculated()

        iterative = self._use_iterative(len(self.demand_keys)) and not self._use_adjoint()
        if not iterative:
            self._fast_direct_solver()

        # The setter checks this too, but `use_arrays`, `use_distributions`, or `selective_use`
        # can be changed after the direction is set
        if self.direction == "adjoint":
            self._check_adjoint_supported()

        # Don't leave results from an earlier calculation if this one fails or changes direction
        for attr in ("_scores", "supply_array", "product_scores"):
            if hasattr(self, attr):
                delattr(self, attr)

        lcia_array = np.vstack(list(self.precalculated.values()))

        if self._default_direction and self._auto_is_adjoint():
            warnings.warn(
                DEFAULT_DIRECTION_WARNING.format(
                    demands=len(self.demand_keys), categories=len(self.precalculated)
                ),
                FutureWarning,
            )
            # Once per instance is enough
            self._default_direction = False

        if self._use_adjoint():
            scores = self._calculate_adjoint(lcia_array)
        else:
            self.supply_array = self.calculate_supply_arrays(self.demand_matrix)
            scores = lcia_array @ self.supply_array

        self._set_scores(
            xarray.DataArray(
                scores,
                coords=[[str(x) for x in self.precalculated], self.demand_keys],
                dims=["LCIA", "processes"],
            )
        )
        return self._scores

    def _is_stochastic(self) -> bool:
        """Will matrix values change between iterations?"""
        return any(any(self.check_selective_use(label)) for label in STOCHASTIC_MATRICES)

    def _auto_is_adjoint(self) -> bool:
        return not self._is_stochastic() and len(self.demand_keys) > len(self.precalculated)

    def _check_adjoint_supported(self) -> None:
        if self._is_stochastic():
            raise NotImplementedError(
                "The adjoint direction doesn't support `use_arrays` or `use_distributions` yet"
            )

    @property
    def residual_tolerance(self) -> Optional[float]:
        warnings.warn(RESIDUAL_TOLERANCE_DEPRECATED, DeprecationWarning, stacklevel=2)
        return self.adjoint_max_error

    @residual_tolerance.setter
    def residual_tolerance(self, value: Optional[float]) -> None:
        warnings.warn(RESIDUAL_TOLERANCE_DEPRECATED, DeprecationWarning, stacklevel=2)
        self.adjoint_max_error = value

    def _use_iterative(self, demands: int) -> bool:
        """Solve ``demands`` demands iteratively?"""
        if self.linear_solver == "auto":
            return self._is_stochastic() and demands < self.iterative_demand_threshold
        return self.linear_solver == "iterative"

    def calculate_supply_arrays(
        self, demands: Union[list[np.ndarray], sparse.spmatrix, sparse.sparray]
    ) -> np.ndarray:
        """Calculate supply arrays with dimensions ``[activities, demands]``, with the
        direct or iterative solver; see ``linear_solver``.

        Only the object's own ``demand_matrix`` is warm-started; other demands don't use or
        change ``guess``."""
        if self._use_iterative(demands_count(demands)):
            return self._calculate_iterative(demands)
        return super().calculate_supply_arrays(demands)

    def _calculate_iterative(self, demands) -> np.ndarray:
        supply_array = np.zeros((self.technosphere_matrix.shape[0], demands_count(demands)))
        # Warm starts and failure counts belong to the object's own demands. Without new
        # matrix values there is nothing to warm start, so don't keep a second copy of the
        # supply array.
        own = demands is getattr(self, "demand_matrix", None)
        keep_guess = own and self.use_guess and self._is_stochastic()
        guess = self.guess if keep_guess else None
        if guess is not None and guess.shape != supply_array.shape:
            # A technosphere matrix of another shape.
            guess = None

        index = 0
        # A draw which the iterative stages can't solve would otherwise be factorized
        # again for every demand.
        with self._shared_direct_factorization():
            for chunk in self._demand_chunks(demands, self.chunk_size):
                for demand in chunk.T:
                    x0 = None if guess is None else np.array(guess[:, index])
                    supply_array[:, index] = self.solve_with_iterative_strategy(
                        np.ascontiguousarray(demand), x0, key=index if own else None
                    )
                    index += 1

        if keep_guess:
            self.guess = supply_array.copy()
        return supply_array

    def _superlu_by_default(self, solver: str) -> bool:
        return solver == "superlu" and self.calculation_config.direct_solver == "auto"

    def _fast_direct_solver(self) -> str:
        """The direct solver for ``calculation_config.direct_solver``; raises if that is
        ``"auto"`` and only SuperLU is installed, as SuperLU is much slower."""
        solver = resolve_direct_solver(
            self.calculation_config.direct_solver, pardiso=PYPARDISO, umfpack=UMFPACK
        )
        if self._superlu_by_default(solver):
            raise ValueError(NO_FAST_SOLVER)
        return solver

    def _use_adjoint(self) -> bool:
        if self.direction == "auto":
            return self._auto_is_adjoint()
        return self.direction == "adjoint"

    def _calculate_adjoint(self, lcia_array: np.ndarray) -> np.ndarray:
        """Solve ``A^T Y = (c^T B)^T`` for all impact category combinations at once.

        Sets ``self.product_scores`` and returns scores with dimensions ``[LCIA, demands]``."""
        rhs = np.ascontiguousarray(lcia_array.T)
        with self._adjoint_solver() as solve:
            product_scores = solve(rhs)
            if self.adjoint_max_error is not None:
                errors = estimate_forward_error(
                    self.technosphere_matrix.T, product_scores, rhs, solve
                )
                # Negated so that NaN errors, e.g. from a singular matrix, also fail
                if not np.all(errors <= self.adjoint_max_error):
                    worst = int(np.where(np.isfinite(errors), errors, np.inf).argmax())
                    raise InaccurateSolution(
                        f"Adjoint solve for {list(self.precalculated)[worst]} has an estimated "
                        f"relative forward error of {errors[worst]:.3e}, above "
                        f"`adjoint_max_error` of {self.adjoint_max_error:.1e}. The technosphere "
                        "matrix could be singular or badly conditioned."
                    )

        # Use the integer ids even if `dicts.product` was remapped; `(database, code)` tuples
        # can't be used as coordinates
        reversed_product = {index: key for key, index in self.dicts.product.original.items()}
        self.product_scores = xarray.DataArray(
            product_scores.T,
            coords=[
                [str(x) for x in self.precalculated],
                [reversed_product[index] for index in range(product_scores.shape[0])],
            ],
            dims=["LCIA", "products"],
        )

        return np.asarray(self.demand_matrix @ product_scores).T

    def solve_adjoint(self, rhs: np.ndarray) -> np.ndarray:
        """Solve the transposed technosphere system ``A^T Y = rhs``.

        ``rhs`` has dimensions ``[activities, columns]``, or is 1-d for a single column; returns
        an array with dimensions ``[products, columns]``.

        Uses its own PARDISO solver instance rather than the global one used by ``spsolve``, so
        the factorization of the transposed matrix doesn't replace the factorization of the
        technosphere matrix itself.

        The solution isn't checked; ``calculate`` checks it with ``adjoint_max_error``."""
        rhs = as_columns(rhs)
        if rhs.shape[0] != self.technosphere_matrix.shape[1]:
            raise ValueError(
                f"`rhs` has {rhs.shape[0]} rows, but the technosphere matrix has "
                f"{self.technosphere_matrix.shape[1]} activities"
            )
        with self._adjoint_solver() as solve:
            return solve(rhs)

    @contextmanager
    def _adjoint_solver(self) -> Iterator[Callable[[np.ndarray], np.ndarray]]:
        """Yield a function which solves ``A^T Y = rhs`` for a 2-d ``rhs``.

        ``A^T`` is factorized on the first call with at least one column, and the
        factorization is reused by later calls, e.g. to estimate the forward error, and
        released on exit."""
        n_products = self.technosphere_matrix.shape[0]
        state = {}

        def factorize() -> Callable[[np.ndarray], np.ndarray]:
            solver_name = self._fast_direct_solver()
            if solver_name == "pardiso":
                matrix = self.technosphere_matrix.T.tocsr()
                state["solver"] = solver = PyPardisoSolver()
                # `solve` on its own does the analysis and factorization phases each time
                solver.factorize(matrix)
                return lambda rhs: solver.solve(matrix, rhs)

            # This system is `A^T y = rhs`; with `transpose=True`, UMFPACK and SuperLU
            # factorize `A^T`, the fast orientation, and solve with it directly, and KLU
            # factorizes `A^T` (see `bw2calc.utils.lu_solver`). Always refined, whatever
            # `calculation_config.iterative_refinement` says. The matrix doesn't change while
            # the factorization is in use, so UMFPACK doesn't need a copy.
            column_solve = lu_solver(
                self.technosphere_matrix, copy=False, solver=solver_name, transpose=True
            )
            return lambda rhs: np.column_stack([column_solve(column) for column in rhs.T])

        def solve(rhs: np.ndarray) -> np.ndarray:
            if rhs.shape[1] == 0:
                return np.zeros((n_products, 0))
            if "solve" not in state:
                state["solve"] = factorize()
            # pypardiso squeezes its result, which drops dimensions for a single column or
            # product
            return np.asarray(state["solve"](rhs)).reshape(n_products, rhs.shape[1])

        try:
            yield solve
        finally:
            if "solver" in state:
                try:
                    state["solver"].free_memory(everything=True)
                except PyPardisoError:
                    # Nothing to release if factorization failed; don't hide the original error
                    pass

    def _get_scores(self) -> xarray.DataArray:
        if not hasattr(self, "_scores"):
            raise ValueError("Scores not calculated yet")
        return self._scores

    def _set_scores(self, arr: xarray.DataArray) -> None:
        self._scores = arr

    scores = property(fget=_get_scores, fset=_set_scores)
