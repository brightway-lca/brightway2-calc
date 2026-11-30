import logging
import warnings
import weakref
from collections.abc import Iterator
from functools import partial
from typing import Optional, Tuple

import matrix_utils as mu
import numpy as np
from scipy.sparse import issparse
from scipy.sparse.linalg import spsolve as scipy_spsolve

from bw2calc import PYPARDISO, spsolve
from bw2calc.calculation_config import CalculationConfig
from bw2calc.errors import EmptyBiosphere, NonsquareTechnosphere
from bw2calc.utils import (
    lu_solver,
    no_pardiso_refinement,
    resolve_direct_solver,
    snap_cancelled_entries,
)

if PYPARDISO:
    from pypardiso.pardiso_wrapper import PyPardisoError, PyPardisoSolver
else:
    PyPardisoError, PyPardisoSolver = None, None

logger = logging.getLogger("bw2calc")

# ``LCA`` attribute name -> the ``MultiLCA`` attribute holding the same data
PLURAL_ATTRIBUTES = {
    "inventory": "inventories",
    "characterization_matrix": "characterization_matrices",
    "characterized_inventory": "characterized_inventories",
    "normalization_matrix": "normalization_matrices",
    "weighting_matrix": "weighting_matrices",
    "weighted_inventory": "weighted_inventories",
}


def _release_pardiso_solver(solver) -> None:
    """Release all of MKL's memory held by ``solver``; called when its LCA object goes away."""
    try:
        solver.free_memory(everything=True)
    except Exception as exc:
        # Runs during garbage collection or interpreter shutdown, so there is nobody to raise to
        logger.debug(
            "Could not release pypardiso solver memory: %s",
            exc,
            extra={"error": str(exc)},
        )


def _solve_columns(solve, rhs: np.ndarray) -> np.ndarray:
    """Apply ``solve``, which takes a 1-d right-hand side, to each column of the 2-d ``rhs``."""
    result = np.empty(rhs.shape, dtype=np.float64)
    for index in range(rhs.shape[1]):
        result[:, index] = solve(np.ascontiguousarray(rhs[:, index], dtype=np.float64))
    return result


class LCABase(Iterator):
    """Base class for single and multi LCA classes"""

    # Each object gets its own pypardiso solver, created on the first solve, instead of using
    # the module-level solver behind ``pypardiso.spsolve``. LCA objects are independent: one
    # object's calculations, or resetting its solver state, must not touch another's
    # factorization. Pass the same LCA object around if you want to reuse a factorization.
    _pardiso_solver = None
    # Whether ``_pardiso_solver`` has solved anything since it was last reset, i.e. whether
    # there is a factorization for ``_delete_solver_state`` to release. Classes which only
    # sometimes solve directly, like ``JacobiGMRESLCA`` falling back from GMRES, keep their
    # solver but shouldn't release it again on every Monte Carlo iteration.
    # See https://github.com/brightway-lca/brightway2-calc/issues/158
    _used_pypardiso = False
    # Whether ``solve_linear_system`` lets PARDISO refine its solutions. Set from
    # ``calculation_config.iterative_refinement`` by ``lci(factorize=True)``, as ``self.solver``
    # is without PARDISO, and reset with it.
    _pardiso_refine = True

    def __getstate__(self) -> dict:
        # A copied solver would point at the same MKL memory as the original, which is freed
        # when the original is garbage collected. Copies start with their own solver instead.
        state = self.__dict__.copy()
        state.pop("_pardiso_solver", None)
        state.pop("_used_pypardiso", None)
        return state

    def _direct_solver(self, pardiso: Optional[bool] = None) -> str:
        """The direct solver chosen by ``calculation_config.direct_solver``: ``"pardiso"``,
        ``"umfpack"``, ``"klu"``, or ``"superlu"``. ``pardiso`` says whether pypardiso is
        installed; ``None`` uses ``PYPARDISO``."""
        # "auto" for objects without a config, or with one unpickled from bw2calc 4.0.0
        choice = getattr(getattr(self, "calculation_config", None), "direct_solver", "auto")
        return resolve_direct_solver(choice, pardiso=PYPARDISO if pardiso is None else pardiso)

    def _spsolve(self, matrix, rhs, refine: bool = True):
        """Solve ``matrix @ x = rhs`` with the direct solver chosen by
        ``calculation_config.direct_solver``, and this object's own PARDISO solver.

        All direct solves in an LCA class should go through here rather than calling the
        module-level ``spsolve``, so that pypardiso state isn't shared between objects, and
        so that ``_delete_solver_state`` knows whether there is anything to release.
        ``refine=False`` skips PARDISO's iterative refinement; see
        ``bw2calc.utils.no_pardiso_refinement``."""
        solver = self._direct_solver()
        if solver == "pardiso":
            return self._pardiso_spsolve(matrix, rhs, refine)
        if solver == "klu":
            return lu_solver(matrix, solver="klu")(rhs)
        if solver == "umfpack" and not issparse(rhs) and np.ndim(rhs) == 2 and rhs.shape[1] > 1:
            # scipy's `spsolve` only calls UMFPACK when `rhs` is a vector, and silently uses
            # SuperLU for a matrix, which is much slower. Factorize once and solve each column
            # instead. Refined, like scipy's UMFPACK solves. No copy is needed, as `matrix`
            # doesn't change during this call, and the factorization is discarded afterwards.
            # See https://github.com/brightway-lca/brightway2-calc/issues/211
            if rhs.shape[0] != matrix.shape[0]:
                # As scipy's `spsolve`, and before the factorization, not after it
                raise ValueError(
                    f"matrix - rhs dimension mismatch ({matrix.shape} - {rhs.shape[0]})"
                )
            return _solve_columns(lu_solver(matrix, copy=False, solver="umfpack"), rhs)
        # Not `bw2calc.spsolve`, which is pypardiso's if it is installed. Like `lu_solver`,
        # this factorizes the transpose of a CSR matrix.
        return scipy_spsolve(matrix, rhs, use_umfpack=solver == "umfpack")

    def _pardiso_spsolve(self, matrix, rhs, refine: bool):
        """``_spsolve`` with this object's own PARDISO solver."""
        solver = self._own_pardiso_solver()
        if refine:
            return spsolve(matrix, rhs, solver=solver)
        # CSR as in `spsolve`, so that it reuses this factorization. Factorizing first fills
        # in MKL's default `iparm`, which `no_pardiso_refinement` keeps.
        matrix = matrix.tocsr()
        if not solver._is_already_factorized(matrix):
            solver.factorize(matrix)
        previous = solver.iparm[[0, 7]]
        no_pardiso_refinement(solver)
        try:
            # Not `spsolve`, which would compare `matrix` with the factorized one once more;
            # `squeeze` as `spsolve` does
            return solver.solve(matrix, rhs).squeeze()
        finally:
            # Other solves with this solver keep their settings, including any set by the user
            solver.iparm[[0, 7]] = previous

    def _own_pardiso_solver(self):
        """Return this object's own pypardiso solver, creating it if needed, and mark it as
        holding a factorization for ``_delete_solver_state`` to release. Only call this when
        ``PYPARDISO`` is true."""
        if self._pardiso_solver is None:
            self._pardiso_solver = PyPardisoSolver()
            weakref.finalize(self, _release_pardiso_solver, self._pardiso_solver)
        self._used_pypardiso = True
        return self._pardiso_solver

    def _has(self, name: str) -> bool:
        """Check for an ``LCA`` attribute or its ``MultiLCA`` equivalent."""
        return hasattr(self, name) or hasattr(self, PLURAL_ATTRIBUTES[name])

    def keep_first_iteration(self):
        """Set a flag to use the current values as first element when
        iterating.

        When creating the class instance, we already use the first index. This
        method allows us to use the values for the first index.

        Note that the methods ``.lci_calculation()`` and
        ``.lcia_calculation()`` will be called on the current values, even if
        these calculations have already been done.
        """
        self.keep_first_iteration_flag = True

    calculation_config: CalculationConfig

    # The settings below are kept as attributes for backwards compatibility; they read from and
    # write to ``calculation_config``.

    @property
    def use_arrays(self) -> bool:
        return self.calculation_config.use_arrays

    @use_arrays.setter
    def use_arrays(self, value: bool) -> None:
        self.calculation_config.use_arrays = bool(value)

    @property
    def use_distributions(self) -> bool:
        return self.calculation_config.use_distributions

    @use_distributions.setter
    def use_distributions(self, value: bool) -> None:
        self.calculation_config.use_distributions = bool(value)

    @property
    def seed_override(self) -> Optional[int]:
        return self.calculation_config.seed

    @seed_override.setter
    def seed_override(self, value: Optional[int]) -> None:
        self.calculation_config.seed = value

    @property
    def selective_use(self) -> dict:
        """Per-matrix flags in the legacy format. Changing the returned dict in place has no
        effect; assign a new dict, or change ``calculation_config.matrices``."""
        return self.calculation_config.selective_use

    @selective_use.setter
    def selective_use(self, value: Optional[dict]) -> None:
        self.calculation_config.set_selective_use(value)

    def check_selective_use(self, matrix_label: str) -> Tuple[bool, bool]:
        """``(use_arrays, use_distributions)`` for ``matrix_label``."""
        return self.calculation_config.flags(matrix_label)

    def matrix_kwargs(self, matrix_label: str) -> dict:
        """Sampling arguments for ``matrix_utils.MappedMatrix`` for ``matrix_label``."""
        return self.calculation_config.matrix_kwargs(matrix_label)

    def load_lci_data(self, nonsquare_ok=False) -> None:
        """Load inventory data and create technosphere and biosphere matrices."""
        self.technosphere_mm = mu.MappedMatrix(
            packages=self.packages,
            matrix="technosphere_matrix",
            **self.matrix_kwargs("technosphere_matrix"),
        )
        self.dicts.product = partial(self.technosphere_mm.row_mapper.to_dict)
        self.dicts.activity = partial(self.technosphere_mm.col_mapper.to_dict)
        self.snap_cancelled_technosphere_entries()
        self.technosphere_matrix = self.technosphere_mm.matrix

        # Avoid this conversion each time we do a calculation in the future
        # See https://github.com/haasad/PyPardiso/issues/75#issuecomment-2186825609
        if PYPARDISO:
            self.technosphere_matrix = self.technosphere_matrix.tocsr()

        if (
            len(self.technosphere_mm.row_mapper) != len(self.technosphere_mm.col_mapper)
            and not nonsquare_ok
        ):
            raise NonsquareTechnosphere(
                (
                    "Technosphere matrix is not square: {} activities "
                    "(columns) and {} products (rows). Use LeastSquaresLCA to "
                    "solve this system, or fix the input data"
                ).format(
                    len(self.technosphere_mm.col_mapper),
                    len(self.technosphere_mm.row_mapper),
                )
            )

        self.biosphere_mm = mu.MappedMatrix(
            packages=self.packages,
            matrix="biosphere_matrix",
            **self.matrix_kwargs("biosphere_matrix"),
            col_mapper=self.technosphere_mm.col_mapper,
            empty_ok=True,
        )
        self.biosphere_matrix = self.biosphere_mm.matrix
        self.dicts.biosphere = partial(self.biosphere_mm.row_mapper.to_dict)

        if self.biosphere_mm.matrix.shape[0] == 0:
            warnings.warn(
                "No valid biosphere flows found. No inventory results can "
                "be calculated, `lcia` will raise an error"
            )

    def snap_cancelled_technosphere_entries(self) -> None:
        """Set technosphere entries which cancel to round-off residue to exactly zero.

        Uses ``calculation_config.cancellation_tolerance``; see
        ``bw2calc.utils.snap_cancelled_entries``. Changes the matrix of ``technosphere_mm`` in
        place, and sets ``cancelled_products`` to the ids of the products (rows) of the entries
        set to zero, sorted. Called by ``load_lci_data`` and after each Monte Carlo
        iteration, before ``after_matrix_iteration``."""
        self.cancelled_products = []
        mapped_matrix = getattr(self, "technosphere_mm", None)
        tolerance = self.calculation_config.cancellation_tolerance
        if mapped_matrix is None or tolerance is None:
            return
        cache = getattr(self, "_cancellation_positions", None)
        if cache is None or cache[0] is not mapped_matrix:
            cache = (mapped_matrix, None)
        rows, cols, positions = snap_cancelled_entries(mapped_matrix, tolerance, cache[1])
        self._cancellation_positions = (mapped_matrix, positions)
        if not len(rows):
            return
        reverse = mapped_matrix.row_mapper.reverse_dict()
        self.cancelled_products = sorted({reverse[row] for row in rows.tolist()})
        logger.info(
            "Set %s technosphere entries which cancel to round-off residue to zero",
            len(rows),
            extra={"cancelled_products": self.cancelled_products},
        )

    def remap_inventory_dicts(self) -> None:
        """Remap ``self.dicts.activity|product|biosphere`` and ``self.demand``
        from database integer IDs to keys (``(database name, code)``).

        Uses remapping dictionaries in ``self.remapping_dicts``."""
        if getattr(self, "_remapped", False):
            warnings.warn("Remapping has already been done; returning without changing data")
            return

        if "product" in self.remapping_dicts:
            self.demand = {self.remapping_dicts["product"][k]: v for k, v in self.demand.items()}

        for label in ("activity", "product", "biosphere"):
            if label in self.remapping_dicts:
                getattr(self.dicts, label).remap(self.remapping_dicts[label])

        self._remapped = True

    def decompose_technosphere(self) -> None:
        """
        Factorize the technosphere matrix into lower and upper triangular
        matrices. Does not solve the linear system :math:`Ax=B`.

        Doesn't return anything, but creates ``self.solver``, which solves
        :math:`Ax=b`. With UMFPACK and SuperLU, it factorizes :math:`A^T=LU`, which is much
        faster than :math:`A=LU` for technosphere matrices; see ``bw2calc.utils.lu_solver``.
        Uses ``calculation_config.direct_solver``; with UMFPACK,
        ``calculation_config.iterative_refinement`` sets whether ``self.solver`` refines its
        solutions. A no-op with PARDISO, which keeps its factorization in the object's own
        solver.

        .. warning:: Incorrect results could occur if a technosphere matrix was
        factorized, and then a new technosphere matrix was constructed, as
        ``self.solver`` would still be the factorized older technosphere
        matrix. You are responsible for deleting ``self.solver`` when doing
        these types of advanced calculations.

        """
        solver = self._direct_solver()
        if solver == "pardiso":
            warnings.warn("PARDISO installed; this is a no-op")
        else:
            self.solver = lu_solver(
                self.technosphere_matrix,
                refine=self.calculation_config.iterative_refinement,
                solver=solver,
            )

    def solve_linear_system(self, demand: Optional[np.ndarray] = None) -> None:
        """
        Master solution function for linear system :math:`Ax=B`.

            To most numerical analysts, matrix inversion is a sin.

            -- Nicolas Higham, Accuracy and Stability of Numerical Algorithms,
            Society for Industrial and Applied Mathematics, Philadelphia, PA,
            USA, 2002, p. 260.

        We use `pypardiso <https://github.com/haasad/PyPardisoProject>`_ or
        `UMFpack <http://www.cise.ufl.edu/research/sparse/umfpack/>`_, which is
        a very fast solver for sparse matrices.

        If the technosphere matrix has already been factorized, then the
        decomposed technosphere (``self.solver``) is reused. Otherwise the
        calculation is redone completely.

        """
        if demand is None:
            demand = self.demand_array
        if hasattr(self, "solver"):
            return self.solver(demand)
        else:
            return self._spsolve(self.technosphere_matrix, demand, refine=self._pardiso_refine)

    def lci(self, demand: Optional[dict] = None, factorize: bool = False) -> None:
        """
        Calculate a life cycle inventory.

        #. Load LCI data, and construct the technosphere and biosphere
            matrices.
        #. Build the demand array
        #. Solve the linear system to get the supply array and life cycle
            inventory.

        Args:
            * *factorize* (bool, optional): Factorize the technosphere matrix.
            Makes additional calculations with the same technosphere matrix
            much faster. Default is ``False``; not useful is only doing one LCI
            calculation.
            * *builder* (``MatrixBuilder`` object, optional): Default is
            ``bw2calc.matrices.MatrixBuilder``, which is fine for most cases.
            Custom matrix builders can be used to manipulate data in creative
            ways before building the matrices.

        Doesn't return anything, but creates ``self.supply_array`` and
        ``self.inventory``.

        """
        if not hasattr(self, "technosphere_matrix"):
            self.load_lci_data()
        if demand is not None:
            self.check_demand(demand)
            self.build_demand_array(demand)
            self.demand = demand
        else:
            self.build_demand_array()
        if factorize:
            if self._direct_solver() == "pardiso":
                # PARDISO keeps its factorization anyway
                self._pardiso_refine = self.calculation_config.iterative_refinement
            else:
                self.decompose_technosphere()
        self.lci_calculation()

    def lcia(self, demand: Optional[dict] = None) -> None:
        """
        Calculate the life cycle impact assessment.

        #. Load and construct the characterization matrix
        #. Multiply the characterization matrix by the life cycle inventory

        Doesn't return anything, but creates ``self.characterized_inventory``.

        """
        assert self._has("inventory"), "Must do lci first"
        if not self.dicts.biosphere:
            raise EmptyBiosphere

        if not self._has("characterization_matrix"):
            self.load_lcia_data()
        if demand is not None:
            self.check_demand(demand)
            self.lci(demand=demand)
            self.demand = demand
        self.lcia_calculation()

    def normalize(self) -> None:
        """
        Multiply characterized inventory by flow-specific normalization factors.

        The normalization data is loaded on the first call only, so that later calls keep the
        current Monte Carlo draw. To load different data, use ``LCA.switch_normalization``, or
        create a new ``MultiLCA``.
        """
        if not self._has("characterized_inventory"):
            raise ValueError("Must do lcia first")
        if not self._has("normalization_matrix"):
            self.load_normalization_data()
        self.normalization_calculation()
        # Weighting reads the normalized inventory, so an earlier weight() result is now stale.
        if self._has("weighted_inventory"):
            self.weighting_calculation()

    def weight(self) -> None:
        """Multiply characterized inventory by weighting value.

        Can be done with or without normalization.

        The weighting data is loaded on the first call only, so that later calls keep the
        current Monte Carlo draw. To load different data, use ``LCA.switch_weighting``, or
        create a new ``MultiLCA``."""
        if not self._has("characterized_inventory"):
            raise ValueError("Must do lcia first")
        if not self._has("weighting_matrix"):
            self.load_weighting_data()
        self.weighting_calculation()

    def invert_technosphere_matrix(self):
        """Use one-shot approach to efficiently calculate the inverse of the
        technosphere matrix by simultaneously solving ``Ax=b`` for all ``b``.

        Technosphere matrix inversion is often not the most efficient approach.
        See https://github.com/brightway-lca/brightway2-calc/issues/35

        See `Intel forum <https://community.intel.com/t5/Intel-oneAPI-Math-Kernel-Library/ How-to-find-inverse-of-a-sparse-matrix-using-pardiso/m-p/1165970#M28249>`__
        for a discussion on why we use this approach."""  # noqa: E501
        assert hasattr(self, "technosphere_matrix"), "Must load lci data first"

        if self._direct_solver() != "pardiso":
            warnings.warn(
                "Performance is much better with pypardiso (not available on MacOS ARM machines)"
            )

        self.inverted_technosphere_matrix = self._spsolve(
            self.technosphere_matrix, np.eye(*self.technosphere_matrix.shape)
        )
        return self.inverted_technosphere_matrix

    def has(self, label: str) -> bool:
        """Shortcut to find out if matrix data for type ``{label}_matrix`` is
        present in the given data objects.

        Returns a boolean. Will return ``True`` even if data for a
        zero-dimensional matrix is given.
        """
        return any(
            True
            for package in self.packages
            for resource in package.resources
            if resource["matrix"] == f"{label}_matrix"
        )

    #################
    # Compatibility #
    #################

    @property
    def activity_dict(self):
        warnings.warn(
            "This method is deprecated, please use `.dicts.activity` instead",
            DeprecationWarning,
        )
        return self.dicts.activity

    @property
    def product_dict(self):
        warnings.warn(
            "This method is deprecated, please use `.dicts.product` instead",
            DeprecationWarning,
        )
        return self.dicts.product

    @property
    def biosphere_dict(self):
        warnings.warn(
            "This method is deprecated, please use `.dicts.biosphere` instead",
            DeprecationWarning,
        )
        return self.dicts.biosphere

    def reverse_dict(self):
        warnings.warn(
            "This method is deprecated, please use `.dicts.X.reversed` directly",
            DeprecationWarning,
        )
        return (
            self.dicts.activity.reversed,
            self.dicts.product.reversed,
            self.dicts.biosphere.reversed,
        )

    def redo_lci(self, demand: Optional[dict] = None) -> None:
        """Redo LCI with same databases but different demand.

        Args:
            * *demand* (dict): A demand dictionary.

        Doesn't return anything, but overwrites ``self.demand_array``,
        ``self.supply_array``, and ``self.inventory``.

        .. warning:: If you want to redo the LCIA as well, use
        ``redo_lcia(demand)`` directly.

        """
        warnings.warn("Please use .lci(demand=demand) instead of `redo_lci`.", DeprecationWarning)
        self.lci(demand=demand)

    def redo_lcia(self, demand: Optional[dict] = None) -> None:
        """Redo LCIA, optionally with new demand.

        Args:
            * *demand* (dict, optional): New demand dictionary. Optional,
            defaults to ``self.demand``.

        Doesn't return anything, but overwrites
        ``self.characterized_inventory``. If ``demand`` is given, also
        overwrites ``self.demand_array``, ``self.supply_array``, and
        ``self.inventory``.

        """
        warnings.warn("Please use .lcia(demand=demand) instead of `redo_lci`.", DeprecationWarning)
        self.lcia(demand=demand)

    def weighting(self) -> None:
        """
        Backwards compatibility. Switching to verb form consistent with
        ``.normalize``.
        """
        warnings.warn("Please switch to `.weight`", DeprecationWarning)
        return self.weight()

    def _delete_solver_state(self) -> None:
        """Low-level function to force freeing up memory and removing any `solver` state.

        Only touches this object's own state; other LCA objects keep their factorizations."""
        if hasattr(self, "solver"):
            delattr(self, "solver")
        self._pardiso_refine = True
        if self._pardiso_solver is not None and self._used_pypardiso:
            try:
                self._pardiso_solver.free_memory()
            except PyPardisoError as exc:
                # Recent MKL versions raise when there is no factorization to release, e.g.
                # because factorizing failed. `free_memory()` drops its stored factorization
                # before making the call which fails, so the Python-side cleanup still
                # happens; releasing MKL's internal memory is best-effort.
                # `PyPardisoSolver.solve` sets the phase itself, so the phase left dangling
                # by the failed call doesn't affect later solves.
                # See https://github.com/brightway-lca/brightway2-calc/issues/157
                #
                # Logged rather than ignored: this also swallows genuine Pardiso failures,
                # which would otherwise show up only as unexplained memory growth.
                logger.debug(
                    "Could not reset pypardiso solver state: %s",
                    exc,
                    extra={"error": str(exc)},
                )
            # Whatever happened, this object no longer has a factorization to release.
            self._used_pypardiso = False
