from typing import Iterator, Union

import numpy as np
from scipy import sparse

from bw2calc import PYPARDISO, UMFPACK
from bw2calc.utils import lu_solver, no_pardiso_refinement, resolve_direct_solver

NO_FAST_SOLVER = (
    "`FastSupplyArraysMixin` only supported with PARDISO, UMFPACK, and KLU solvers, or with "
    'SuperLU chosen explicitly (`CalculationConfig(direct_solver="superlu")`)'
)


class FastSupplyArraysMixin:
    """Mixin class for `LCA` which allows for fast calculations of multiple inventories.

    Uses the direct solver chosen by ``calculation_config.direct_solver``. SuperLU is only
    used if chosen explicitly, as it is much slower: ``"auto"`` without PARDISO, UMFPACK, or
    KLU raises an error. Must be mixed into an `LCA` class."""

    chunk_size = 50

    def set_chunk_size(self, chunk_size: int) -> None:
        if chunk_size <= 0:
            raise ValueError(f"Invalid chunk_size: {chunk_size}")

        self.chunk_size = chunk_size

    def calculate_supply_arrays(
        self, demands: Union[list[np.ndarray], sparse.spmatrix, sparse.sparray]
    ) -> np.ndarray:
        """Calculate multiple supply arrays in a single calculation.

        Much faster than individual calculations, especially when using PARDISO.

        ``demands`` is either a list of 1-d demand arrays, or a sparse matrix with dimensions
        ``[demands, products]``. A sparse matrix is only made dense one chunk of ``chunk_size``
        demands at a time.

        Returns a numpy array with dimensions `[process scaling amounts, demands]`. `demands` are
        given in the same order as in `demands`."""
        solver = self._fast_direct_solver()
        if solver == "pardiso":
            return self._calculate_pardiso(demands)
        return self._calculate_factorized(demands, solver)

    def _fast_direct_solver(self) -> str:
        """The direct solver for ``calculation_config.direct_solver``; raises if that is
        ``"auto"`` and only SuperLU is installed."""
        choice = self.calculation_config.direct_solver
        solver = resolve_direct_solver(choice, pardiso=PYPARDISO, umfpack=UMFPACK)
        if solver == "superlu" and choice == "auto":
            raise ValueError(NO_FAST_SOLVER)
        return solver

    def _demand_chunks(self, demands, chunk_size: int) -> Iterator[np.ndarray]:
        """Yield dense demand arrays with dimensions ``[products, chunk_size]``."""
        if sparse.issparse(demands):
            demands = sparse.csr_matrix(demands)
            for start in range(0, demands.shape[0], chunk_size):
                yield demands[start : start + chunk_size].toarray().T
        else:
            for start in range(0, len(demands), chunk_size):
                yield np.vstack(demands[start : start + chunk_size]).T

    def _calculate_factorized(self, demands, solver: str) -> np.ndarray:
        # There is no speed up here, but it's convenient to have the same API
        supply_array = np.zeros((self.technosphere_matrix.shape[0], demands_count(demands)))
        if not supply_array.shape[1]:
            # Return empty array with correct shape when no demands provided
            return supply_array

        # With UMFPACK and SuperLU, factorizes `A^T`, which is much faster than `A`; see
        # `lu_solver`.
        solve = lu_solver(
            self.technosphere_matrix,
            refine=self.calculation_config.iterative_refinement,
            solver=solver,
        )
        index = 0
        for chunk in self._demand_chunks(demands, self.chunk_size):
            for arr in chunk.T:
                supply_array[:, index] = solve(arr)
                index += 1

        return supply_array

    def _calculate_pardiso(self, demands) -> np.ndarray:
        if not demands_count(demands):
            # Return empty array with correct shape when no demands provided
            return np.zeros((self.technosphere_matrix.shape[0], 0))

        supply_arrays = []

        # The object's own solver, not a new one per call: a new solver allocates MKL memory
        # again in every Monte Carlo iteration, and its state, e.g. ``iparm[13]`` (the number
        # of perturbed pivots, which shows a singular draw), is lost after the call.
        # ``_delete_solver_state`` releases the factorization in ``next()``.
        solver = self._own_pardiso_solver()
        solver.factorize(self.technosphere_matrix)
        previous = None
        if not self.calculation_config.iterative_refinement:
            previous = solver.iparm[[0, 7]]
            no_pardiso_refinement(solver)
        try:
            for demand_chunk in self._demand_chunks(demands, self.chunk_size):
                b = solver._check_b(self.technosphere_matrix, demand_chunk)
                solver.set_phase(33)
                supply_arrays.append(solver._call_pardiso(self.technosphere_matrix, b))
        finally:
            if previous is not None:
                # Later solves with this solver, e.g. `lci()`, keep their settings
                solver.iparm[[0, 7]] = previous

        return np.hstack(supply_arrays)


def demands_count(demands) -> int:
    return demands.shape[0] if sparse.issparse(demands) else len(demands)
