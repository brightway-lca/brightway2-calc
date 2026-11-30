"""Choosing the direct solver with ``CalculationConfig.direct_solver``.

See https://github.com/brightway-lca/brightway2-calc/issues/184."""

import os
import subprocess
import sys
import warnings
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError
from scipy import sparse

from bw2calc import (
    KLU,
    LCA,
    UMFPACK,
    CalculationConfig,
    FastScoresOnlyMultiLCA,
    IterativeLCA,
    MultiLCA,
)
from bw2calc.errors import SolverNotAvailable
from bw2calc.fast_scores import SOLVER_LABELS
from bw2calc.fast_supply_arrays import FastSupplyArraysMixin
from bw2calc.utils import DIRECT_SOLVERS, lu_solver, resolve_direct_solver


def installed(solver: str) -> bool:
    try:
        resolve_direct_solver(solver)
    except SolverNotAvailable:
        return False
    return True


INSTALLED = [solver for solver in DIRECT_SOLVERS if installed(solver)]
MISSING = [solver for solver in DIRECT_SOLVERS if not installed(solver)]
# `lu_solver` doesn't factorize with PARDISO
LU_SOLVERS = [solver for solver in INSTALLED if solver != "pardiso"]
needs_klu = pytest.mark.skipif(not KLU, reason="pyklu not installed")
needs_umfpack = pytest.mark.skipif(not UMFPACK, reason="scikit-umfpack not installed")

# Matrices `A` with the reference products on the diagonal, like technosphere matrices
DENSE = np.array(
    [
        [1.0, -0.2, 0.0, -0.1],
        [-0.5, 2.0, -0.3, 0.0],
        [0.0, -0.4, 1.5, -0.2],
        [-0.1, 0.0, -0.6, 1.0],
    ]
)
RHS = np.array([1.0, 0.0, 2.0, -1.0])


@pytest.fixture(autouse=True)
def ignore_solver_warnings():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using (UMFPACK|KLU|SuperLU)")
        warnings.filterwarnings("ignore", message="Performance is much better with pypardiso")
        yield


# Choosing a solver


def test_umfpack_found_next_to_pypardiso(tmp_path):
    # Stub packages, as neither is installed everywhere; a new process, as the probing is
    # done when `bw2calc` is imported
    (tmp_path / "pypardiso").mkdir()
    (tmp_path / "pypardiso" / "__init__.py").write_text(
        "factorized = spsolve = None\nclass PyPardisoSolver: pass\n"
    )
    (tmp_path / "pypardiso" / "pardiso_wrapper.py").write_text(
        "class PyPardisoError(Exception): pass\nclass PyPardisoSolver: pass\n"
    )
    (tmp_path / "scikits" / "umfpack").mkdir(parents=True)
    (tmp_path / "scikits" / "umfpack" / "__init__.py").write_text("")
    code = (
        "import bw2calc; from bw2calc.utils import resolve_direct_solver; "
        "assert bw2calc.PYPARDISO and bw2calc.UMFPACK; "
        "assert resolve_direct_solver('umfpack') == 'umfpack'; "
        "assert resolve_direct_solver('auto') == 'pardiso'"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), *sys.path])}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_default_is_auto():
    assert CalculationConfig().direct_solver == "auto"


def test_unknown_solver_rejected_by_config():
    with pytest.raises(ValidationError):
        CalculationConfig(direct_solver="mumps")


@pytest.mark.parametrize(
    "pardiso, umfpack, klu, expected",
    [
        (True, True, True, "pardiso"),
        (False, True, True, "umfpack"),
        (False, False, True, "klu"),
        (False, False, False, "superlu"),
    ],
)
def test_auto_order(pardiso, umfpack, klu, expected):
    assert resolve_direct_solver("auto", pardiso=pardiso, umfpack=umfpack, klu=klu) == expected


@pytest.mark.parametrize("solver", DIRECT_SOLVERS)
def test_explicit_choice_installed(solver):
    flags = {"pardiso": True, "umfpack": True, "klu": True}
    assert resolve_direct_solver(solver, **flags) == solver


@pytest.mark.parametrize("solver", ["pardiso", "umfpack", "klu"])
def test_explicit_choice_not_installed(solver):
    flags = {"pardiso": False, "umfpack": False, "klu": False}
    with pytest.raises(SolverNotAvailable, match=f"'{solver}' isn't installed"):
        resolve_direct_solver(solver, **flags)


def test_superlu_always_installed():
    assert resolve_direct_solver("superlu", pardiso=False, umfpack=False, klu=False) == "superlu"


def test_unknown_solver():
    with pytest.raises(ValueError, match="Unknown direct solver"):
        resolve_direct_solver("mumps")


def test_solver_not_available_is_import_error():
    assert issubclass(SolverNotAvailable, ImportError)


# `lu_solver`


@pytest.mark.parametrize("solver", LU_SOLVERS)
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("fmt", ["csr", "csc", "coo"])
def test_lu_solver(solver, transpose, fmt):
    matrix = sparse.csr_matrix(DENSE).asformat(fmt)
    expected = np.linalg.solve(DENSE.T if transpose else DENSE, RHS)
    solve = lu_solver(matrix, solver=solver, transpose=transpose)
    assert np.allclose(solve(RHS), expected)


@pytest.mark.parametrize("solver", LU_SOLVERS)
def test_lu_solver_int64_indices_and_duplicates(solver):
    """KLU needs int32 indices and no duplicates."""
    csc = sparse.csc_matrix(DENSE)
    # Each value split in two duplicate entries, in reverse order
    counts = np.diff(csc.indptr)
    data, indices = [], []
    for start, end in zip(csc.indptr[:-1], csc.indptr[1:]):
        data.extend(list(csc.data[start:end][::-1] / 2) * 2)
        indices.extend(list(csc.indices[start:end][::-1]) * 2)
    indptr = np.concatenate([[0], np.cumsum(2 * counts)])
    matrix = sparse.csc_matrix(
        (np.array(data), np.array(indices, dtype=np.int64), indptr.astype(np.int64)),
        shape=DENSE.shape,
    )
    assert not matrix.has_canonical_format
    data, indices = matrix.data.copy(), matrix.indices.copy()

    assert np.allclose(lu_solver(matrix, solver=solver)(RHS), np.linalg.solve(DENSE, RHS))
    # Not summed or sorted in place
    assert np.array_equal(matrix.data, data)
    assert np.array_equal(matrix.indices, indices)


@pytest.mark.parametrize("solver", LU_SOLVERS)
def test_lu_solver_sparse_array(solver):
    matrix = sparse.csr_array(DENSE)
    assert np.allclose(lu_solver(matrix, solver=solver)(RHS), np.linalg.solve(DENSE, RHS))


@needs_klu
def test_klu_solver_independent_of_later_changes():
    matrix = sparse.csr_matrix(DENSE)
    solve = lu_solver(matrix, solver="klu")
    matrix.data[:] = 1.0
    assert np.allclose(solve(RHS), np.linalg.solve(DENSE, RHS))


@needs_klu
def test_klu_solver_2d():
    rhs = np.column_stack([RHS, -RHS, np.ones(4)])
    solve = lu_solver(sparse.csr_matrix(DENSE), solver="klu")
    assert np.allclose(solve(rhs), np.linalg.solve(DENSE, rhs))


@needs_klu
@pytest.mark.parametrize(
    "dense",
    [
        np.array([[1.0, 2.0], [2.0, 4.0]]),  # numerically singular
        np.array([[1.0, 0.0], [1.0, 0.0]]),  # structurally singular
    ],
)
def test_klu_solver_singular(dense):
    """pyklu doesn't report a failed factorization; `lu_solver` must."""
    with pytest.raises(RuntimeError, match="KLU couldn't factorize"):
        lu_solver(sparse.csr_matrix(dense), solver="klu")


@needs_klu
def test_klu_solver_identity():
    """The check for a failed factorization accepts `A b = b`."""
    solve = lu_solver(sparse.identity(3, format="csr"), solver="klu")
    assert np.allclose(solve(RHS[:3]), RHS[:3])


def test_lu_solver_rejects_pardiso():
    with pytest.raises(ValueError, match="PARDISO"):
        lu_solver(sparse.csr_matrix(DENSE), solver="pardiso")


@pytest.mark.parametrize("solver", MISSING)
def test_lu_solver_missing(solver):
    if solver == "pardiso":
        pytest.skip("`lu_solver` never uses PARDISO")
    with pytest.raises(SolverNotAvailable):
        lu_solver(sparse.csr_matrix(DENSE), solver=solver)


# LCA classes


def example_lca_kwargs(fixture_dir):
    from bw2calc.utils import get_datapackage

    return {
        "data_objs": [
            get_datapackage(fixture_dir / f"multi_lca_simple_{i}.zip") for i in range(1, 6)
        ],
    }


DEMANDS = {"γ": {100: 1}, "ε": {103: 2}, "ζ": {105: 3}}
METHOD_CONFIG = {"impact_categories": [("first", "category"), ("second", "category")]}


def expected_supply(lca):
    return np.linalg.solve(lca.technosphere_matrix.toarray(), lca.demand_array)


@pytest.mark.parametrize("solver", INSTALLED)
@pytest.mark.parametrize("factorize", [False, True])
def test_lca(solver, factorize, fixture_dir):
    lca = LCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    lca.lci(factorize=factorize)
    assert lca._direct_solver() == solver
    assert np.allclose(lca.supply_array, expected_supply(lca))
    assert hasattr(lca, "solver") == (factorize and solver != "pardiso")
    lca.lci(demand={103: 2})
    assert np.allclose(lca.supply_array, expected_supply(lca))


@pytest.mark.parametrize("solver", INSTALLED)
def test_invert_technosphere_matrix(solver, fixture_dir):
    lca = LCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    lca.load_lci_data()
    inverse = lca.invert_technosphere_matrix()
    assert np.allclose(inverse, np.linalg.inv(lca.technosphere_matrix.toarray()))


@pytest.mark.parametrize("solver", MISSING)
def test_lca_solver_not_installed(solver, fixture_dir):
    lca = LCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    with pytest.raises(SolverNotAvailable):
        lca.lci()


def reference_scores(fixture_dir):
    lca = MultiLCA(
        demands=DEMANDS,
        method_config=METHOD_CONFIG,
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": "superlu"},
    )
    lca.lci()
    lca.lcia()
    return lca.scores


@pytest.mark.parametrize("solver", INSTALLED)
def test_multi_lca(solver, fixture_dir):
    lca = MultiLCA(
        demands=DEMANDS,
        method_config=METHOD_CONFIG,
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    lca.lci()
    lca.lcia()
    expected = reference_scores(fixture_dir)
    for key, value in lca.scores.items():
        assert np.isclose(value, expected[key])


def umfpack_only():
    """Patch the solves in ``bw2calc.lca_base`` so that only UMFPACK through ``lu_solver``
    works: scipy's ``spsolve`` raises, and ``lu_solver`` records the solvers it was asked for.
    ``spsolve`` with ``use_umfpack=True`` uses SuperLU for a matrix right-hand side; see
    https://github.com/brightway-lca/brightway2-calc/issues/211."""
    calls = []

    def recording_lu_solver(matrix, **kwargs):
        calls.append(kwargs.get("solver"))
        return lu_solver(matrix, **kwargs)

    def no_spsolve(*args, **kwargs):
        raise AssertionError("scipy's `spsolve` was called")

    patches = (
        patch("bw2calc.lca_base.lu_solver", recording_lu_solver),
        patch("bw2calc.lca_base.scipy_spsolve", no_spsolve),
    )
    return calls, patches


@needs_umfpack
def test_umfpack_matrix_rhs_uses_umfpack(fixture_dir):
    lca = LCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": "umfpack"},
    )
    lca.load_lci_data()
    calls, (lu_patch, spsolve_patch) = umfpack_only()
    with lu_patch, spsolve_patch, warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # Integers, and non-contiguous columns, to check the conversions
        rhs = np.arange(2 * lca.technosphere_matrix.shape[0]).reshape(-1, 2)
        result = lca._spsolve(lca.technosphere_matrix, rhs)
    assert calls == ["umfpack"]
    assert result.shape == rhs.shape and result.dtype == np.float64
    assert np.allclose(lca.technosphere_matrix @ result, rhs)


def test_umfpack_matrix_rhs_wrong_row_count(fixture_dir):
    # Also without scikit-umfpack: the shapes are checked before the factorization
    lca = LCA({100: 1}, **example_lca_kwargs(fixture_dir))
    lca.load_lci_data()
    calls, (lu_patch, spsolve_patch) = umfpack_only()
    rhs = np.ones((lca.technosphere_matrix.shape[0] - 1, 2))
    solver_patch = patch.object(LCA, "_direct_solver", return_value="umfpack")
    with lu_patch, spsolve_patch, solver_patch, pytest.raises(ValueError, match="mismatch"):
        lca._spsolve(lca.technosphere_matrix, rhs)
    assert calls == []


@needs_umfpack
def test_umfpack_invert_technosphere_matrix_uses_umfpack(fixture_dir):
    lca = LCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": "umfpack"},
    )
    lca.load_lci_data()
    calls, (lu_patch, spsolve_patch) = umfpack_only()
    with lu_patch, spsolve_patch:
        inverse = lca.invert_technosphere_matrix()
    assert calls == ["umfpack"]
    assert np.allclose(inverse, np.linalg.inv(lca.technosphere_matrix.toarray()))


@needs_umfpack
def test_umfpack_multi_lca_uses_umfpack(fixture_dir):
    lca = MultiLCA(
        demands=DEMANDS,
        method_config=METHOD_CONFIG,
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": "umfpack"},
    )
    calls, (lu_patch, spsolve_patch) = umfpack_only()
    with lu_patch, spsolve_patch:
        lca.lci()
    lca.lcia()
    assert calls == ["umfpack"]
    expected = reference_scores(fixture_dir)
    for key, value in lca.scores.items():
        assert np.isclose(value, expected[key])


@pytest.mark.parametrize("solver", INSTALLED)
@pytest.mark.parametrize("direction", ["forward", "adjoint"])
def test_fast_scores(solver, direction, fixture_dir):
    lca = FastScoresOnlyMultiLCA(
        demands=DEMANDS,
        method_config=METHOD_CONFIG,
        direction=direction,
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    lca.calculate()
    expected = reference_scores(fixture_dir)
    for (category, demand), value in expected.items():
        assert np.isclose(lca.scores.loc[str(category), demand], value)


def test_fast_scores_superlu_only_when_explicit(fixture_dir):
    """SuperLU is much slower, so `"auto"` doesn't fall back to it."""

    def make(config):
        return FastScoresOnlyMultiLCA(
            demands=DEMANDS,
            method_config=METHOD_CONFIG,
            **example_lca_kwargs(fixture_dir),
            calculation_config=config,
        )

    with (
        patch("bw2calc.fast_scores.PYPARDISO", False),
        patch("bw2calc.fast_scores.UMFPACK", False),
        patch("bw2calc.utils.KLU", False),
    ):
        with pytest.raises(ValueError, match="SuperLU chosen explicitly"):
            make(None).calculate()
        lca = make({"direct_solver": "superlu"})
        lca.calculate()
    expected = reference_scores(fixture_dir)
    for (category, demand), value in expected.items():
        assert np.isclose(lca.scores.loc[str(category), demand], value)


def test_fast_scores_warning_names_solver(fixture_dir):
    solver = LU_SOLVERS[0]
    with pytest.warns(UserWarning, match=f"Using {SOLVER_LABELS[solver]} - "):
        FastScoresOnlyMultiLCA(
            demands=DEMANDS,
            method_config=METHOD_CONFIG,
            **example_lca_kwargs(fixture_dir),
            calculation_config={"direct_solver": solver},
        )


@pytest.mark.parametrize("solver", INSTALLED)
def test_fast_supply_arrays(solver, fixture_dir):
    class FastLCA(LCA, FastSupplyArraysMixin):
        pass

    lca = FastLCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    lca.load_lci_data()
    lca.build_demand_array()
    result = lca.calculate_supply_arrays([lca.demand_array, 2 * lca.demand_array])
    assert np.allclose(result[:, 0], expected_supply(lca))
    assert np.allclose(result[:, 1], 2 * expected_supply(lca))


@pytest.mark.parametrize("solver", INSTALLED)
def test_iterative_lca_reference_and_fallback(solver, fixture_dir):
    lca = IterativeLCA(
        {100: 1},
        **example_lca_kwargs(fixture_dir),
        calculation_config={"direct_solver": solver},
    )
    lca.lci()
    assert lca.solver_stats["reference"] == 1
    assert np.allclose(lca.supply_array, expected_supply(lca))
    with lca._shared_direct_factorization():
        assert np.allclose(lca._direct_solve(lca.demand_array), expected_supply(lca))


def test_config_serializes():
    config = CalculationConfig(direct_solver="klu")
    assert CalculationConfig.model_validate(config.model_dump()).direct_solver == "klu"
