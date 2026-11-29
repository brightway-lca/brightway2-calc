"""Iterative solving in `FastScoresOnlyMultiLCA` (#202)."""

import warnings
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse.linalg import bicgstab

from bw2calc import IterativeLCA
from bw2calc.fast_scores import FastScoresOnlyMultiLCA
from bw2calc.fast_supply_arrays import FastSupplyArraysMixin

MC_CONFIG = {"use_distributions": True, "seed": 42}


@pytest.fixture(autouse=True)
def ignore_umfpack_warning():
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Using UMFPACK")
        # The test fixtures have no reference exchange flags
        warnings.filterwarnings("ignore", message="No reference exchange flags")
        yield


def make(data, **kwargs):
    kwargs.setdefault("calculation_config", MC_CONFIG)
    return FastScoresOnlyMultiLCA(
        demands=data["demands"],
        method_config=data["config"],
        data_objs=data["dps"],
        direction="forward",
        **kwargs,
    )


@pytest.fixture
def no_fast_solvers():
    """The iterative solver doesn't need PARDISO or UMFPACK."""
    with (
        patch("bw2calc.fast_scores.PYPARDISO", False),
        patch("bw2calc.fast_scores.UMFPACK", False),
    ):
        yield


def solve_directly(lca):
    """Supply arrays for the current matrices, with a dense direct solve."""
    matrix = lca.technosphere_matrix.toarray()
    demands = lca.demand_matrix.toarray().T
    return np.linalg.solve(matrix, demands)


def test_linear_solver_default_and_validation(basic_test_data):
    assert make(basic_test_data).linear_solver == "direct"
    with pytest.raises(ValueError, match="Invalid linear_solver"):
        make(basic_test_data, linear_solver="nope")
    lca = make(basic_test_data)
    with pytest.raises(ValueError, match="Invalid linear_solver"):
        lca.linear_solver = "nope"


def test_iterative_monte_carlo_matches_direct(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="iterative")
    lca.calculate()
    np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)
    # One direct solve builds the reference; the other demands reuse it
    assert lca.solver_stats == {"reference": 3}

    for _ in range(5):
        next(lca)
        expected = solve_directly(lca)
        np.testing.assert_allclose(lca.supply_array, expected, rtol=1e-6, atol=1e-12)
        scores = np.vstack(list(lca.precalculated.values())) @ expected
        np.testing.assert_allclose(lca.scores.values, scores, rtol=1e-6, atol=1e-12)

    assert lca.solver_stats["reference"] == 3
    assert sum(lca.solver_stats.values()) == 3 * 6
    assert lca.solver_stats["iterative"] > 0


def test_iterative_without_fast_solvers_direct_raises(basic_test_data, no_fast_solvers):
    with pytest.raises(ValueError, match="only supported with PARDISO and UMFPACK"):
        make(basic_test_data).calculate()


def test_warm_start_per_demand(basic_test_data, no_fast_solvers):
    x0s = []

    def recording_solver(A, b, x0=None, **kwargs):
        x0s.append(None if x0 is None else np.array(x0))
        return bicgstab(A, b, x0=x0, **kwargs)

    lca = make(basic_test_data, linear_solver="iterative", iter_solver=recording_solver)
    lca.calculate()
    previous = lca.supply_array.copy()
    np.testing.assert_array_equal(lca.guess, previous)
    # Not the same object: changing `supply_array` mustn't change the warm starts
    assert lca.guess is not lca.supply_array

    next(lca)
    assert len(x0s) == 3
    for index, x0 in enumerate(x0s):
        np.testing.assert_array_equal(x0, previous[:, index])
    np.testing.assert_array_equal(lca.guess, lca.supply_array)


def test_no_warm_start(basic_test_data, no_fast_solvers):
    x0s = []

    def recording_solver(A, b, x0=None, **kwargs):
        x0s.append(x0)
        return bicgstab(A, b, x0=x0, **kwargs)

    lca = make(
        basic_test_data, linear_solver="iterative", iter_solver=recording_solver, use_guess=False
    )
    lca.calculate()
    next(lca)
    assert x0s == [None] * 3
    assert lca.guess is None


def test_preconditioner_shared_by_demands(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="iterative")
    lca.calculate()
    with patch.object(lca, "build_preconditioner", wraps=lca.build_preconditioner) as build:
        next(lca)
        next(lca)
    assert lca.solver_stats["iterative"] == 6
    # Once per iteration, not once per demand
    assert build.call_count == 2


def test_reset_reference(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="iterative")
    lca.calculate()
    next(lca)
    assert lca.solver_stats["reference"] == 3

    lca.reset_reference()
    assert lca._reference_solve is None
    next(lca)
    # The first demand of this draw built a new reference, which the others used
    assert lca.solver_stats["reference"] == 6
    np.testing.assert_allclose(lca._reference_matrix.toarray(), lca.technosphere_matrix.toarray())
    np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize(
    "calculation_config, threshold, expected",
    [
        (MC_CONFIG, 8, True),
        (MC_CONFIG, 3, False),
        ({}, 8, False),
    ],
)
def test_auto_linear_solver(basic_test_data, calculation_config, threshold, expected):
    lca = make(
        basic_test_data,
        linear_solver="auto",
        iterative_demand_threshold=threshold,
        calculation_config=calculation_config,
    )
    lca._load_datapackages()
    assert lca._use_iterative() is expected


def test_auto_linear_solver_uses_iterative(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="auto")
    lca.calculate()
    next(lca)
    assert lca.solver_stats["reference"] == 3
    assert sum(lca.solver_stats.values()) == 6


def test_direct_linear_solver_doesnt_use_iterative(basic_test_data):
    lca = make(basic_test_data)
    with patch.object(lca, "_calculate_iterative") as iterative:
        lca._load_datapackages()
        lca.build_precalculated()
        with patch.object(FastSupplyArraysMixin, "calculate_supply_arrays") as direct:
            direct.return_value = np.zeros((lca.technosphere_matrix.shape[0], 3))
            lca.calculate()
    iterative.assert_not_called()
    direct.assert_called_once()


def test_iterative_lca_reset_reference(basic_test_data):
    lca = IterativeLCA(
        demand={100: 1},
        data_objs=basic_test_data["dps"],
        calculation_config=MC_CONFIG,
    )
    lca.lci()
    assert lca.solver_stats == {"reference": 1}
    next(lca)
    lca.reset_reference()
    assert lca._reference_solve is None
    next(lca)
    assert lca.solver_stats["reference"] == 2


def test_adjoint_without_fast_solvers_raises(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="auto", calculation_config={})
    lca.direction = "adjoint"
    with pytest.raises(ValueError, match="only supported with PARDISO and UMFPACK"):
        lca.calculate()
