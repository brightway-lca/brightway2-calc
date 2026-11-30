"""Iterative solving in `FastScoresOnlyMultiLCA` (#202)."""

import warnings
from unittest.mock import patch

import numpy as np
import pytest
from scipy.sparse.linalg import bicgstab

from bw2calc import IterativeLCA
from bw2calc.fast_scores import FastScoresOnlyMultiLCA
from bw2calc.fast_supply_arrays import FastSupplyArraysMixin
from bw2calc.iterative_lca import _tolerance_keyword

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
    """The iterative solver doesn't need PARDISO, UMFPACK, or KLU."""
    with (
        patch("bw2calc.fast_scores.PYPARDISO", False),
        patch("bw2calc.fast_scores.UMFPACK", False),
        patch("bw2calc.utils.KLU", False),
    ):
        yield


def run_bicgstab(A, b, rtol=1e-8, **kwargs):
    """`bicgstab` for wrappers which take `rtol`; SciPy before 1.12 calls it `tol`."""
    return bicgstab(A, b, **{_tolerance_keyword(bicgstab): rtol}, **kwargs)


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
    with pytest.raises(ValueError, match="only supported with PARDISO, UMFPACK, and KLU"):
        make(basic_test_data).calculate()


def test_warm_start_per_demand(basic_test_data, no_fast_solvers):
    x0s = []

    def recording_solver(A, b, x0=None, **kwargs):
        x0s.append(None if x0 is None else np.array(x0))
        return run_bicgstab(A, b, x0=x0, **kwargs)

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
        return run_bicgstab(A, b, x0=x0, **kwargs)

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
    assert lca._use_iterative(len(lca.demand_keys)) is expected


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
        with (
            patch("bw2calc.fast_scores.UMFPACK", True),
            patch.object(FastSupplyArraysMixin, "calculate_supply_arrays") as direct,
        ):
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
    with pytest.raises(ValueError, match="only supported with PARDISO, UMFPACK, and KLU"):
        lca.calculate()


def failing_solver(A, b, x0=None, **kwargs):
    return np.full_like(b, np.nan), 1


def test_direct_fallback_factorizes_once_per_draw(basic_test_data, no_fast_solvers):
    """A draw the iterative stages can't solve isn't factorized again for every demand."""
    from bw2calc import iterative_lca

    lca = make(
        basic_test_data,
        linear_solver="iterative",
        iter_solver=failing_solver,
        fallback_solver=None,
        max_consecutive_failures=None,
    )
    lca.calculate()
    with (
        patch.object(iterative_lca, "PYPARDISO", False),
        patch.object(iterative_lca, "lu_solver", wraps=iterative_lca.lu_solver) as factorize,
    ):
        next(lca)
        assert factorize.call_count == 1
        np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)
        next(lca)
        assert factorize.call_count == 2
        np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)
    assert lca.solver_stats["direct"] == 6
    assert lca._direct_batch is None


def test_raising_solvers_fall_back_to_direct(basic_test_data, no_fast_solvers):
    """An exception from the iterative solvers is a failed stage, not a failed run (#192)."""
    calls = []

    def solver(A, b, **kwargs):
        calls.append(1)
        raise ValueError("indefinite preconditioner")

    lca = make(
        basic_test_data,
        linear_solver="iterative",
        iter_solver=solver,
        fallback_solver=solver,
        max_consecutive_failures=2,
        retry_after=None,
    )
    lca.calculate()
    for _ in range(3):
        next(lca)
        np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)
    # Three demands, two stages, each skipped after two failures
    assert len(calls) == 3 * 2 * 2
    assert lca.solver_stats == {"reference": 3, "direct": 9}


def test_stage_failures_counted_per_demand(basic_test_data, no_fast_solvers):
    """One hard demand is skipped, without the easy demands resetting its failure count."""
    calls = []

    def solver(A, b, x0=None, **kwargs):
        hard = bool(b[hard_row])
        calls.append(hard)
        if hard:
            return failing_solver(A, b)
        return run_bicgstab(A, b, x0=x0, **kwargs)

    lca = make(
        basic_test_data,
        linear_solver="iterative",
        iter_solver=solver,
        fallback_solver=None,
        max_consecutive_failures=2,
        retry_after=None,
    )
    lca.calculate()
    # The second demand is the hard one
    hard_row = lca.demand_matrix[1].indices[0]

    next(lca)
    next(lca)
    assert calls == [False, True, False] * 2
    next(lca)
    # The hard demand's stage is now skipped; the easy ones still run
    assert calls[6:] == [False, False]
    assert lca.solver_stats["iterative"] == 6
    assert lca.solver_stats["direct"] == 3
    np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)


def test_copy_rebuilds_reference(basic_test_data, no_fast_solvers):
    """A copy doesn't share the reference factorization, which with pypardiso is freed when
    the original is garbage collected. `copy.deepcopy` and `pickle` don't work for any LCA
    class yet, because of `DictionaryManager`."""
    import copy

    lca = make(basic_test_data, linear_solver="iterative")
    lca.calculate()
    next(lca)
    assert lca._reference_solve is not None
    lca._get_preconditioner()

    clone = copy.copy(lca)
    assert clone._reference_solve is None
    assert clone._reference_matrix is None
    assert clone._reference_finalizer is None
    assert "_cached_preconditioner" not in vars(clone)
    np.testing.assert_array_equal(clone.guess, lca.guess)
    state = lca.__getstate__()
    assert not any(key.startswith("_reference") for key in state)

    # The original keeps its reference
    assert lca._reference_solve is not None
    next(lca)
    assert lca.solver_stats["reference"] == 3
    np.testing.assert_allclose(lca.supply_array, solve_directly(lca), rtol=1e-6, atol=1e-12)


def test_other_demands_dont_change_warm_starts(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="iterative")
    lca.calculate()
    next(lca)
    guess = lca.guess.copy()

    other = lca.demand_matrix[::-1] * 5
    result = lca.calculate_supply_arrays(other)
    np.testing.assert_allclose(result, solve_directly(lca)[:, ::-1] * 5, rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(lca.guess, guess)

    lca.calculate_supply_arrays(other[:1])
    np.testing.assert_array_equal(lca.guess, guess)


def test_auto_counts_the_demands_given(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="auto", iterative_demand_threshold=4)
    lca.calculate()
    many = [lca.demand_matrix[0].toarray().ravel()] * 4
    with (
        patch.object(lca, "_calculate_iterative") as iterative,
        patch.object(FastSupplyArraysMixin, "calculate_supply_arrays") as direct,
    ):
        lca.calculate_supply_arrays(many[:3])
        iterative.assert_called_once()
        direct.assert_not_called()
        lca.calculate_supply_arrays(many)
        iterative.assert_called_once()
        direct.assert_called_once()


def test_static_calculation_keeps_no_guess(basic_test_data, no_fast_solvers):
    lca = make(basic_test_data, linear_solver="iterative", calculation_config={})
    lca.calculate()
    assert lca.guess is None


def test_no_umfpack_warning_with_iterative(basic_test_data, only_umfpack_available):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make(basic_test_data, linear_solver="iterative")
    with pytest.warns(UserWarning, match="Using UMFPACK"):
        with warnings.catch_warnings():
            warnings.simplefilter("default")
            make(basic_test_data, linear_solver="auto")
