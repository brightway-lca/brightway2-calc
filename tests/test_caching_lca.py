from pathlib import Path
from unittest.mock import patch

import numpy as np

from bw2calc import CachingLCA

fixture_dir = Path(__file__).resolve().parent / "fixtures"


def test_caching_lca_basic():
    packages = [fixture_dir / "basic_fixture.zip"]
    lca = CachingLCA({1: 1}, data_objs=packages)
    lca.lci()
    answer = np.zeros((2,))
    answer[lca.dicts.activity[101]] = 1
    answer[lca.dicts.activity[102]] = 0.5
    assert np.allclose(answer, lca.supply_array)
    assert 1 in lca.cache


def test_caching_lca_reuses_cached_supply_array():
    packages = [fixture_dir / "basic_fixture.zip"]
    lca = CachingLCA({1: 1}, data_objs=packages)
    lca.lci()

    with patch.object(lca, "solve_linear_system", side_effect=AssertionError):
        lca.lci(demand={1: 2})
    answer = np.zeros((2,))
    answer[lca.dicts.activity[101]] = 2
    answer[lca.dicts.activity[102]] = 1
    assert np.allclose(answer, lca.supply_array)


def test_caching_lca_next_before_lci():
    packages = [fixture_dir / "basic_fixture.zip"]
    lca = CachingLCA({1: 1}, data_objs=packages)
    next(lca)
    assert not hasattr(lca, "inventory")


def test_caching_lca_next_monte_carlo():
    packages = [
        fixture_dir / "mc_basic.zip",
    ]
    mc = CachingLCA({3: 1}, data_objs=packages, calculation_config={"use_distributions": True})
    mc.lci()
    mc.lcia()
    first = mc.score
    next(mc)
    assert first != mc.score
    assert np.allclose(
        mc.supply_array, np.linalg.solve(mc.technosphere_matrix.toarray(), mc.demand_array)
    )
