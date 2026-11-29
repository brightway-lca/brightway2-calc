import warnings

import bw_processing as bwp
import numpy as np
import pytest
from pydantic import ValidationError
from scipy.sparse import SparseEfficiencyWarning

from bw2calc import LCA, MultiLCA
from bw2calc.calculation_config import CalculationConfig
from bw2calc.method_config import MethodConfig

# Products 1, 2; activities 101, 102. Activity 101 makes 1.0 of product 1 and has exchanges
# with product 2 that are meant to cancel exactly: +1.0, -0.7, -0.2, -0.1. Summed, they leave
# round-off residue of about 1e-17 at (2, 101).
CANCELLING = [1.0, -0.7, -0.2, -0.1]


def biosphere(dp):
    dp.add_persistent_vector(
        matrix="biosphere_matrix",
        data_array=np.array([1.0, 2.0]),
        name="biosphere",
        indices_array=np.array([(201, 101), (201, 102)], dtype=bwp.INDICES_DTYPE),
    )


def characterization(dp):
    dp.add_persistent_vector(
        matrix="characterization_matrix",
        data_array=np.array([1.0]),
        name="cf",
        indices_array=np.array([(201, 0)], dtype=bwp.INDICES_DTYPE),
        global_index=0,
        nrows=1,
    )


def production(dp):
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([1.0, 1.0, 0.5]),
        name="production",
        indices_array=np.array([(1, 101), (2, 102), (1, 102)], dtype=bwp.INDICES_DTYPE),
        flip_array=np.array([False, False, True]),
    )


def package(**kwargs):
    dp = bwp.create_datapackage(**kwargs)
    production(dp)
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array(CANCELLING),
        name="cancelling",
        indices_array=np.array([(2, 101)] * 4, dtype=bwp.INDICES_DTYPE),
    )
    biosphere(dp)
    characterization(dp)
    return dp


def entry(lca, product=2, activity=101):
    """The value at (product, activity), which must be stored."""
    matrix = lca.technosphere_matrix.tocsr()
    row, col = lca.dicts.product[product], lca.dicts.activity[activity]
    stored = matrix.indices[matrix.indptr[row] : matrix.indptr[row + 1]]
    assert col in stored
    return matrix[row, col]


def test_config_default():
    assert CalculationConfig().cancellation_tolerance == "round-off"
    assert CalculationConfig(cancellation_tolerance=1e-12).cancellation_tolerance == 1e-12
    assert CalculationConfig(cancellation_tolerance=None).cancellation_tolerance is None
    for value in (-1, 1, 2.5, float("inf"), float("nan"), "roundoff"):
        with pytest.raises(ValidationError):
            CalculationConfig(cancellation_tolerance=value)


def test_residue_without_snapping():
    lca = LCA({1: 1}, data_objs=[package()], calculation_config={"cancellation_tolerance": None})
    lca.lci()
    assert entry(lca) != 0
    assert abs(entry(lca)) < 1e-15
    assert lca.cancelled_products == []


def test_snap_on_load():
    lca = LCA({1: 1}, data_objs=[package()])
    lca.lci()
    assert entry(lca) == 0.0
    assert lca.cancelled_products == [2]
    # The entry stays stored, so the sparsity pattern doesn't change
    assert lca.technosphere_matrix.nnz == 4
    assert np.allclose(lca.supply_array, [1, 0])
    assert lca.technosphere_matrix[0, 0] == 1.0


def test_snap_lcia_unchanged():
    lca = LCA({2: 1}, data_objs=[package()])
    lca.lci()
    lca.lcia()
    assert np.isclose(lca.score, 0.5 * 1 + 2)


def test_small_value_not_snapped():
    dp = bwp.create_datapackage()
    production(dp)
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([1e-17]),
        name="small",
        indices_array=np.array([(2, 101)], dtype=bwp.INDICES_DTYPE),
    )
    lca = LCA({1: 1}, data_objs=[dp])
    lca.lci()
    assert entry(lca) == 1e-17
    assert lca.cancelled_products == []


def test_not_cancelling_not_snapped():
    dp = bwp.create_datapackage()
    production(dp)
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([1.0, -0.7, -0.2]),
        name="not-cancelling",
        indices_array=np.array([(2, 101)] * 3, dtype=bwp.INDICES_DTYPE),
    )
    lca = LCA({1: 1}, data_objs=[dp])
    lca.lci()
    assert np.isclose(entry(lca), 0.1)
    assert lca.cancelled_products == []


def test_tolerance_is_relative_to_gross():
    dp = bwp.create_datapackage()
    production(dp)
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([1.0, -0.999999]),
        name="nearly-cancelling",
        indices_array=np.array([(2, 101)] * 2, dtype=bwp.INDICES_DTYPE),
    )
    lca = LCA({1: 1}, data_objs=[dp])
    lca.lci()
    assert entry(lca) != 0
    lca = LCA({1: 1}, data_objs=[dp], calculation_config={"cancellation_tolerance": 1e-5})
    lca.lci()
    assert entry(lca) == 0


def split_packages(sum_inter_duplicates):
    first = bwp.create_datapackage()
    production(first)
    first.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([1.0]),
        name="positive",
        indices_array=np.array([(2, 101)], dtype=bwp.INDICES_DTYPE),
    )
    biosphere(first)
    second = bwp.create_datapackage(sum_inter_duplicates=sum_inter_duplicates)
    second.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([-0.7, -0.2, -0.1]),
        name="negative",
        indices_array=np.array([(2, 101)] * 3, dtype=bwp.INDICES_DTYPE),
    )
    return [first, second]


def test_snap_sum_inter_duplicates():
    lca = LCA(
        {1: 1}, data_objs=split_packages(True), calculation_config={"cancellation_tolerance": None}
    )
    lca.lci()
    assert entry(lca) != 0
    assert abs(entry(lca)) < 1e-15

    lca = LCA({1: 1}, data_objs=split_packages(True))
    lca.lci()
    assert entry(lca) == 0
    assert lca.cancelled_products == [2]


def test_overwriting_package_resets_gross():
    # The second package overwrites the first, so the entry is -1.0 and isn't cancelled
    lca = LCA({1: 1}, data_objs=split_packages(False))
    lca.lci()
    assert np.isclose(entry(lca), -1.0)
    assert lca.cancelled_products == []


def test_snap_not_aggregated():
    # Without ``sum_intra_duplicates``, each value is a separate group's entry
    first = bwp.create_datapackage()
    production(first)
    biosphere(first)
    dp = [first]
    for index, value in enumerate(CANCELLING):
        other = bwp.create_datapackage(sum_intra_duplicates=False, sum_inter_duplicates=True)
        other.add_persistent_vector(
            matrix="technosphere_matrix",
            data_array=np.array([value]),
            name=f"cancelling-{index}",
            indices_array=np.array([(2, 101)], dtype=bwp.INDICES_DTYPE),
        )
        dp.append(other)
    lca = LCA({1: 1}, data_objs=dp, calculation_config={"cancellation_tolerance": None})
    lca.lci()
    assert entry(lca) != 0
    lca = LCA({1: 1}, data_objs=dp)
    lca.lci()
    assert entry(lca) == 0
    assert lca.cancelled_products == [2]


def array_package():
    # Column 0 cancels, column 1 doesn't
    dp = bwp.create_datapackage(sequential=True)
    production(dp)
    dp.add_persistent_array(
        matrix="technosphere_matrix",
        data_array=np.array([[1.0, 1.0], [-0.7, -0.7], [-0.2, -0.2], [-0.1, -0.05]]),
        name="cancelling",
        indices_array=np.array([(2, 101)] * 4, dtype=bwp.INDICES_DTYPE),
    )
    biosphere(dp)
    characterization(dp)
    return dp


def test_snap_monte_carlo():
    lca = LCA({1: 1}, data_objs=[array_package()], calculation_config={"use_arrays": True})
    lca.lci()
    assert entry(lca) == 0
    assert lca.cancelled_products == [2]

    next(lca)
    assert np.isclose(entry(lca), 0.05)
    assert lca.cancelled_products == []

    next(lca)
    assert entry(lca) == 0
    assert lca.cancelled_products == [2]
    assert lca.technosphere_matrix.nnz == 4


def test_monte_carlo_without_snapping():
    lca = LCA(
        {1: 1},
        data_objs=[array_package()],
        calculation_config={"use_arrays": True, "cancellation_tolerance": None},
    )
    lca.lci()
    assert entry(lca) != 0
    next(lca)
    next(lca)
    assert entry(lca) != 0
    assert abs(entry(lca)) < 1e-15


def test_snap_before_after_matrix_iteration():
    seen = []

    class Hooked(LCA):
        def after_matrix_iteration(self):
            seen.append(entry(self))

    lca = Hooked({1: 1}, data_objs=[array_package()], calculation_config={"use_arrays": True})
    lca.lci()
    next(lca)
    next(lca)
    assert seen[0] != 0
    assert seen[1] == 0


def test_snap_multi_lca():
    mlca = MultiLCA(
        demands={"x": {1: 1}},
        method_config=MethodConfig(impact_categories=[("a",)]),
        data_objs=[array_package()],
        calculation_config={"use_arrays": True},
    )
    mlca.lci()
    assert entry(mlca) == 0
    assert mlca.cancelled_products == [2]
    next(mlca)
    assert np.isclose(entry(mlca), 0.05)
    assert mlca.cancelled_products == []
    next(mlca)
    assert entry(mlca) == 0


@pytest.mark.parametrize("values", [[np.inf, 1.0], [-np.inf, 1.0]])
def test_infinite_not_snapped(values):
    dp = bwp.create_datapackage()
    production(dp)
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array(values),
        name="infinite",
        indices_array=np.array([(2, 101)] * 2, dtype=bwp.INDICES_DTYPE),
    )
    lca = LCA({1: 1}, data_objs=[dp])
    lca.load_lci_data()
    assert not np.isfinite(entry(lca))
    assert lca.cancelled_products == []


def test_cancelled_products_before_loading():
    assert LCA({1: 1}, data_objs=[package()]).cancelled_products == []
    mlca = MultiLCA(
        demands={"x": {1: 1}},
        method_config=MethodConfig(impact_categories=[("a",)]),
        data_objs=[package()],
    )
    assert mlca.cancelled_products == []


def test_positions_rebuilt_after_structure_change():
    lca = LCA({1: 1}, data_objs=[array_package()], calculation_config={"use_arrays": True})
    lca.lci()
    assert entry(lca) == 0
    # Drop the stored zero, so the cached positions no longer fit `matrix.data`. On a copy,
    # as the index arrays of the original can be read-only.
    pruned = lca.technosphere_mm.matrix.copy()
    pruned.eliminate_zeros()
    assert pruned.nnz == 3
    lca.technosphere_matrix = lca.technosphere_mm.matrix = pruned

    with warnings.catch_warnings():
        # matrix_utils inserts the entry again
        warnings.simplefilter("ignore", SparseEfficiencyWarning)
        next(lca)
    assert np.isclose(entry(lca), 0.05)
    assert lca.cancelled_products == []
    assert np.allclose(lca.technosphere_matrix.toarray(), [[1, -0.5], [0.05, 1]])

    next(lca)
    assert entry(lca) == 0
    assert lca.cancelled_products == [2]
    assert np.allclose(lca.technosphere_matrix.toarray(), [[1, -0.5], [0, 1]])


def exact_small_net(values=(1e6, -1e6, 1e-7)):
    # Sums to exactly 1e-7, which is 5e-14 of the gross: small, but not round-off
    dp = bwp.create_datapackage()
    production(dp)
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array(values),
        name="small-net",
        indices_array=np.array([(2, 101)] * len(values), dtype=bwp.INDICES_DTYPE),
    )
    return dp


def test_round_off_keeps_real_small_net():
    lca = LCA({1: 1}, data_objs=[exact_small_net()])
    lca.load_lci_data()
    assert entry(lca) == 1e-7
    assert lca.cancelled_products == []


def test_fixed_tolerance_drops_real_small_net():
    lca = LCA(
        {1: 1}, data_objs=[exact_small_net()], calculation_config={"cancellation_tolerance": 1e-12}
    )
    lca.load_lci_data()
    assert entry(lca) == 0
    assert lca.cancelled_products == [2]


def test_round_off_bound_grows_with_number_of_values():
    # Ten times 0.1 is 1 - 1.1e-16, so the entry is the round-off of eleven values
    dp = exact_small_net([-1.0] + [0.1] * 10)
    lca = LCA({1: 1}, data_objs=[dp], calculation_config={"cancellation_tolerance": None})
    lca.load_lci_data()
    assert entry(lca) != 0
    lca = LCA({1: 1}, data_objs=[dp])
    lca.load_lci_data()
    assert entry(lca) == 0


def test_round_off_never_snaps_single_value_per_group():
    # One value overwritten by another package: one value built the entry
    first = exact_small_net([1.0])
    second = bwp.create_datapackage()
    second.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([5e-324]),
        name="tiny",
        indices_array=np.array([(2, 101)], dtype=bwp.INDICES_DTYPE),
    )
    lca = LCA({1: 1}, data_objs=[first, second])
    lca.load_lci_data()
    assert entry(lca) == 5e-324
    assert lca.cancelled_products == []


def test_unknown_tolerance_string():
    from bw2calc.utils import snap_cancelled_entries

    lca = LCA({1: 1}, data_objs=[package()])
    lca.load_lci_data()
    with pytest.raises(ValueError):
        snap_cancelled_entries(lca.technosphere_mm, "exact")
