try:
    import bw2data as bd
    import bw2io as bi
    from bw2data.tests import bw2test
except ImportError:

    def bw2test(func):
        return func

    bd = None

import json
from pathlib import Path

import bw_processing as bwp
import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

import bw2calc as bc

fixture_dir = Path(__file__).resolve().parent / "fixtures"


def frames(one, two):
    assert_frame_equal(
        one.reindex(sorted(one.columns), axis=1),
        two.reindex(sorted(two.columns), axis=1),
        rtol=1e-04,
        atol=1e-04,
        check_dtype=False,
    )


@pytest.fixture
def basic_example():
    mapping = dict(json.load(open(fixture_dir / "bw2io_example_db_mapping.json")))
    packages = [
        fixture_dir / "bw2io_example_db.zip",
        fixture_dir / "ipcc_simple.zip",
    ]

    lca = bc.LCA(
        {mapping["Driving an electric car"]: 1},
        data_objs=packages,
    )
    lca.lci()
    lca.lcia()

    return lca, mapping


def test_to_dataframe_basic(basic_example):
    lca, mapping = basic_example

    elec = mapping["Electricity"]
    steel = mapping["Steel"]
    co2 = mapping["CO2"]

    df = lca.to_dataframe(annotate=False)

    expected = pd.DataFrame(
        [
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.16800001296144934,
                "col_id": elec,
                "col_index": lca.dicts.activity[elec],
            },
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.014481599635022317,
                "col_id": steel,
                "col_index": lca.dicts.activity[steel],
            },
        ]
    )
    frames(expected, df)


def test_to_dataframe_inventory_matrix(basic_example):
    lca, mapping = basic_example

    elec = mapping["Electricity"]
    steel = mapping["Steel"]
    co2 = mapping["CO2"]

    df = lca.to_dataframe(matrix_label="inventory", annotate=False)

    expected = pd.DataFrame(
        [
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.16800001296144934,
                "col_id": elec,
                "col_index": lca.dicts.activity[elec],
            },
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.014481599635022317,
                "col_id": steel,
                "col_index": lca.dicts.activity[steel],
            },
        ]
    )
    frames(expected, df)


def test_to_dataframe_characterization_matrix(basic_example):
    lca, mapping = basic_example

    co2 = mapping["CO2"]

    df = lca.to_dataframe(matrix_label="characterization_matrix", annotate=False)

    expected = pd.DataFrame(
        [
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 1,
                "col_id": co2,
                "col_index": lca.dicts.biosphere[co2],
            }
        ]
    )
    frames(expected, df)


def test_to_dataframe_technosphere_matrix(basic_example):
    lca, mapping = basic_example

    elec = mapping["Electricity"]
    steel = mapping["Steel"]
    batt = mapping["Electric car battery"]
    ecar = mapping["Electric car"]
    ccar = mapping["Combustion car"]

    df = lca.to_dataframe(matrix_label="technosphere_matrix", annotate=False, cutoff=4)

    expected = pd.DataFrame(
        [
            {
                "row_id": elec,
                "row_index": lca.dicts.product[elec],
                "amount": -2000,
                "col_id": batt,
                "col_index": lca.dicts.activity[batt],
            },
            {
                "row_id": steel,
                "row_index": lca.dicts.product[steel],
                "amount": -1921,
                "col_id": ecar,
                "col_index": lca.dicts.activity[ecar],
            },
            {
                "row_id": steel,
                "row_index": lca.dicts.product[steel],
                "amount": -1641,
                "col_id": ccar,
                "col_index": lca.dicts.activity[ccar],
            },
            {
                "row_id": steel,
                "row_index": lca.dicts.product[steel],
                "amount": -9.880000114440918,
                "col_id": batt,
                "col_index": lca.dicts.activity[batt],
            },
        ]
    )
    frames(expected, df)


def test_to_dataframe_biosphere_matrix(basic_example):
    lca, mapping = basic_example

    co2 = mapping["CO2"]
    elec = mapping["Electricity"]
    steel = mapping["Steel"]
    ccar = mapping["Driving an combustion car"]

    df = lca.to_dataframe(matrix_label="biosphere_matrix", annotate=False)

    expected = pd.DataFrame(
        [
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 1.5,
                "col_id": steel,
                "col_index": lca.dicts.activity[steel],
            },
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.6,
                "col_id": elec,
                "col_index": lca.dicts.activity[elec],
            },
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.1426,
                "col_id": ccar,
                "col_index": lca.dicts.activity[ccar],
            },
        ]
    )
    frames(expected, df)


def test_to_dataframe_number_cutoff(basic_example):
    lca, mapping = basic_example

    elec = mapping["Electricity"]
    co2 = mapping["CO2"]

    df = lca.to_dataframe(annotate=False, cutoff=1)

    expected = pd.DataFrame(
        [
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.16800001296144934,
                "col_id": elec,
                "col_index": lca.dicts.activity[elec],
            }
        ]
    )
    frames(expected, df)


def test_to_dataframe_fraction_cutoff(basic_example):
    lca, mapping = basic_example

    elec = mapping["Electricity"]
    steel = mapping["Steel"]
    co2 = mapping["CO2"]

    df = lca.to_dataframe(annotate=False)

    expected = pd.DataFrame(
        [
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.16800001296144934,
                "col_id": elec,
                "col_index": lca.dicts.activity[elec],
            },
            {
                "row_id": co2,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.014481599635022317,
                "col_id": steel,
                "col_index": lca.dicts.activity[steel],
            },
        ]
    )
    frames(expected, df)


def test_to_dataframe_custom_mappings(basic_example):
    lca, mapping = basic_example

    elec = mapping["Electricity"]
    steel = mapping["Steel"]
    co2 = mapping["CO2"]

    df = lca.to_dataframe(
        annotate=False,
        row_dict={lca.dicts.biosphere[co2]: 111},
        col_dict={
            lca.dicts.activity[steel]: 201,
            lca.dicts.activity[elec]: 202,
        },
    )

    expected = pd.DataFrame(
        [
            {
                "row_id": 111,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.16800001296144934,
                "col_id": 202,
                "col_index": lca.dicts.activity[elec],
            },
            {
                "row_id": 111,
                "row_index": lca.dicts.biosphere[co2],
                "amount": 0.014481599635022317,
                "col_id": 201,
                "col_index": lca.dicts.activity[steel],
            },
        ]
    )
    print(df)
    frames(expected, df)


@pytest.mark.skipif(not bd, reason="bw2data not installed")
@bw2test
def test_to_dataframe_annotated(basic_example):
    bi.add_example_database()

    co2 = bd.get_node(code="CO2")
    steel = bd.get_node(code="Steel")
    elec = bd.get_node(code="Electricity")
    driving = bd.get_node(code="Driving an electric car")

    lca = bc.LCA({driving: 1}, method=("IPCC", "simple"))
    lca.lci()
    lca.lcia()

    df = lca.to_dataframe()

    expected = pd.DataFrame(
        [
            {
                "row_id": co2.id,
                "row_index": lca.dicts.biosphere[co2.id],
                "row_code": co2["code"],
                "row_database": co2["database"],
                "row_location": None,
                "row_categories": None,
                "row_type": co2["type"],
                "row_name": co2["name"],
                "row_unit": co2["unit"],
                "row_product": None,
                "amount": 0.16800001296144934,
                "col_id": elec.id,
                "col_index": lca.dicts.activity[elec.id],
                "col_code": elec["code"],
                "col_database": elec["database"],
                "col_location": elec["location"],
                "col_name": elec["name"],
                "col_reference_product": elec["reference product"],
                "col_type": elec["type"],
                "col_unit": elec["unit"],
            },
            {
                "row_id": co2.id,
                "row_index": lca.dicts.biosphere[co2.id],
                "row_code": co2["code"],
                "row_database": co2["database"],
                "row_location": None,
                "row_categories": None,
                "row_type": co2["type"],
                "row_name": co2["name"],
                "row_unit": co2["unit"],
                "row_product": None,
                "amount": 0.014481599635022317,
                "col_id": steel.id,
                "col_index": lca.dicts.activity[steel.id],
                "col_code": steel["code"],
                "col_database": steel["database"],
                "col_location": steel["location"],
                "col_name": steel["name"],
                "col_reference_product": steel["reference product"],
                "col_type": steel["type"],
                "col_unit": steel["unit"],
            },
        ]
    )
    frames(expected, df)


@pytest.mark.skipif(not bd, reason="bw2data not installed")
@bw2test
def test_to_dataframe_annotated_no_rows():
    bi.add_example_database()
    driving = bd.get_node(code="Driving an electric car")
    database = bd.Database(driving["database"])
    other_flow = database.new_node(code="other", name="other", type="emission")
    other_flow.save()
    # No process in the example database emits this flow, so its score is zero
    unused = bd.Method(("unused",))
    unused.register()
    unused.write([(other_flow.id, 1.0)])

    lca = bc.LCA({driving: 1}, method=("IPCC", "simple"))
    lca.lci()
    lca.lcia()
    expected = lca.to_dataframe()
    assert len(expected) == 2

    # The largest entry is 92% of the total
    df = lca.to_dataframe(cutoff=0.95, cutoff_mode="fraction")
    assert len(df) == 0
    assert list(df.columns) == list(expected.columns)

    lca.switch_method(("unused",))
    lca.lcia()
    assert lca.score == 0
    for annotate in (True, False):
        df = lca.to_dataframe(annotate=annotate)
        assert len(df) == 0
        if annotate:
            assert list(df.columns) == list(expected.columns)
        # Node ids are too large for floats, so they must stay integers when concatenating
        combined = pd.concat([expected, df])
        assert combined["row_id"].tolist() == expected["row_id"].tolist()
        assert combined["col_id"].tolist() == expected["col_id"].tolist()


def _three_process_lca(characterization_factors):
    """One unit of each of three processes, each emitting one unit of its own flow."""
    dp = bwp.create_datapackage()
    dp.add_persistent_vector(
        matrix="technosphere_matrix",
        data_array=np.array([1.0, 1, 1]),
        name="t",
        indices_array=np.array([(1, 101), (2, 102), (3, 103)], dtype=bwp.INDICES_DTYPE),
    )
    dp.add_persistent_vector(
        matrix="biosphere_matrix",
        data_array=np.array([1.0, 1, 1]),
        name="b",
        indices_array=np.array([(201, 101), (202, 102), (203, 103)], dtype=bwp.INDICES_DTYPE),
    )
    dp.add_persistent_vector(
        matrix="characterization_matrix",
        data_array=np.array(characterization_factors, dtype=float),
        name="c",
        indices_array=np.array([(201, 0), (202, 0), (203, 0)], dtype=bwp.INDICES_DTYPE),
        global_index=0,
    )
    lca = bc.LCA({1: 1, 2: 1, 3: 1}, data_objs=[dp])
    lca.lci()
    lca.lcia()
    return lca


def test_to_dataframe_fraction_cutoff_negative_score():
    lca = _three_process_lca([-10, -10, 1])
    assert lca.score == -19

    # Threshold is 0.4 * 21; with the signed total it would be negative and keep every row
    df = lca.to_dataframe(cutoff=0.4, cutoff_mode="fraction", annotate=False)
    assert sorted(df["amount"]) == [-10, -10]


def test_to_dataframe_fraction_cutoff_cancelling_values():
    lca = _three_process_lca([-10, 10, 1])
    assert lca.score == 1

    # Threshold is 0.4 * 21; with the signed total it would be 0.4 and keep every row
    df = lca.to_dataframe(cutoff=0.4, cutoff_mode="fraction", annotate=False)
    assert sorted(df["amount"]) == [-10, 10]
