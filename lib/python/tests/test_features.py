"""The column grammar, the admissibility rule, and the dimensionless groups."""

import numpy as np
import pytest

from MLCondensateDistributions import (
    FeatureGroup,
    FeatureSpec,
    admissible_column,
    build_features,
    gaussian_cloud,
    group_reads,
    parse_column,
    refusal_reason,
    saturation_coordinate,
)
from MLCondensateDistributions.features import register_group
from MLCondensateDistributions.schema import Mean, Moment, SampleCount


def test_the_grammar_says_what_a_column_holds():
    assert parse_column("mean_qt") == (Mean("qt"), "all")
    assert parse_column("m2_qt_thetali") == (Moment(("qt", "thetali")), "all")
    assert parse_column("m3_w_w_w") == (Moment(("w", "w", "w")), "all")
    assert parse_column("n") == (SampleCount(), "all")
    assert parse_column("n__cloud") == (SampleCount(), "cloud")
    assert parse_column("mean_ql__cloud") == (Mean("ql"), "cloud")

    # an order that disagrees with the number of factors is a malformed name, not a two-field moment
    with pytest.raises(ValueError):
        parse_column("m3_w_w")
    with pytest.raises(ValueError):
        parse_column("mean_qt_thetali")
    with pytest.raises(ValueError):
        parse_column("nonsense")
    with pytest.raises(ValueError):
        parse_column("mean_qt__")


def test_a_grid_mean_is_a_feature_and_a_subgrid_condensate_relation_is_not():
    # the whole input/output contract, in both directions: a host carries the grid mean of everything
    # it prognoses, condensate included, and carries no subgrid relation at all
    for ok in ("mean_ql", "mean_qi", "mean_qc", "mean_qt", "m2_qt_qt", "m2_qt_w", "z", "extent_x"):
        assert admissible_column(ok), ok

    for refused in ("m2_qc_qc", "m2_ql_w", "m2_qi_qi", "mean_ql__cloud", "n__cloud", "n"):
        assert not admissible_column(refused), refused
        assert refusal_reason(refused)

    # the reason names the condensate field, so a rejection says which one and why
    assert "ql" in refusal_reason("m2_ql_w")
    assert "location" in refusal_reason("lat")


def test_a_group_reading_a_refused_column_cannot_be_registered():
    with pytest.raises(ValueError, match="m2_qc_qc"):
        register_group(
            FeatureGroup(name="peeks_at_the_answer", reads=("m2_qc_qc",), fn=lambda t, tp, c: 0.0)
        )


def test_relative_humidity_is_one_at_saturation(tp, saturated_row):
    X, observed, names = build_features(saturated_row, FeatureSpec(("rh",)), tp, dtype=np.float64)
    assert observed.all()
    # rh reads the liquid water temperature, so an rh of one pins that it used the right temperature
    assert X[0, 0] == pytest.approx(1.0, rel=1e-12)


def test_the_deficit_coordinate_has_its_closed_form(tp, saturated_row):
    row = dict(saturated_row)
    row["mean_qt"] = row["mean_qt"] + 2.0e-4          # supersaturated by a known amount

    X, _, _ = build_features(row, FeatureSpec(("Q1",)), tp, dtype=np.float64)
    # with the cross-moments zero, sigma_s = a_L sqrt(m2_qt_qt) and a_L cancels out of Q1 entirely
    assert X[0, 0] == pytest.approx(2.0e-4 / np.sqrt(row["m2_qt_qt"][0]), rel=1e-12)


def test_delta_eq_is_zero_when_the_cell_is_in_saturation_equilibrium(tp, saturated_row):
    row = dict(saturated_row)
    row["mean_qt"] = row["mean_qt"] + 3.0e-4
    coord = saturation_coordinate(row, tp)

    # hold exactly the condensate a Gaussian deficit of this Q1 would: the equilibrium the warm
    # closures assume, where the departure is zero by definition
    _, ql_over_sigma = gaussian_cloud(coord.Q1[0])
    row["mean_qc"] = np.array([ql_over_sigma * coord.sigma_s[0]])

    X, _, _ = build_features(row, FeatureSpec(("delta_eq",)), tp, dtype=np.float64)
    assert X[0, 0] == pytest.approx(0.0, abs=1e-12)

    # and is positive when the cell holds more than the resolved state can explain
    row["mean_qc"] = row["mean_qc"] * 2
    assert build_features(row, FeatureSpec(("delta_eq",)), tp, dtype=np.float64)[0][0, 0] > 0


def test_s_iw_vanishes_at_the_triple_point(tp, saturated_row):
    row = dict(saturated_row)
    row["mean_ta"] = np.array([tp.T0])
    X, _, _ = build_features(row, FeatureSpec(("s_iw",)), tp, dtype=np.float64)
    # liquid and ice saturation coincide at the triple point by construction of the curves
    assert X[0, 0] == pytest.approx(0.0, abs=1e-12)


def test_a_missing_column_is_masked_rather_than_imputed(tp, saturated_row):
    # x_liq needs mean_ql and mean_qc, which this row does not carry
    spec = FeatureSpec(("rh", "x_liq"))
    X, observed, names = build_features(saturated_row, spec, tp, dtype=np.float64)

    assert names == ["rh", "x_liq"]
    assert observed[0, 0] and not observed[1, 0]
    assert X[1, 0] == 0.0          # zero and unobserved, never a substituted value


def test_a_non_finite_group_is_unobserved(tp, saturated_row):
    row = dict(saturated_row)
    row["mean_qc"] = np.array([1.0e-5])
    row["mean_ql"] = np.array([0.0])
    row["m2_qt_qt"] = np.array([0.0])          # sigma_s is zero, so Q1 has nothing to divide by

    X, observed, _ = build_features(row, FeatureSpec(("Q1", "x_liq")), tp, dtype=np.float64)
    assert not observed[0, 0]
    assert X[0, 0] == 0.0
    assert observed[1, 0]          # x_liq needs no coordinate and stays observed


def test_the_spec_is_what_sizes_the_input():
    assert len(FeatureSpec(("Q1", "rh")).groups) == 2
    with pytest.raises(ValueError):
        FeatureSpec(())
    with pytest.raises(ValueError):
        FeatureSpec(("Q1", "Q1"))
    with pytest.raises(ValueError):
        FeatureSpec(("not_a_group",))


def test_group_reads_lists_every_column_once():
    cols = group_reads(("Q1", "rh", "log_p"))
    assert len(cols) == len(set(cols))
    assert "mean_p" in cols and "m2_qt_qt" in cols
