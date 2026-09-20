"""The mirror of the feature contract: what a closure predicts rather than reads."""

import numpy as np
import pytest

from MLCondensateDistributions import (
    TargetGroup,
    TargetSpec,
    admissible_target,
    build_targets,
    saturation_coordinate,
    target_refusal_reason,
)
from MLCondensateDistributions.targets import register_target


def test_a_subgrid_condensate_relation_is_a_target_and_a_grid_mean_is_not():
    for ok in ("n__cloud", "n__cloudfixed", "m2_qc_qc", "m2_qc_w", "m2_ql_qi", "m2_qc_qt"):
        assert admissible_target(ok), ok

    # a host carries these already, so predicting one would be predicting an input
    for refused in ("mean_qc", "mean_ql", "mean_qt", "m2_qt_qt", "m2_qt_w", "n"):
        assert not admissible_target(refused), refused
        assert target_refusal_reason(refused)

    assert "turbulence scheme" in target_refusal_reason("m2_qt_qt")
    assert "grid mean" in target_refusal_reason("mean_qc")


def test_a_group_predicting_an_input_cannot_be_registered():
    with pytest.raises(ValueError, match="mean_qc"):
        register_target(
            TargetGroup(
                name="predicts_an_input",
                predicts=("mean_qc",),
                reads=("mean_qc",),
                kind="spread",
                fn=lambda t, tp, c: 0.0,
            )
        )


def test_a_group_must_read_what_it_predicts():
    with pytest.raises(ValueError, match="without reading"):
        TargetGroup(
            name="unread",
            predicts=("m2_qc_qc",),
            reads=("m2_w_w",),
            kind="spread",
            fn=lambda t, tp, c: 0.0,
        )
    with pytest.raises(ValueError, match="kind"):
        TargetGroup(
            name="bad_kind",
            predicts=("m2_qc_qc",),
            reads=("m2_qc_qc",),
            kind="nonsense",
            fn=lambda t, tp, c: 0.0,
        )


def _row_with_condensate(tp, saturated_row):
    row = dict(saturated_row)
    row["mean_qt"] = row["mean_qt"] + 3.0e-4
    row["n"] = np.array([400.0])
    row["n__cloudfixed"] = np.array([100.0])
    row["m2_qc_qc"] = np.array([4.0e-9])
    row["m2_w_w"] = np.array([0.25])
    row["m2_qc_w"] = np.array([1.0e-5])
    row["m2_qt_qt"] = saturated_row["m2_qt_qt"]
    row["m2_qc_qt"] = np.array([1.0e-9])
    return row


def test_a_fraction_is_the_conditional_count_over_the_total(tp, saturated_row):
    row = _row_with_condensate(tp, saturated_row)
    Y, valid, counts = build_targets(
        row, TargetSpec(("cloud_fraction_fixed",)), tp, dtype=np.float64
    )
    assert valid.all()
    assert Y[0, 0] == pytest.approx(0.25)
    # the count is what fixes the sampling error, and the binomial numerator is Y * counts exactly
    assert counts[0] == 400.0
    assert Y[0, 0] * counts[0] == pytest.approx(100.0)


def test_a_spread_is_in_units_of_the_deficit_spread(tp, saturated_row):
    row = _row_with_condensate(tp, saturated_row)
    Y, _, _ = build_targets(row, TargetSpec(("sigma_qc",)), tp, dtype=np.float64)
    sigma_s = saturation_coordinate(row, tp).sigma_s[0]
    assert Y[0, 0] == pytest.approx(np.sqrt(row["m2_qc_qc"][0]) / sigma_s, rel=1e-12)


def test_a_correlation_is_bounded_by_cauchy_schwarz(tp, saturated_row):
    row = _row_with_condensate(tp, saturated_row)
    Y, _, _ = build_targets(row, TargetSpec(("r_w_qc", "r_qc_qt")), tp, dtype=np.float64)
    assert np.all(np.abs(Y) <= 1.0)
    expected = row["m2_qc_w"][0] / np.sqrt(row["m2_w_w"][0] * row["m2_qc_qc"][0])
    assert Y[0, 0] == pytest.approx(expected, rel=1e-12)


def test_a_zero_spread_makes_a_correlation_unobserved_rather_than_infinite(tp, saturated_row):
    row = _row_with_condensate(tp, saturated_row)
    row["m2_qc_qc"] = np.array([0.0])
    Y, valid, _ = build_targets(row, TargetSpec(("r_w_qc",)), tp, dtype=np.float64)
    assert not valid[0, 0]
    assert Y[0, 0] == 0.0


def test_a_missing_target_column_is_masked(tp, saturated_row):
    # this row carries no phase split, which is the partial-target case
    row = _row_with_condensate(tp, saturated_row)
    spec = TargetSpec(("cloud_fraction_fixed", "sigma_ql"))
    Y, valid, _ = build_targets(row, spec, tp, dtype=np.float64)
    assert valid[0, 0] and not valid[1, 0]
    assert Y[1, 0] == 0.0


def test_the_spec_reports_the_kind_of_each_target():
    spec = TargetSpec(("cloud_fraction_fixed", "sigma_qc", "r_w_qc", "r_qc_qt"))
    assert spec.kinds == ("fraction", "spread", "correlation", "correlation")
    with pytest.raises(ValueError):
        TargetSpec(("sigma_qc", "sigma_qc"))
    with pytest.raises(ValueError):
        TargetSpec(("not_a_target",))
