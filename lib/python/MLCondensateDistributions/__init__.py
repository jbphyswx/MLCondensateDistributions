"""Learned subgrid condensate closures.

    from MLCondensateDistributions import (
        FeatureSpec, TargetSpec, build_features, build_targets, fit, read_partition,
    )

    df, meta = read_partition(root, "swirl_lm", "blocks", case)
    spec_in, spec_out = FeatureSpec(PROGNOSTIC_GROUPS), TargetSpec(CONDENSATE_TARGETS)
    X, observed, names = build_features(df, spec_in, tp)
    Y, valid, counts = build_targets(df, spec_out, tp)
    result = fit(X, Y, valid, spec_out.kinds, counts)
"""

from .architectures import CondensateMLP, MaskedCondensateMLP
from .closures import (
    SATURATION_COLUMNS,
    gaussian_cloud,
    saturation_coordinate,
    saturation_deficit,
    sigma_saturation_deficit,
)
from .features import (
    PROGNOSTIC_GROUPS,
    THIRD_MOMENT_GROUPS,
    FeatureGroup,
    FeatureSpec,
    admissible_column,
    build_features,
    group_reads,
    refusal_reason,
    registered_groups,
)
from .objective import (
    KINDS,
    LossPlan,
    batch_loss,
    binomial_nll,
    breakdown,
    gaussian_chisq,
    prob_floor,
    sampling_variance,
)
from .schema import SCHEMA_VERSION, parse_column
from .store import StoreMetadata, list_partitions, read_partition, read_stamp
from .targets import (
    CONDENSATE_TARGETS,
    TARGET_KINDS,
    TargetGroup,
    TargetSpec,
    admissible_target,
    build_targets,
    registered_targets,
    target_predicts,
    target_reads,
    target_refusal_reason,
)
from .thermodynamics import Thermodynamics
from .training import case_keys, evaluate, fit, split_by_case

__all__ = [
    "CONDENSATE_TARGETS",
    "KINDS",
    "PROGNOSTIC_GROUPS",
    "SATURATION_COLUMNS",
    "SCHEMA_VERSION",
    "TARGET_KINDS",
    "THIRD_MOMENT_GROUPS",
    "CondensateMLP",
    "FeatureGroup",
    "FeatureSpec",
    "LossPlan",
    "MaskedCondensateMLP",
    "StoreMetadata",
    "TargetGroup",
    "TargetSpec",
    "Thermodynamics",
    "admissible_column",
    "admissible_target",
    "batch_loss",
    "binomial_nll",
    "breakdown",
    "build_features",
    "build_targets",
    "case_keys",
    "evaluate",
    "fit",
    "gaussian_chisq",
    "gaussian_cloud",
    "group_reads",
    "list_partitions",
    "parse_column",
    "prob_floor",
    "read_partition",
    "read_stamp",
    "refusal_reason",
    "registered_groups",
    "registered_targets",
    "sampling_variance",
    "saturation_coordinate",
    "saturation_deficit",
    "sigma_saturation_deficit",
    "split_by_case",
    "target_predicts",
    "target_reads",
    "target_refusal_reason",
]
