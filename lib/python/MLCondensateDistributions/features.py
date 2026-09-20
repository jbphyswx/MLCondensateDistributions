"""The features a learned closure reads, as dimensionless groups of a stored row.

A host model carries the grid mean of everything it prognoses -- including condensate, which is
advected, sedimented and acted on by microphysics -- and carries no subgrid relation at all. So a grid
mean is admissible as a feature and a subgrid condensate statistic is not: the latter is what a closure
predicts. :func:`admissible_column` is that rule, and a group reading a refused column cannot be
registered.

Groups are dimensionless by construction, so a group is comparable across sources, resolutions and
climates without being rescaled by statistics of whatever happened to be in the training set.

Every group is evaluated over all rows at once, so ``fn`` receives columns and returns a column.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .closures import SATURATION_COLUMNS, gaussian_cloud, saturation_coordinate
from .schema import Moment, SampleCount, fields_of, is_condensate, parse_column

#: Geometry a feature may read: the window's own size, and its position in height. ``z`` and ``dz`` are
#: physical coordinates a closure depends on through pressure and stratification; the horizontal ones
#: are extents, not positions.
ADMISSIBLE_GEOMETRY = (
    "z",
    "dz",
    "extent_x",
    "extent_y",
    "extent_track",
    "native_dx",
    "native_dy",
    "native_dz",
    "native_dtrack",
)

#: Geometry a feature may not read, and why. A closure that reads any of these has memorised a
#: location or a case rather than learned a relation.
REFUSED_GEOMETRY = {
    "source": "provenance, not physics",
    "case": "provenance, not physics",
    "time_start": "provenance, not physics",
    "time_end": "provenance, not physics",
    "lat": "a location, and a closure is not a function of where it is applied",
    "lon": "a location, and a closure is not a function of where it is applied",
    "column_x": "a grouping label for reassembling a column, carrying no physical meaning",
    "column_y": "a grouping label for reassembling a column, carrying no physical meaning",
    "column_track": "a grouping label for reassembling a column, carrying no physical meaning",
    "window_index": "a grouping label for reassembling a column, carrying no physical meaning",
    "n": "the window's sample size, which weights the loss rather than describing the air",
}


def refusal_reason(col: str) -> str | None:
    """Why ``col`` may not be a feature, or ``None`` when it may."""
    if col in ADMISSIBLE_GEOMETRY:
        return None
    if col in REFUSED_GEOMETRY:
        return REFUSED_GEOMETRY[col]
    try:
        quantity, sample_set = parse_column(col)
    except ValueError:
        return "not a quantity column and not an admissible geometry column"
    if isinstance(quantity, SampleCount):
        return "a conditional sample count, and n__set / n is the cloud fraction this predicts"
    if sample_set != "all":
        return "a conditional column, which states how the subgrid distribution is shaped"
    if not isinstance(quantity, Moment):
        return None
    bad = [f for f in fields_of(quantity) if is_condensate(f)]
    if not bad:
        return None
    return (
        f"a subgrid moment of {' and '.join(bad)}, which is a subgrid condensate relation and so is "
        "predicted rather than read"
    )


def admissible_column(col: str) -> bool:
    """Whether ``col`` may be read by a feature. See :func:`refusal_reason` for why not."""
    return refusal_reason(col) is None


@dataclass(frozen=True)
class FeatureGroup:
    """One dimensionless group.

    ``fn(table, tp, coord)`` is called only when every column in ``reads`` is present, so it may index
    the table directly. ``needs_coord`` declares whether it reads the saturation coordinate, and is
    declared rather than inferred: ``rh`` and ``log_p`` both read ``mean_p`` without needing it.
    """

    name: str
    reads: tuple[str, ...]
    fn: Callable
    needs_coord: bool = False


REGISTRY: dict[str, FeatureGroup] = {}


def register_group(g: FeatureGroup) -> FeatureGroup:
    """Add ``g``, refusing one that reads a column a feature may not read and naming both."""
    for col in g.reads:
        why = refusal_reason(col)
        if why is not None:
            raise ValueError(
                f"feature group {g.name} reads {col}, which is {why}. A feature reads what a host "
                "model carries; a subgrid condensate relation is the prediction."
            )
    if g.name in REGISTRY:
        raise ValueError(f"feature group {g.name} is already registered")
    REGISTRY[g.name] = g
    return g


def group(name: str) -> FeatureGroup:
    """The registered group ``name``, or an error naming the registered alternatives."""
    if name in REGISTRY:
        return REGISTRY[name]
    raise ValueError(
        f"feature group {name} is not registered; registered groups are "
        f"{', '.join(registered_groups())}"
    )


def registered_groups() -> list[str]:
    return sorted(REGISTRY)


def group_reads(names: Sequence[str]) -> list[str]:
    """Every column the groups of ``names`` read, deduplicated."""
    cols: list[str] = []
    for n in names:
        for c in group(n).reads:
            if c not in cols:
                cols.append(c)
    return cols


# -- The groups ------------------------------------------------------------------------------------


def _col(table, name):
    return np.asarray(table[name], dtype=float)


def _sigma_w(table):
    return np.sqrt(np.maximum(_col(table, "m2_w_w"), 0.0))


def _flux_ws(table, coord):
    """The deficit flux linearised in qt and thetali, which is what makes it available from
    prognosed moments alone."""
    return coord.a_L * (_col(table, "m2_qt_w") - coord.beta * coord.exner * _col(table, "m2_thetali_w"))


def _qsl(table, tp):
    p = _col(table, "mean_p")
    return tp.qsat_liquid(tp.liquid_temperature(_col(table, "mean_thetali"), p), p)


#: Groups whose ``fn`` reads the saturation coordinate.
COORDINATE_GROUPS = ("Q1", "r_ws", "log_sigmas_over_qsl", "qc_over_sigmas", "delta_eq")

_GROUPS = (
    ("Q1", SATURATION_COLUMNS, lambda t, tp, c: c.Q1),
    (
        "r_ws",
        (*SATURATION_COLUMNS, "m2_w_w", "m2_qt_w", "m2_thetali_w"),
        lambda t, tp, c: _flux_ws(t, c) / (_sigma_w(t) * c.sigma_s),
    ),
    ("w_over_sigmaw", ("mean_w", "m2_w_w"), lambda t, tp, c: _col(t, "mean_w") / _sigma_w(t)),
    # e/sigma_w^2 is exactly 3/2 under isotropy, so a departure from it measures anisotropy. A source
    # carrying no horizontal velocity cannot supply this group, which is a missing feature rather than
    # a reason to substitute the isotropic value.
    (
        "e_over_sigmaw2",
        ("m2_u_u", "m2_v_v", "m2_w_w"),
        lambda t, tp, c: (_col(t, "m2_u_u") + _col(t, "m2_v_v") + _col(t, "m2_w_w"))
        / 2
        / _col(t, "m2_w_w"),
    ),
    ("log_aspect", ("dz", "extent_x"), lambda t, tp, c: np.log(_col(t, "dz") / _col(t, "extent_x"))),
    ("log_z_over_dx", ("z", "extent_x"), lambda t, tp, c: np.log(_col(t, "z") / _col(t, "extent_x"))),
    # sigma_s is already dimensionless, so Buckingham Pi does not remove it; dividing by the saturation
    # humidity makes it a relative spread and holds its distribution across climates.
    (
        "log_sigmas_over_qsl",
        SATURATION_COLUMNS,
        lambda t, tp, c: np.log(c.sigma_s / _qsl(t, tp)),
    ),
    (
        "rh",
        ("mean_qt", "mean_thetali", "mean_p"),
        lambda t, tp, c: _col(t, "mean_qt") / _qsl(t, tp),
    ),
    # the water-over-ice supersaturation at ice saturation: the mixed-phase temperature coordinate
    ("s_iw", ("mean_ta",), lambda t, tp, c: tp.eta_liquid_ice(_col(t, "mean_ta")) - 1),
    ("log_p", ("mean_p",), lambda t, tp, c: np.log(_col(t, "mean_p") / 1.0e5)),
    ("log_dx", ("extent_x",), lambda t, tp, c: np.log(_col(t, "extent_x") / 1.0e3)),
    (
        "qc_over_sigmas",
        (*SATURATION_COLUMNS, "mean_qc"),
        lambda t, tp, c: _col(t, "mean_qc") / c.sigma_s,
    ),
    # how far the cell is from the saturation equilibrium the warm closures assume: the observed
    # condensate less what a Gaussian deficit of this Q1 would hold. Zero when they agree.
    (
        "delta_eq",
        (*SATURATION_COLUMNS, "mean_qc"),
        lambda t, tp, c: _col(t, "mean_qc") / c.sigma_s - gaussian_cloud(c.Q1)[1],
    ),
    ("x_liq", ("mean_qc", "mean_ql"), lambda t, tp, c: _col(t, "mean_ql") / _col(t, "mean_qc")),
    (
        "sk_s",
        ("m2_s_s", "m3_s_s_s"),
        lambda t, tp, c: _col(t, "m3_s_s_s") / _col(t, "m2_s_s") ** 1.5,
    ),
    (
        "sk_w",
        ("m2_w_w", "m3_w_w_w"),
        lambda t, tp, c: _col(t, "m3_w_w_w") / _col(t, "m2_w_w") ** 1.5,
    ),
)

for _name, _reads, _fn in _GROUPS:
    register_group(
        FeatureGroup(name=_name, reads=tuple(_reads), fn=_fn, needs_coord=_name in COORDINATE_GROUPS)
    )

#: Groups a host prognosing only first and second moments can supply. ``e_over_sigmaw2`` is absent
#: because it needs horizontal velocity variances that most sources do not carry.
PROGNOSTIC_GROUPS = (
    "Q1",
    "r_ws",
    "w_over_sigmaw",
    "log_aspect",
    "log_z_over_dx",
    "log_sigmas_over_qsl",
    "rh",
    "s_iw",
    "log_p",
    "log_dx",
    "qc_over_sigmas",
    "delta_eq",
    "x_liq",
)

#: Groups needing a third moment, which CLUBB prognoses, SHOC diagnoses, and many hosts carry neither.
THIRD_MOMENT_GROUPS = ("sk_s", "sk_w")


@dataclass(frozen=True)
class FeatureSpec:
    """An ordered, duplicate-free list of registered group names.

    A model's input width is ``len(spec.groups)``, so a spec is what sizes the first layer rather than
    a hardcoded number. There is no tier field: a tier is which groups are listed.
    """

    groups: tuple[str, ...]

    def __init__(self, groups: Sequence[str]):
        gs = tuple(groups)
        if not gs:
            raise ValueError("a feature spec needs at least one group")
        if len(set(gs)) != len(gs):
            raise ValueError(f"feature spec repeats a group: {gs}")
        for g in gs:
            group(g)
        object.__setattr__(self, "groups", gs)


def build_features(table, spec: FeatureSpec, tp, dtype=np.float32):
    """``(X, observed, names)`` with ``X`` of shape ``len(spec.groups) x rows``.

    Features down the columns is the orientation the model layers take. ``observed[i, j]`` is false
    where row ``j`` lacks a column group ``i`` reads, or where the group evaluated to something
    non-finite; ``X`` is zero there and carries no information.

    A row missing a column is not an error and is not imputed. The mask is what a source unable to
    supply a group constrains nothing through.

    Each group is evaluated in double precision and narrowed once, so a float32 training matrix does
    not make the thermodynamics run in float32 too.
    """
    n = len(next(iter(table.values()))) if isinstance(table, dict) else len(table)
    m = len(spec.groups)
    X = np.zeros((m, n), dtype=dtype)
    observed = np.zeros((m, n), dtype=bool)
    groups = [group(g) for g in spec.groups]

    coord = None
    if any(g.needs_coord for g in groups) and all(c in table for c in SATURATION_COLUMNS):
        coord = saturation_coordinate(table, tp)

    for i, g in enumerate(groups):
        if not all(c in table for c in g.reads):
            continue
        if g.needs_coord and coord is None:
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            values = np.asarray(g.fn(table, tp, coord), dtype=float)
        good = np.isfinite(values)
        X[i, good] = values[good].astype(dtype)
        observed[i] = good

    return X, observed, list(spec.groups)
