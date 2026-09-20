"""The subgrid condensate relations a learned closure predicts, as dimensionless quantities of a
stored row.

The mirror of :mod:`MLCondensateDistributions.features`. A host carries the grid mean of everything it
prognoses and carries no subgrid relation, so a grid mean is a feature and a subgrid relation is a
target: a conditional sample count, or a central moment involving condensate.
:func:`admissible_target` is that rule, and a group whose ``predicts`` list names anything else cannot
be registered.

Only ``predicts`` is checked. A group's ``reads`` may also name columns used purely to make the target
dimensionless, and those may be features or other targets -- a correlation coefficient is one truth
divided by two others, which is legitimate and carries no information about the answer.

Every target is dimensionless: a fraction, a spread in units of the saturation-deficit spread, or a
correlation in ``[-1, 1]``. That is what lets the model's heads express their bounds as exact
parameterisations instead of loss penalties.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .closures import SATURATION_COLUMNS, saturation_coordinate
from .objective import KINDS as TARGET_KINDS
from .schema import Moment, SampleCount, fields_of, is_condensate, parse_column


def target_refusal_reason(col: str) -> str | None:
    """Why ``col`` may not be predicted, or ``None`` when it may."""
    try:
        quantity, sample_set = parse_column(col)
    except ValueError:
        return "not a quantity column, so it is not a subgrid relation"
    if isinstance(quantity, SampleCount):
        if sample_set == "all":
            return (
                "the window's total sample count, which weights the loss rather than being predicted"
            )
        return None
    if not isinstance(quantity, Moment):
        return "a grid mean, which a host model carries and so is read rather than predicted"
    if any(is_condensate(f) for f in fields_of(quantity)):
        return None
    return (
        f"a subgrid moment of {' and '.join(fields_of(quantity))}, which a turbulence scheme "
        "prognoses and so is read rather than predicted"
    )


def admissible_target(col: str) -> bool:
    """Whether ``col`` may be predicted. See :func:`target_refusal_reason` for why not."""
    return target_refusal_reason(col) is None


@dataclass(frozen=True)
class TargetGroup:
    """One dimensionless target.

    ``predicts`` names the columns this target is the truth for, and every one must satisfy
    :func:`admissible_target`. ``reads`` is everything ``fn`` touches, ``predicts`` included; the extra
    entries are normalisers and are deliberately unconstrained.
    """

    name: str
    predicts: tuple[str, ...]
    reads: tuple[str, ...]
    kind: str
    fn: Callable
    needs_coord: bool = False

    def __post_init__(self):
        if self.kind not in TARGET_KINDS:
            raise ValueError(f"target kind {self.kind} is not one of {TARGET_KINDS}")
        if not self.predicts:
            raise ValueError(f"target group {self.name} predicts nothing")
        missing = [c for c in self.predicts if c not in self.reads]
        if missing:
            raise ValueError(
                f"target group {self.name} predicts {', '.join(missing)} without reading them"
            )


REGISTRY: dict[str, TargetGroup] = {}


def register_target(g: TargetGroup) -> TargetGroup:
    """Add ``g``, refusing one that predicts something a host model already carries."""
    for col in g.predicts:
        why = target_refusal_reason(col)
        if why is not None:
            raise ValueError(
                f"target group {g.name} predicts {col}, which is {why}. A target is a subgrid "
                "relation; what a host model carries is an input."
            )
    if g.name in REGISTRY:
        raise ValueError(f"target group {g.name} is already registered")
    REGISTRY[g.name] = g
    return g


def target(name: str) -> TargetGroup:
    """The registered target ``name``, or an error naming the registered alternatives."""
    if name in REGISTRY:
        return REGISTRY[name]
    raise ValueError(
        f"target group {name} is not registered; registered targets are "
        f"{', '.join(registered_targets())}"
    )


def registered_targets() -> list[str]:
    return sorted(REGISTRY)


def target_reads(names: Sequence[str]) -> list[str]:
    """Every column the targets of ``names`` read, deduplicated."""
    cols: list[str] = []
    for n in names:
        for c in target(n).reads:
            if c not in cols:
                cols.append(c)
    return cols


def target_predicts(names: Sequence[str]) -> list[str]:
    """Every column the targets of ``names`` are the truth for, deduplicated."""
    cols: list[str] = []
    for n in names:
        for c in target(n).predicts:
            if c not in cols:
                cols.append(c)
    return cols


# -- The targets -----------------------------------------------------------------------------------


def _col(table, name):
    return np.asarray(table[name], dtype=float)


def _spread(table, col):
    return np.sqrt(np.maximum(_col(table, col), 0.0))


def _corr(table, cov, aa, bb):
    """A correlation from a covariance and the two spreads it is bounded by."""
    d = _spread(table, aa) * _spread(table, bb)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0, _col(table, cov) / d, np.nan)


_TARGETS = (
    # The cloud set is part of a target's identity, not a knob: the source's own threshold and one
    # threshold common to every source are two different truths.
    (
        "cloud_fraction",
        ("n__cloud",),
        ("n", "n__cloud"),
        "fraction",
        False,
        lambda t, tp, c: _col(t, "n__cloud") / _col(t, "n"),
    ),
    (
        "cloud_fraction_fixed",
        ("n__cloudfixed",),
        ("n", "n__cloudfixed"),
        "fraction",
        False,
        lambda t, tp, c: _col(t, "n__cloudfixed") / _col(t, "n"),
    ),
    (
        "a_liq",
        ("n__liquid",),
        ("n", "n__liquid"),
        "fraction",
        False,
        lambda t, tp, c: _col(t, "n__liquid") / _col(t, "n"),
    ),
    (
        "a_ice",
        ("n__ice",),
        ("n", "n__ice"),
        "fraction",
        False,
        lambda t, tp, c: _col(t, "n__ice") / _col(t, "n"),
    ),
    (
        "sigma_qc",
        ("m2_qc_qc",),
        (*SATURATION_COLUMNS, "m2_qc_qc"),
        "spread",
        True,
        lambda t, tp, c: _spread(t, "m2_qc_qc") / c.sigma_s,
    ),
    (
        "sigma_ql",
        ("m2_ql_ql",),
        (*SATURATION_COLUMNS, "m2_ql_ql"),
        "spread",
        True,
        lambda t, tp, c: _spread(t, "m2_ql_ql") / c.sigma_s,
    ),
    (
        "sigma_qi",
        ("m2_qi_qi",),
        (*SATURATION_COLUMNS, "m2_qi_qi"),
        "spread",
        True,
        lambda t, tp, c: _spread(t, "m2_qi_qi") / c.sigma_s,
    ),
    (
        "r_w_qc",
        ("m2_qc_w",),
        ("m2_qc_w", "m2_w_w", "m2_qc_qc"),
        "correlation",
        False,
        lambda t, tp, c: _corr(t, "m2_qc_w", "m2_w_w", "m2_qc_qc"),
    ),
    (
        "r_w_ql",
        ("m2_ql_w",),
        ("m2_ql_w", "m2_w_w", "m2_ql_ql"),
        "correlation",
        False,
        lambda t, tp, c: _corr(t, "m2_ql_w", "m2_w_w", "m2_ql_ql"),
    ),
    (
        "r_w_qi",
        ("m2_qi_w",),
        ("m2_qi_w", "m2_w_w", "m2_qi_qi"),
        "correlation",
        False,
        lambda t, tp, c: _corr(t, "m2_qi_w", "m2_w_w", "m2_qi_qi"),
    ),
    (
        "r_ql_qi",
        ("m2_ql_qi",),
        ("m2_ql_qi", "m2_ql_ql", "m2_qi_qi"),
        "correlation",
        False,
        lambda t, tp, c: _corr(t, "m2_ql_qi", "m2_ql_ql", "m2_qi_qi"),
    ),
    (
        "r_qc_qt",
        ("m2_qc_qt",),
        ("m2_qc_qt", "m2_qc_qc", "m2_qt_qt"),
        "correlation",
        False,
        lambda t, tp, c: _corr(t, "m2_qc_qt", "m2_qc_qc", "m2_qt_qt"),
    ),
)

for _name, _predicts, _reads, _kind, _coord, _fn in _TARGETS:
    register_target(
        TargetGroup(
            name=_name,
            predicts=tuple(_predicts),
            reads=tuple(_reads),
            kind=_kind,
            fn=_fn,
            needs_coord=_coord,
        )
    )

#: Targets every source with real condensate physics can supply, phase-resolved ones excluded. A
#: source that apportions total condensate by a temperature ramp rather than prognosing the phases
#: supplies no truth for the phase targets, so those are listed separately and masked by configuration.
CONDENSATE_TARGETS = ("cloud_fraction_fixed", "sigma_qc", "r_w_qc", "r_qc_qt")


@dataclass(frozen=True)
class TargetSpec:
    """An ordered, duplicate-free list of registered target names.

    A model's output width is ``len(spec.targets)``.
    """

    targets: tuple[str, ...]

    def __init__(self, targets: Sequence[str]):
        ts = tuple(targets)
        if not ts:
            raise ValueError("a target spec needs at least one target")
        if len(set(ts)) != len(ts):
            raise ValueError(f"target spec repeats a target: {ts}")
        for t in ts:
            target(t)
        object.__setattr__(self, "targets", ts)

    @property
    def kinds(self) -> tuple[str, ...]:
        """Likelihood family of each target, in order."""
        return tuple(target(t).kind for t in self.targets)


def build_targets(table, spec: TargetSpec, tp, dtype=np.float32):
    """``(Y, valid, counts)`` with ``Y`` of shape ``len(spec.targets) x rows``.

    ``valid[i, j]`` is false where row ``j`` lacks a column target ``i`` reads, or where the target
    evaluated to something non-finite; ``Y`` is zero there and contributes nothing to a loss.

    ``counts[j]`` is row ``j``'s total sample count, which fixes the sampling error of every target in
    that row. A fraction's binomial numerator is ``Y[i, j] * counts[j]`` exactly.

    A row missing a target is not an error. It is the partial-target case: a source that cannot observe
    a relation constrains the others and nothing more.
    """
    n = len(next(iter(table.values()))) if isinstance(table, dict) else len(table)
    m = len(spec.targets)
    Y = np.zeros((m, n), dtype=dtype)
    valid = np.zeros((m, n), dtype=bool)
    counts = np.asarray(table["n"], dtype=float) if "n" in table else np.zeros(n, dtype=float)
    groups = [target(t) for t in spec.targets]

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
        Y[i, good] = values[good].astype(dtype)
        valid[i] = good

    return Y, valid, counts
