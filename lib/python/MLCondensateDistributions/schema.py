"""The column grammar of a stored row.

A column name states which quantity it holds and over which sample set, so a reader can tell a grid
mean from a subgrid moment from a conditional count without being told separately. ``parse_column`` is
that grammar, and it is what the feature and target admissibility rules are written against.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

SCHEMA_VERSION = "mlcd-tabular-1"

#: Central moments are population moments: divided by the sample count, not by count minus one.
MOMENT_CONVENTION = "population"

#: Fields whose value is a condensate amount. A subgrid moment of one of these is a subgrid
#: condensate relation, which is what a closure predicts rather than reads.
CONDENSATE_FIELDS = frozenset({"ql", "qi", "qc", "qr", "qs", "qg"})

#: Fields that are a function of the condensate field without being registered as one -- a vertical
#: gradient of condensate is still a condensate observation.
CONDENSATE_DERIVED = frozenset({"dqldz", "dqidz"})


def is_condensate(field: str) -> bool:
    """Whether a moment of ``field`` is an observation of the condensate."""
    return field in CONDENSATE_FIELDS or field in CONDENSATE_DERIVED


@dataclass(frozen=True)
class SampleCount:
    """``n``, or ``n__<set>``: how many samples the window held."""


@dataclass(frozen=True)
class Mean:
    field: str


@dataclass(frozen=True)
class Extremum:
    field: str
    which: str


@dataclass(frozen=True)
class Moment:
    """A central moment. ``fields`` has one entry per factor, so its length is the order."""

    fields: tuple[str, ...]

    @property
    def order(self) -> int:
        return len(self.fields)


def fields_of(quantity) -> tuple[str, ...]:
    """Every field a quantity is built from."""
    if isinstance(quantity, Moment):
        return quantity.fields
    if isinstance(quantity, (Mean, Extremum)):
        return (quantity.field,)
    return ()


_ORDER = re.compile(r"^m(\d+)$")


def _parse_stem(stem: str, whole: str):
    tokens = stem.split("_")
    head, rest = tokens[0], tokens[1:]
    if head == "n" and not rest:
        return SampleCount()
    if head == "mean":
        if len(rest) != 1:
            raise ValueError(f'column "{whole}" names a mean of {len(rest)} fields')
        return Mean(rest[0])
    if head in ("min", "max"):
        if len(rest) != 1:
            raise ValueError(f'column "{whole}" names an extremum of {len(rest)} fields')
        return Extremum(rest[0], head)
    m = _ORDER.match(head)
    if m is not None:
        n = int(m.group(1))
        if len(rest) != n:
            raise ValueError(f'column "{whole}" declares order {n} but names {len(rest)} factors')
        return Moment(tuple(rest))
    raise ValueError(f'column "{whole}" does not name a quantity')


def parse_column(name: str):
    """``name`` as ``(quantity, sample_set)``; the set is ``"all"`` where the name carries none."""
    parts = name.split("__")
    if len(parts) > 2:
        raise ValueError(f'column "{name}" has more than one sample-set separator')
    if not parts[0]:
        raise ValueError(f'column "{name}" has an empty quantity part')
    if len(parts) == 2 and not parts[1]:
        raise ValueError(f'column "{name}" has an empty sample-set name')
    return _parse_stem(parts[0], name), (parts[1] if len(parts) == 2 else "all")
