"""The saturation-deficit coordinate, and the single Gaussian written in it.

Temperature leaves the problem here. The linearisation converts every ``K``-carrying moment onto the
``kg kg-1`` scale through two thermodynamic coefficients, which is what makes a group built from it
dimensionless and comparable across sources and climates.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import erf


def _phi(x):
    return np.exp(-(x**2) / 2) / np.sqrt(2 * np.pi)


def _Q(x):
    return (1 + erf(x / np.sqrt(2))) / 2


def gaussian_cloud(Q1):
    """``(cloud_fraction, ql / sigma_s)`` as a function of the normalised deficit alone."""
    C = _Q(Q1)
    return C, Q1 * C + _phi(Q1)


def saturation_deficit(qt, qsat, beta, lv_over_cp):
    """``(s, a_L)`` where ``a_L = 1 / (1 + (Lv/cp) beta)`` and ``s = a_L (qt - qsat)``."""
    a_L = 1.0 / (1.0 + lv_over_cp * beta)
    return a_L * (qt - qsat), a_L


def sigma_saturation_deficit(a_L, beta, exner, m2_qt_qt, m2_qt_thetali, m2_thetali_thetali):
    """``sigma_s^2 = a_L^2 [<qt'qt'> - 2 beta P <qt'thl'> + beta^2 P^2 <thl'thl'>]``.

    A negative linearised variance is clamped to zero, which inconsistent moments can produce.
    """
    bP = beta * exner
    var_s = a_L**2 * (m2_qt_qt - 2 * bP * m2_qt_thetali + bP**2 * m2_thetali_thetali)
    return np.sqrt(np.maximum(var_s, 0.0))


@dataclass(frozen=True)
class SaturationCoordinate:
    """The coordinate the warm closures are written in, one entry per row."""

    sbar: np.ndarray
    sigma_s: np.ndarray
    a_L: np.ndarray
    beta: np.ndarray
    exner: np.ndarray
    Q1: np.ndarray


#: Columns the coordinate is built from. A group using any of them reads all of them.
SATURATION_COLUMNS = (
    "mean_qt",
    "mean_thetali",
    "mean_p",
    "m2_qt_qt",
    "m2_qt_thetali",
    "m2_thetali_thetali",
)


def saturation_coordinate(table, tp) -> SaturationCoordinate:
    """Build the coordinate from a mapping of column name to array.

    ``sigma_s`` comes from the same rows' own second moments as ``sbar`` does, so the deficit and its
    spread cannot drift apart. ``Q1`` is ``nan`` where the spread is zero, which is a row that says
    nothing about the shape rather than an error.
    """
    missing = [c for c in SATURATION_COLUMNS if c not in table]
    if missing:
        raise ValueError(f"the saturation coordinate needs {', '.join(missing)}")

    p = np.asarray(table["mean_p"], dtype=float)
    ex = tp.exner(p)
    Tl = tp.liquid_temperature(np.asarray(table["mean_thetali"], dtype=float), p)
    beta = tp.beta_liquid(Tl, p)
    sbar, a_L = saturation_deficit(
        np.asarray(table["mean_qt"], dtype=float), tp.qsat_liquid(Tl, p), beta, tp.lv_over_cp
    )
    sigma_s = sigma_saturation_deficit(
        a_L,
        beta,
        ex,
        np.asarray(table["m2_qt_qt"], dtype=float),
        np.asarray(table["m2_qt_thetali"], dtype=float),
        np.asarray(table["m2_thetali_thetali"], dtype=float),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        Q1 = np.where(sigma_s > 0, sbar / sigma_s, np.nan)
    return SaturationCoordinate(sbar=sbar, sigma_s=sigma_s, a_L=a_L, beta=beta, exner=ex, Q1=Q1)
