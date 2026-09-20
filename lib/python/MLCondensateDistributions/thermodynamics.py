"""Saturation thermodynamics, as the feature groups read it.

The constants belong to whichever model produced the fields, so they are supplied rather than held
here: a saturation curve evaluated with one model's latent heat against another's temperature is a
quantity nobody simulated. ``Thermodynamics`` therefore has no default for any of them.

Saturation is integrated Clausius-Clapeyron at constant latent heat, which is the approximation the
closure linearisation itself assumes.

Every function is elementwise, so it takes a column of rows as readily as one value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Thermodynamics:
    """Constants in SI units.

    ``Rd``, ``Rv`` and ``cp`` are the dry-air and vapour gas constants and the isobaric heat capacity.
    ``Lv`` and ``Ls`` are the latent heats of vaporisation and sublimation, ``T0`` and ``e0`` the
    triple-point temperature and the saturation vapour pressure there, and ``p0`` the Exner reference
    pressure.
    """

    Rd: float
    Rv: float
    cp: float
    Lv: float
    Ls: float
    T0: float
    e0: float
    p0: float

    @property
    def lv_over_cp(self) -> float:
        return self.Lv / self.cp

    def exner(self, p):
        return (p / self.p0) ** (self.Rd / self.cp)

    def liquid_temperature(self, thetali, p):
        return thetali * self.exner(p)

    def _esat(self, latent_heat, T):
        return self.e0 * np.exp(-latent_heat / self.Rv * (1.0 / T - 1.0 / self.T0))

    def _qsat(self, latent_heat, T, p):
        eps = self.Rd / self.Rv
        e = self._esat(latent_heat, T)
        return eps * e / (p - (1.0 - eps) * e)

    def qsat_liquid(self, T, p):
        return self._qsat(self.Lv, T, p)

    def qsat_ice(self, T, p):
        return self._qsat(self.Ls, T, p)

    def beta_liquid(self, T, p):
        """``d qsat / dT`` at the liquid water temperature."""
        return self.Lv * self.qsat_liquid(T, p) / (self.Rv * T**2)

    def eta_liquid_ice(self, T):
        """``e_sw(T) / e_si(T)``: one plus the water supersaturation at ice saturation."""
        return np.exp((self.Ls - self.Lv) / self.Rv * (1.0 / T - 1.0 / self.T0))
