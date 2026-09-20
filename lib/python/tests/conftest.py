"""Fixtures shared by the feature and target tests."""

import numpy as np
import pytest

from MLCondensateDistributions import Thermodynamics


@pytest.fixture
def tp():
    """Standard reference constants. A caller supplies these; the package holds none."""
    return Thermodynamics(
        Rd=287.06, Rv=461.52, cp=1004.0, Lv=2.501e6, Ls=2.834e6, T0=273.16, e0=611.657, p0=1.0e5
    )


@pytest.fixture
def saturated_row(tp):
    """One row at exactly liquid saturation, with the cross-moments set to zero.

    With ``m2_qt_thetali`` and ``m2_thetali_thetali`` zero, ``sigma_s`` reduces to
    ``a_L * sqrt(m2_qt_qt)``, so ``Q1`` has a closed form the test can check against independently of
    how the coordinate is assembled.
    """
    p = 9.0e4
    thetali = 290.0
    Tl = tp.liquid_temperature(thetali, p)
    qsat = tp.qsat_liquid(Tl, p)
    return {
        "mean_p": np.array([p]),
        "mean_thetali": np.array([thetali]),
        "mean_qt": np.array([qsat]),
        "mean_ta": np.array([Tl]),
        "m2_qt_qt": np.array([1.0e-8]),
        "m2_qt_thetali": np.array([0.0]),
        "m2_thetali_thetali": np.array([0.0]),
    }
