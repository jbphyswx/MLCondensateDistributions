"""
Moist thermodynamics for the saturation-deficit coordinate the warm closures share.

Constants are data, not defaults. A source's fields were produced by some model with some particular
values, and a closure evaluated with different ones is not the closure the paper describes, so
[`ThermoParams`](@ref) has no default and every call names the set it uses.

Saturation vapour pressure is integrated Clausius-Clapeyron at constant latent heat, which is the
approximation the closure linearisation assumes.

Two derivatives of `qsat` appear, and they differ by about a percent near the surface. `dqsat_dT_*` is
the exact derivative of the `qsat` here. The coefficient inside [`saturation_deficit`](@ref) is instead
the mixing-ratio form `L qsat / (Rv T^2)`, which is what the closure paper prints; it omits the factor
`p / (p - (1 - Rd/Rv) e)`. The closure uses the paper's form, so the closure is the one described.
"""
module Thermo

export ThermoParams, esat_liquid, esat_ice, qsat_from_esat, qsat_liquid, qsat_ice,
    dqsat_dT_liquid, dqsat_dT_ice, beta_mixing_ratio_liquid,
    exner, eta_liquid_ice, temperature_from_thetal,
    saturation_deficit, sigma_saturation_deficit

"""
    ThermoParams(; Rd, Rv, cp, Lv, Ls, T0, e0, p0)

The constants the saturation coordinate needs, in SI units.

  * `Rd`, `Rv` — gas constants for dry air and water vapour, J kg⁻¹ K⁻¹
  * `cp` — specific heat at constant pressure, J kg⁻¹ K⁻¹
  * `Lv`, `Ls` — latent heat of vaporisation and of sublimation, J kg⁻¹
  * `T0`, `e0` — reference temperature (K) and the saturation vapour pressure there (Pa)
  * `p0` — reference pressure for the Exner function, Pa

Every field is required. A source package exports the set matching the model that wrote its fields.
"""
struct ThermoParams{FT<:AbstractFloat}
    Rd::FT
    Rv::FT
    cp::FT
    Lv::FT
    Ls::FT
    T0::FT
    e0::FT
    p0::FT
end

function ThermoParams(; Rd, Rv, cp, Lv, Ls, T0, e0, p0)
    vals = promote(float(Rd), float(Rv), float(cp), float(Lv), float(Ls), float(T0), float(e0), float(p0))
    all(>(0), vals) || throw(ArgumentError("every thermodynamic constant must be positive"))
    return ThermoParams(vals...)
end

"Ratio of the dry-air to water-vapour gas constants."
epsilon(p::ThermoParams) = p.Rd / p.Rv

"Saturation vapour pressure over liquid, Pa."
esat_liquid(p::ThermoParams, T) = p.e0 * exp(-p.Lv / p.Rv * (1 / T - 1 / p.T0))

"Saturation vapour pressure over ice, Pa."
esat_ice(p::ThermoParams, T) = p.e0 * exp(-p.Ls / p.Rv * (1 / T - 1 / p.T0))

"Saturation specific humidity from a saturation vapour pressure and the total pressure."
qsat_from_esat(p::ThermoParams, e, pressure) = (ε = epsilon(p); ε * e / (pressure - (1 - ε) * e))

qsat_liquid(p::ThermoParams, T, pressure) = qsat_from_esat(p, esat_liquid(p, T), pressure)
qsat_ice(p::ThermoParams, T, pressure) = qsat_from_esat(p, esat_ice(p, T), pressure)

"Exact `dqsat/dT` over liquid: `(eps p / D^2) e Lv / (Rv T^2)` with `D = p - (1 - eps) e`."
function dqsat_dT_liquid(p::ThermoParams, T, pressure)
    e = esat_liquid(p, T)
    D = pressure - (1 - epsilon(p)) * e
    return epsilon(p) * pressure / D^2 * e * p.Lv / (p.Rv * T^2)
end

"Exact `dqsat/dT` over ice."
function dqsat_dT_ice(p::ThermoParams, T, pressure)
    e = esat_ice(p, T)
    D = pressure - (1 - epsilon(p)) * e
    return epsilon(p) * pressure / D^2 * e * p.Ls / (p.Rv * T^2)
end

"""
    beta_mixing_ratio_liquid(p, T, pressure)

`Lv qsat / (Rv T^2)`, the coefficient the closure linearisation uses. Smaller than
[`dqsat_dT_liquid`](@ref) by the factor `p / (p - (1 - Rd/Rv) e)`.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1.
"""
beta_mixing_ratio_liquid(p::ThermoParams, T, pressure) =
    p.Lv * qsat_liquid(p, T, pressure) / (p.Rv * T^2)

"Exner function."
exner(p::ThermoParams, pressure) = (pressure / p.p0)^(p.Rd / p.cp)

"""
    eta_liquid_ice(p, T)

`e_sw(T) / e_si(T)`. Ice supersaturation at water saturation is `eta_liquid_ice(p, T) - 1`, which is
the threshold the mixed-phase closures integrate above.
"""
eta_liquid_ice(p::ThermoParams, T) = exp((p.Ls - p.Lv) / p.Rv * (1 / T - 1 / p.T0))

"Liquid water temperature from the liquid water potential temperature."
temperature_from_thetal(p::ThermoParams, thetal, pressure) = thetal * exner(p, pressure)

"""
    saturation_deficit(p, qt, Tl, pressure) -> (s, a_L, beta)

The saturation deficit `s = a_L (qt - qsat(Tl))`, with `a_L = [1 + (Lv/cp) beta]^-1` and `beta` the
mixing-ratio coefficient of [`beta_mixing_ratio_liquid`](@ref) rather than the exact `dqsat/dT`, so that
`s` is the quantity the closure paper defines.

`a_L` and `beta` come back because [`sigma_saturation_deficit`](@ref) needs the same two numbers;
recomputing them elsewhere would let `s` and its variance drift apart.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1.
"""
function saturation_deficit(p::ThermoParams, qt, Tl, pressure)
    qs = qsat_liquid(p, Tl, pressure)
    beta = beta_mixing_ratio_liquid(p, Tl, pressure)
    a_L = 1 / (1 + p.Lv / p.cp * beta)
    return (a_L * (qt - qs), a_L, beta)
end

"""
    sigma_saturation_deficit(a_L, beta, exner_value, m2_qt_qt, m2_qt_thetali, m2_thetali_thetali)

Standard deviation of the saturation deficit, linearised in `qt` and `thetal`:

    sigma_s^2 = a_L^2 [ <qt'qt'> - 2 beta P <qt'thl'> + beta^2 P^2 <thl'thl'> ]

with `P` the Exner function. The three second moments are the stored `m2_qt_qt`, `m2_qt_thetali` and
`m2_thetali_thetali`, which one reduction pass produces together.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1.
"""
function sigma_saturation_deficit(a_L, beta, exner_value, m2_qt_qt, m2_qt_thetali, m2_thetali_thetali)
    bP = beta * exner_value
    var_s = a_L^2 * (m2_qt_qt - 2 * bP * m2_qt_thetali + bP^2 * m2_thetali_thetali)
    return sqrt(max(var_s, zero(var_s)))
end

end # module
