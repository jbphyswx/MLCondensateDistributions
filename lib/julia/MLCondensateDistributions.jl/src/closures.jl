"""
Reference parameterisations for subgrid condensate, evaluated from stored moments.

Each closure declares the inputs it needs and refuses to run without them. None substitutes a default
for a missing input: a closure evaluated with invented parameters is not the closure its paper
describes, and a plausible number is worse than an error.

These are ensemble reference curves. They are known to behave poorly on any single cloud and to
interact badly with sedimentation, so compare distributions rather than individual windows.
"""
module Closures

using ChainRulesCore: ChainRulesCore
using SpecialFunctions: SpecialFunctions as SF

export AbstractClosure, required_inputs, can_evaluate, evaluate, missing_inputs
export SommeriaDeardorff, ADG1
export AbstractDoubleGaussian, Larson2001, Naumann2013, width_ratios
export AbstractLiquidFlux, CuijpersBechtoldFlux, NaumannFlux, flux_factor
export LiquidFractionRamp, lmdz_ramp
export KorolevFieldActivation, FieldFurtado
export squires_coefficient, activation_ascent, lagrangian_decorrelation_time
export normalised_deficit, gaussian_cloud, saturation_deficit, sigma_saturation_deficit
export free_parameters, with_parameters, parameter_bounds, parameter_names, parameter_values,
    parameter_bounds_flat, parameter_vector, bounds_vector, rebuild, is_calibratable

abstract type AbstractClosure end

"""
    required_inputs(c::AbstractClosure) -> Vector{Symbol}

Names `c` reads from its input. `evaluate` throws when one is absent.
"""
required_inputs(c::AbstractClosure) = throw(MethodError(required_inputs, (c,)))

"Inputs of `c` that `input` does not supply."
missing_inputs(c::AbstractClosure, input) =
    [k for k in required_inputs(c) if !haskey(input, k)]

"Whether `input` supplies everything `c` needs."
can_evaluate(c::AbstractClosure, input) = isempty(missing_inputs(c, input))

function _require(c::AbstractClosure, input)
    absent = missing_inputs(c, input)
    isempty(absent) || throw(ArgumentError(
        "$(nameof(typeof(c))) needs $(join(absent, ", ")), which the input does not supply. " *
        "It reads $(join(required_inputs(c), ", ")). No default is substituted."))
    return nothing
end

"Standard normal density."
_phi(x) = exp(-x^2 / 2) / sqrt(2 * pi)
"Standard normal upper tail from `x`."
_Q(x) = (1 + SF.erf(x / sqrt(2))) / 2

# ── Single Gaussian ─────────────────────────────────────────────────────────────

"""
    SommeriaDeardorff()

Cloud fraction and condensate from a Gaussian saturation deficit:

    C = (1/2) [1 + erf(Q1 / sqrt(2))]
    qbar_l / sigma_s = Q1 C + phi(Q1)

with `Q1 = sbar / sigma_s`. No free parameters.

References: Sommeria and Deardorff, J. Atmos. Sci. 34, 344-355 (1977); Mellor, J. Atmos. Sci. 34,
356-358 (1977). Written here in the normalised form of Naumann, Seifert and Mellado, Geosci. Model
Dev. 6, 1641-1657 (2013), as the zero-skewness limit of their Eqs. 8 and 9.
"""
struct SommeriaDeardorff <: AbstractClosure end

required_inputs(::SommeriaDeardorff) = [:sbar, :sigma_s]

"""
    gaussian_cloud(Q1) -> (cloud_fraction, ql_over_sigma)

The single-Gaussian pair as a function of the normalised deficit alone.
"""
function gaussian_cloud(Q1)
    C = _Q(Q1)
    return (C, Q1 * C + _phi(Q1))
end

function evaluate(c::SommeriaDeardorff, input)
    _require(c, input)
    sigma = input[:sigma_s]
    sigma > 0 || throw(ArgumentError("sigma_s must be positive, got $sigma"))
    Q1 = input[:sbar] / sigma
    C, ql_over_sigma = gaussian_cloud(Q1)
    return (cloud_fraction = C, ql = ql_over_sigma * sigma, Q1 = Q1, skewness = zero(Q1))
end

"`Q1 = sbar / sigma_s`, the coordinate every warm closure here is written in."
normalised_deficit(sbar, sigma_s) = sbar / sigma_s

"""
    saturation_deficit(qt, qsat, beta, lv_over_cp) -> (s, a_L)

The saturation deficit and the coefficient its variance is built from:

    a_L = 1 / (1 + (Lv/cp) beta)
    s   = a_L (qt - qsat)

`qsat` and `beta`, the derivative of `qsat` with respect to temperature at the liquid water
temperature, are supplied by the caller: they belong to the thermodynamics of the model that produced
the fields. This module holds no thermodynamic constant and evaluates no saturation curve.

`a_L` comes back because [`sigma_saturation_deficit`](@ref) needs the same number as `s` itself.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1.
"""
function saturation_deficit(qt, qsat, beta, lv_over_cp)
    a_L = 1 / (1 + lv_over_cp * beta)
    return (a_L * (qt - qsat), a_L)
end

"""
    sigma_saturation_deficit(a_L, beta, exner, m2_qt_qt, m2_qt_thetali, m2_thetali_thetali) -> sigma_s

Standard deviation of the saturation deficit, linearised in `qt` and `thetali`:

    sigma_s^2 = a_L^2 [ <qt'qt'> - 2 beta P <qt'thl'> + beta^2 P^2 <thl'thl'> ]

with `P` the Exner function. A negative linearised variance is clamped to zero, which inconsistent
moments can produce.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eq. 1.
"""
function sigma_saturation_deficit(a_L, beta, exner, m2_qt_qt, m2_qt_thetali, m2_thetali_thetali)
    bP = beta * exner
    var_s = a_L^2 * (m2_qt_qt - 2 * bP * m2_qt_thetali + bP^2 * m2_thetali_thetali)
    return sqrt(max(var_s, zero(var_s)))
end

# ── Double Gaussian ─────────────────────────────────────────────────────────────

"""
Cloud fraction and condensate from a two-component Gaussian mixture in the saturation deficit, whose
shape is set by the deficit's skewness alone.

A subtype supplies [`width_ratios`](@ref); the mixture weight, the component means and the integrals
are shared. The weight solves the skewness constraint by bisection. At zero skewness that constraint is
degenerate — every weight satisfies it — and the mixture collapses to [`SommeriaDeardorff`](@ref),
which is what is returned.

Because the normalised parameters depend on `sk` only, cloud fraction and `qbar_l/sigma_s` are
functions of `(sk, Q1)` alone.

Reference: Larson, Golaz and Cotton (2001a) for the weight constraint.
"""
abstract type AbstractDoubleGaussian <: AbstractClosure end

required_inputs(::AbstractDoubleGaussian) = [:sbar, :sigma_s, :skewness_s]

"""
    width_ratios(c::AbstractDoubleGaussian, sk) -> (sigma1/sigma, sigma2/sigma)

Component width ratios of the mixture at skewness `sk`.
"""
width_ratios(c::AbstractDoubleGaussian, sk) = throw(MethodError(width_ratios, (c, sk)))

"""
    Larson2001(; alpha = 2, gamma = 0.6)

Width closure `sigma_i/sigma = 1 +/- gamma sk / sqrt(alpha + sk^2)`.

Reference: Larson, Golaz and Cotton (2001a), Eqs. 22-24.
"""
struct Larson2001{FT<:AbstractFloat} <: AbstractDoubleGaussian
    alpha::FT
    gamma::FT
end

Larson2001(; alpha = 2.0, gamma = 0.6) = Larson2001(promote(float(alpha), float(gamma))...)

function width_ratios(c::Larson2001, sk)
    d = c.gamma * sk / sqrt(c.alpha + sk^2)
    return (1 + d, 1 - d)
end

"""
    Naumann2013(; alpha = 2, gamma = (0.73, 0.46, 0.78, 0.73))

Refit of [`Larson2001`](@ref)'s width closure, with a separate branch for positive and negative
skewness. `gamma` is `(g1, g2, g3, g4)`, the first pair used at positive skewness.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eqs. 2-4.
"""
struct Naumann2013{FT<:AbstractFloat} <: AbstractDoubleGaussian
    alpha::FT
    gamma::NTuple{4,FT}
end

function Naumann2013(; alpha = 2.0, gamma = (0.73, 0.46, 0.78, 0.73))
    vals = promote(float(alpha), float.(gamma)...)
    return Naumann2013(first(vals), Base.tail(vals))
end

function width_ratios(c::Naumann2013, sk)
    a = c.alpha
    g1, g2, g3, g4 = c.gamma
    sk > 0 && return (1 + g1 * sk / sqrt(a), 1 - g2 * sk / sqrt(a + sk^2))
    return (1 + g3 * sk / sqrt(a + sk^2), 1 - g4 * sk / sqrt(a + sk^2))
end

"The skewness constraint, whose root in `weight` fixes the mixture."
function _skew_residual(weight, sk, r1, r2)
    q = 1 - weight * r1^2 - (1 - weight) * r2^2
    q <= 0 && return NaN
    lead = sqrt(weight * (1 - weight) * q)
    bracket = 3 * r1^2 - 3 * r2^2 + ((1 - 2 * weight) / (weight * (1 - weight))) * q
    return sk - lead * bracket
end

"""
    _weight_domain(r1, r2) -> (lo, hi)

Weights for which `q = 1 - a r1^2 - (1-a) r2^2` is positive. `q` is linear in `a`, so this is a
sub-interval of `(0, 1)` and not all of it: the wider component's variance alone can exceed the grid
variance, which leaves no room for a spread between the component means.
"""
function _weight_domain(r1, r2)
    A = float(r2^2 - r1^2)
    B = float(1 - r2^2)
    z, u = zero(A), one(A)
    if abs(A) < eps(u)
        return B > 0 ? (z, u) : (u, u)   # empty when the common width already exceeds one
    end
    cut = clamp(-B / A, z, u)
    return A < 0 ? (z, cut) : (cut, u)
end

"""
Bisect the skewness constraint for the mixture weight, inside the domain where the component spread is
real. Toward the interior end the constraint's leading factor vanishes and the residual tends to the
skewness itself; toward the vanishing-weight end it diverges, so a root is bracketed.
"""
function _solve_weight(sk, r1, r2; maxiter = 200)
    dlo, dhi = _weight_domain(r1, r2)
    FT = float(promote_type(typeof(sk), typeof(dhi)))
    # q vanishes linearly at the domain edge, so the bracket is inset by sqrt(eps): any closer and the
    # sign of q is rounding noise on r1^2 rather than a constraint
    margin = sqrt(eps(FT))
    dhi - dlo > margin || return nothing
    inset = (dhi - dlo) * margin
    lo, hi = dlo + inset, dhi - inset
    flo, fhi = _skew_residual(lo, sk, r1, r2), _skew_residual(hi, sk, r1, r2)
    (isnan(flo) || isnan(fhi) || flo * fhi > 0) && return nothing
    atol = eps(FT) * max(abs(sk), one(FT))
    xtol = eps(FT) * (dhi - dlo)
    for _ in 1:maxiter
        mid = (lo + hi) / 2
        fmid = _skew_residual(mid, sk, r1, r2)
        isnan(fmid) && return nothing
        (abs(fmid) <= atol || hi - lo <= xtol) && return mid
        if flo * fmid <= 0
            hi, fhi = mid, fmid
        else
            lo, flo = mid, fmid
        end
    end
    return (lo + hi) / 2
end

"""
    _skew_residual_partials(weight, r1, r2) -> (dF_dweight, dF_dr1, dF_dr2)

Derivatives of [`_skew_residual`](@ref) at a point where `q > 0`, in closed form.

The skewness enters the residual only as an additive term, so `dF/dsk` is one and the skewness is not
an argument here. Checked against a central difference of the residual itself, which is what makes
hand-derived algebra safe to rely on.
"""
function _skew_residual_partials(weight, r1, r2)
    q = 1 - weight * r1^2 - (1 - weight) * r2^2
    u = weight * (1 - weight)
    lead = sqrt(u * q)
    m = (1 - 2 * weight) / u
    bracket = 3 * r1^2 - 3 * r2^2 + m * q

    q_w = r2^2 - r1^2
    u_w = 1 - 2 * weight
    lead_w = (u_w * q + u * q_w) / (2 * lead)
    m_w = (-2 * u - (1 - 2 * weight) * u_w) / u^2
    bracket_w = m_w * q + m * q_w

    q_r1 = -2 * weight * r1
    lead_r1 = u * q_r1 / (2 * lead)
    bracket_r1 = 6 * r1 + m * q_r1

    q_r2 = -2 * (1 - weight) * r2
    lead_r2 = u * q_r2 / (2 * lead)
    bracket_r2 = -6 * r2 + m * q_r2

    return (-(lead_w * bracket + lead * bracket_w),
            -(lead_r1 * bracket + lead * bracket_r1),
            -(lead_r2 * bracket + lead * bracket_r2))
end

# The weight solves F(a; sk, r1, r2) = 0, so the implicit function theorem gives its derivatives from
# the residual's partials at the root. Differentiating the bisection itself would differentiate the
# iterate, which is piecewise constant in sk and so has no useful gradient anywhere.
function ChainRulesCore.rrule(::typeof(_solve_weight), sk, r1, r2; maxiter::Int = 200)
    weight = _solve_weight(sk, r1, r2; maxiter = maxiter)
    function solve_weight_pullback(dweight)
        (weight === nothing || dweight isa ChainRulesCore.AbstractZero) && return (
            ChainRulesCore.NoTangent(), ChainRulesCore.ZeroTangent(),
            ChainRulesCore.ZeroTangent(), ChainRulesCore.ZeroTangent())
        F_w, F_r1, F_r2 = _skew_residual_partials(weight, r1, r2)
        return (ChainRulesCore.NoTangent(), -dweight / F_w,
                -dweight * F_r1 / F_w, -dweight * F_r2 / F_w)
    end
    return weight, solve_weight_pullback
end

function evaluate(c::AbstractDoubleGaussian, input)
    _require(c, input)
    sigma = input[:sigma_s]
    sigma > 0 || throw(ArgumentError("sigma_s must be positive, got $sigma"))
    sbar, sk = input[:sbar], input[:skewness_s]
    Q1 = sbar / sigma

    # at zero skewness the weight constraint is satisfied by every weight; the mixture is one Gaussian
    if abs(sk) < sqrt(eps(float(typeof(sk))))
        C, ql_over_sigma = gaussian_cloud(Q1)
        return (cloud_fraction = C, ql = ql_over_sigma * sigma, Q1 = Q1, skewness = sk,
                weight = 0.5, s1 = sbar, s2 = sbar, sigma1 = sigma, sigma2 = sigma)
    end

    r1, r2 = width_ratios(c, sk)
    weight = _solve_weight(sk, r1, r2)
    weight === nothing && throw(ArgumentError(
        "$(nameof(typeof(c))) admits no mixture weight at skewness $sk; the skewness constraint has " *
        "no root where the component spread is real"))

    q = 1 - weight * r1^2 - (1 - weight) * r2^2
    spread = sqrt(max(q, zero(q)))
    s1 = sbar + sqrt((1 - weight) / weight) * spread * sigma
    s2 = sbar - sqrt(weight / (1 - weight)) * spread * sigma
    sigma1, sigma2 = r1 * sigma, r2 * sigma

    C = weight * _Q(s1 / sigma1) + (1 - weight) * _Q(s2 / sigma2)
    ql = s1 * weight * _Q(s1 / sigma1) + s2 * (1 - weight) * _Q(s2 / sigma2) +
         weight * sigma1 * _phi(s1 / sigma1) + (1 - weight) * sigma2 * _phi(s2 / sigma2)

    return (cloud_fraction = C, ql = ql, Q1 = Q1, skewness = sk,
            weight = weight, s1 = s1, s2 = s2, sigma1 = sigma1, sigma2 = sigma2)
end

# ── Liquid water flux ───────────────────────────────────────────────────────────

"""
The condensate flux from the deficit flux:

    <w' ql'> = F C <w' s'>

A subtype supplies the enhancement factor [`flux_factor`](@ref), which is unity for `Q1 > 0`.
"""
abstract type AbstractLiquidFlux <: AbstractClosure end

"`Q1` below which the flux is taken as zero."
const FLUX_Q1_FLOOR = -4.0

"""
    flux_factor(c::AbstractLiquidFlux, input) -> F

The enhancement factor of `c`, reading only the inputs its own `required_inputs` declares.
"""
flux_factor(c::AbstractLiquidFlux, input) = throw(MethodError(flux_factor, (c, input)))

"""
    CuijpersBechtoldFlux(; decay = 1.4)

`F = exp(-decay Q1)` for `Q1 <= 0`.

Reference: Cuijpers and Bechtold, J. Atmos. Sci. 52, 2486-2490 (1995).
"""
struct CuijpersBechtoldFlux{FT<:AbstractFloat} <: AbstractLiquidFlux
    decay::FT
end

CuijpersBechtoldFlux(; decay = 1.4) = CuijpersBechtoldFlux(float(decay))

required_inputs(::CuijpersBechtoldFlux) = [:Q1, :cloud_fraction, :flux_ws]

function flux_factor(c::CuijpersBechtoldFlux, input)
    Q1 = input[:Q1]
    return Q1 > 0 ? one(Q1) : exp(-c.decay * Q1)
end

"""
    NaumannFlux(; scale = 1.5, skew_gain = 0.25)

`F = scale exp(skew_gain sk) Q1^2 + 1` for `Q1 <= 0`.

Reference: Naumann, Seifert and Mellado, Geosci. Model Dev. 6, 1641-1657 (2013), Eqs. 10 and 11.
"""
struct NaumannFlux{FT<:AbstractFloat} <: AbstractLiquidFlux
    scale::FT
    skew_gain::FT
end

NaumannFlux(; scale = 1.5, skew_gain = 0.25) = NaumannFlux(promote(float(scale), float(skew_gain))...)

required_inputs(::NaumannFlux) = [:Q1, :skewness_s, :cloud_fraction, :flux_ws]

function flux_factor(c::NaumannFlux, input)
    Q1 = input[:Q1]
    return Q1 > 0 ? one(Q1) : c.scale * exp(c.skew_gain * input[:skewness_s]) * Q1^2 + 1
end

function evaluate(c::AbstractLiquidFlux, input; floor = FLUX_Q1_FLOOR)
    _require(c, input)
    Q1 = input[:Q1]
    (Q1 < floor) && return (flux_wql = zero(Q1), F = zero(Q1))
    F = flux_factor(c, input)
    return (flux_wql = F * input[:cloud_fraction] * input[:flux_ws], F = F)
end

# ── Analytic double Gaussian in (w, thetal, qt) ─────────────────────────────────

"""
    ADG1(; sigma_w_ratio = 0.4, qt_skew_ratio = 1.2)

The joint two-component Gaussian in vertical velocity, liquid water potential temperature and total
water, with its shape driven by the skewness of `w`:

    Sk_w  = <w'^3> / <w'^2>^(3/2)
    a     = (1/2) { 1 - Sk_w [1 / (4 (1 - r^2)^3 + Sk_w^2)]^(1/2) }
    w1    = + ((1-a)/a)^(1/2) (1 - r^2)^(1/2)          (normalised by sqrt(<w'^2>))
    w2    = - (a/(1-a))^(1/2) (1 - r^2)^(1/2)
    th1   = - [<w' thl'> / (sqrt(<w'^2>) sqrt(<thl'^2>))] / w2
    th2   = - [same] / w1

and likewise for `qt` with `<w' qt'>`. `r` is the common component width of `w` in units of its own
standard deviation, `0.4` in the reference. The skewness of `qt` is taken proportional to that of `w`.

This is the PDF the simplified higher-order closure assumes; the difference there is that the higher
moments are diagnosed rather than prognosed.

References: Golaz, Larson and Cotton, J. Atmos. Sci. 59, 3540-3551 (2002), Eqs. 2a, 3-7 and 22, with
the family of Larson et al. (2002); Bogenschutz and Krueger, J. Adv. Model. Earth Syst. 5, 195-211
(2013).
"""
struct ADG1{FT<:AbstractFloat} <: AbstractClosure
    sigma_w_ratio::FT
    qt_skew_ratio::FT
    function ADG1(; sigma_w_ratio::Real = 0.4, qt_skew_ratio::Real = 1.2)
        r, s = promote(float(sigma_w_ratio), float(qt_skew_ratio))
        0 < r < 1 || throw(ArgumentError("sigma_w_ratio must lie in (0, 1), got $r"))
        return new{typeof(r)}(r, s)
    end
end

required_inputs(::ADG1) = [:m2_w_w, :m3_w_w_w, :m2_thetali_thetali, :m2_qt_qt,
                           :m2_thetali_w, :m2_qt_w]

"""
    adg1_weight(Sk_w, sigma_w_ratio) -> a

The mixture weight, which is `1/2` at zero skewness and moves toward zero as skewness rises.
"""
adg1_weight(Sk_w, r) = (1 - Sk_w * sqrt(1 / (4 * (1 - r^2)^3 + Sk_w^2))) / 2

function evaluate(c::ADG1, input)
    _require(c, input)
    var_w = input[:m2_w_w]
    var_w > 0 || throw(ArgumentError("m2_w_w must be positive, got $var_w"))
    r = c.sigma_w_ratio

    Sk_w = input[:m3_w_w_w] / var_w^(3 / 2)
    a = adg1_weight(Sk_w, r)
    (0 < a < 1) || throw(ArgumentError("ADG1 weight left (0, 1) at Sk_w = $Sk_w"))

    spread = sqrt(1 - r^2)
    w1 = +sqrt((1 - a) / a) * spread
    w2 = -sqrt(a / (1 - a)) * spread

    # normalised component offsets of a scalar, from its flux with w
    function offsets(var_x, flux_wx)
        var_x > 0 || throw(ArgumentError("a scalar variance must be positive, got $var_x"))
        rho = flux_wx / (sqrt(var_w) * sqrt(var_x))
        return (-rho / w2, -rho / w1)
    end

    th1, th2 = offsets(input[:m2_thetali_thetali], input[:m2_thetali_w])
    qt1, qt2 = offsets(input[:m2_qt_qt], input[:m2_qt_w])

    return (weight = a, Sk_w = Sk_w, Sk_qt = c.qt_skew_ratio * Sk_w,
            w1 = w1, w2 = w2, thetali1 = th1, thetali2 = th2, qt1 = qt1, qt2 = qt2,
            sigma_w_component = r,
            tke = 3 * var_w / 2)
end

# ── Temperature ramps ───────────────────────────────────────────────────────────

"""
    LiquidFractionRamp(tmin, tmax, exponent)

Supercooled liquid fraction from temperature alone:

    x_liq = clamp((T - tmin) / (tmax - tmin), 0, 1)^exponent

All condensate is ice at or below `tmin` and liquid at or above `tmax`. This is the family the
turbulence-informed schemes are meant to replace, kept as a reference curve.
"""
struct LiquidFractionRamp{FT<:AbstractFloat} <: AbstractClosure
    tmin::FT
    tmax::FT
    exponent::FT
    function LiquidFractionRamp(tmin::Real, tmax::Real, exponent::Real)
        t0, t1, e = promote(float(tmin), float(tmax), float(exponent))
        t1 > t0 || throw(ArgumentError("tmax must exceed tmin, got tmin = $t0 and tmax = $t1"))
        return new{typeof(t0)}(t0, t1, e)
    end
end

required_inputs(::LiquidFractionRamp) = [:mean_ta]

function evaluate(c::LiquidFractionRamp, input)
    _require(c, input)
    T = input[:mean_ta]
    return (liquid_fraction = clamp((T - c.tmin) / (c.tmax - c.tmin), 0, 1)^c.exponent,)
end

"""
    lmdz_ramp(FT = Float64) -> LiquidFractionRamp

The LMDZ ramp: `-30 C` to `0 C` with exponent `1/2`.

Reference: Madeleine et al. (2020), as reported by Vignon et al., Atmos. Chem. Phys. 26, 1847-1865
(2026), Eq. 5.
"""
lmdz_ramp(::Type{FT} = Float64) where {FT<:AbstractFloat} =
    LiquidFractionRamp(FT(243.15), FT(273.15), FT(0.5))

# ── Mixed phase: the stochastic-Squires family ──────────────────────────────────

"""
    squires_coefficient(; g, Lv, cp, Rv, Rd, T) -> a0

The coefficient multiplying vertical velocity in the supersaturation budget:

    a0 = g Lv / (cp Rv T^2) - g / (Rd T)

It is the `a` of the Squires equation, the `a_i` of the turbulence-informed phase partitioning, and the
`a` of the threshold-velocity condition — one quantity under three names in the literature.

Reference: Korolev and Field, restating Korolev and Mazin, Q. J. R. Meteorol. Soc. 129, 3141-3185
(2003); printed as Eq. 3 of Korolev and Field, "Effect of dynamics on the formation of mixed phase
regions in stratiform clouds".
"""
squires_coefficient(; g, Lv, cp, Rv, Rd, T) = g * Lv / (cp * Rv * T^2) - g / (Rd * T)

"""
    activation_ascent(a0, eta) -> dZ

`dZ = ln(eta) / a0`, the shortest ascent that carries a parcel from ice saturation to water
saturation, with `eta = e_sw / e_si` at the parcel's temperature.

Below about -20 C this exceeds 300 m, which is why liquid activation inside ice cloud becomes harder
as the cloud gets colder.

Reference: Korolev and Field, Eq. 4.
"""
activation_ascent(a0, eta) = log(eta) / a0

"""
    lagrangian_decorrelation_time(; sigma_w, dissipation, C0, gamma = 1.0) -> tau_d

    tau_d = (4/3) (e / (eps C0)) gamma,    e = (3/2) sigma_w^2

The time over which a turbulent parcel forgets its velocity. `C0` is the Lagrangian structure-function
constant and `gamma` a tuning coefficient; both are properties of the scheme being evaluated, not of
the data, so neither has a default here.

Reference: Vignon et al., Atmos. Chem. Phys. 26, 1847-1865 (2026), Eqs. 10 and 11.
"""
function lagrangian_decorrelation_time(; sigma_w, dissipation, C0, gamma = 1.0)
    dissipation > 0 || throw(ArgumentError("the dissipation rate must be positive, got $dissipation"))
    C0 > 0 || throw(ArgumentError("C0 must be positive, got $C0"))
    e = 3 * sigma_w^2 / 2
    return 4 * e * gamma / (3 * dissipation * C0)
end

"""
    KorolevFieldActivation()

Whether liquid can activate inside an ice cloud, from the threshold updraught

    u_z* = b_i* N_i rbar_i / a0

with activation when `u_z > u_z*`. This is necessary but not sufficient: the parcel must also be lifted
far enough to reach water saturation, which is [`activation_ascent`](@ref).

`b_i_star` is the temperature- and pressure-dependent coefficient of Korolev and Mazin (2003). This
module does not derive it, so the caller supplies it and there is no default.

Reference: Korolev and Field, Eqs. 1, 2 and 4; Korolev and Field, J. Atmos. Sci. 65, 66-86 (2008).
"""
struct KorolevFieldActivation <: AbstractClosure end

required_inputs(::KorolevFieldActivation) = [:a0, :b_i_star, :ni, :radius_i, :w, :eta]

function evaluate(c::KorolevFieldActivation, input)
    _require(c, input)
    a0 = input[:a0]
    a0 > 0 || throw(ArgumentError("the Squires coefficient must be positive, got $a0"))
    threshold = input[:b_i_star] * input[:ni] * input[:radius_i] / a0
    return (threshold_velocity = threshold,
            activates = input[:w] > threshold,
            activation_ascent = activation_ascent(a0, input[:eta]))
end

"""
    FieldFurtado(; homogenisation = false)

Liquid cloud fraction and content from a Gaussian ice supersaturation, forced by a red-noise updraught
and relaxed by deposition onto pre-existing ice:

    sigma_S^2 = (1/2) a0^2 sigma_w^2 tau_d / (1/tau_p [+ 1/tau_E])
    <S_i>     = (a0 wbar [+ S_E/tau_E]) / (1/tau_p [+ 1/tau_E])
    alpha_l   = integral of f(S_i) above S_iw
    q_l       = integral of q_si (S_i - S_iw) f(S_i) above S_iw

The bracketed terms appear when `homogenisation` is set, which reinstates the exchange of a parcel with
its surroundings at a timescale `tau_E` toward an environmental supersaturation `S_E`.

Both integrals are a Gaussian above a threshold, which is the same pair [`gaussian_cloud`](@ref)
returns, evaluated at `(<S_i> - S_iw) / sigma_S`.

`tau_p` is a function of the first moment of the ice size distribution and is supplied by the caller;
this module does not model the ice population. A source without an ice size distribution cannot
evaluate this closure at all.

References: Field, Hill, Furtado and Korolev, Q. J. R. Meteorol. Soc. 140, 870-880 (2014); Furtado et
al., J. Atmos. Sci. (2016); Raillard et al. (2025) as reported by Vignon et al., Atmos. Chem. Phys. 26,
1847-1865 (2026), Eqs. 6-9, 12, 13, 17 and 18.
"""
struct FieldFurtado <: AbstractClosure
    homogenisation::Bool
    FieldFurtado(; homogenisation::Bool = false) = new(homogenisation)
end

required_inputs(c::FieldFurtado) = c.homogenisation ?
    [:a0, :sigma_w, :w, :tau_p, :tau_d, :qsi, :s_iw, :tau_E, :s_E] :
    [:a0, :sigma_w, :w, :tau_p, :tau_d, :qsi, :s_iw]

function evaluate(c::FieldFurtado, input)
    _require(c, input)
    a0, sigma_w, tau_p, tau_d = input[:a0], input[:sigma_w], input[:tau_p], input[:tau_d]
    (tau_p > 0 && tau_d > 0) || throw(ArgumentError("both timescales must be positive"))

    rate = 1 / tau_p + (c.homogenisation ? 1 / input[:tau_E] : zero(1 / tau_p))
    forcing = a0 * input[:w] + (c.homogenisation ? input[:s_E] / input[:tau_E] : zero(a0 * input[:w]))

    var_S = a0^2 * sigma_w^2 * tau_d / (2 * rate)
    sigma_S = sqrt(max(var_S, zero(var_S)))
    mean_S = forcing / rate
    sigma_S > 0 || throw(ArgumentError("the supersaturation spread vanished; sigma_w must be positive"))

    # the excess of a Gaussian above a threshold, in units of its own spread
    Q = (mean_S - input[:s_iw]) / sigma_S
    fraction, excess_over_sigma = gaussian_cloud(Q)

    return (liquid_fraction = fraction,
            ql = input[:qsi] * excess_over_sigma * sigma_S,
            mean_supersaturation = mean_S, sigma_supersaturation = sigma_S, Q = Q)
end

# ── The calibratable constants of each closure ──────────────────────────────────

"""
    free_parameters(c::AbstractClosure) -> NamedTuple

The calibratable constants of `c`, under their published names and in the shapes the type stores them.
A closure with no free constant returns an empty `NamedTuple`. A field selecting a *form* rather than
scaling one is absent, since enumerating forms is a separate variant rather than a fit.
"""
free_parameters(::AbstractClosure) = NamedTuple()
free_parameters(c::Larson2001) = (alpha = c.alpha, gamma = c.gamma)
free_parameters(c::Naumann2013) = (alpha = c.alpha, gamma = c.gamma)
free_parameters(c::CuijpersBechtoldFlux) = (decay = c.decay,)
free_parameters(c::NaumannFlux) = (scale = c.scale, skew_gain = c.skew_gain)
free_parameters(c::ADG1) = (sigma_w_ratio = c.sigma_w_ratio, qt_skew_ratio = c.qt_skew_ratio)
free_parameters(c::LiquidFractionRamp) = (tmin = c.tmin, tmax = c.tmax, exponent = c.exponent)

"""
    with_parameters(c::AbstractClosure, p::NamedTuple) -> typeof(c)

`c` with the named constants replaced and every other field kept, built through the type's own
constructor, so a value the type rejects throws here.
"""
with_parameters(c::AbstractClosure, ::NamedTuple) = c
with_parameters(c::Larson2001, p::NamedTuple) =
    Larson2001(; alpha = get(p, :alpha, c.alpha), gamma = get(p, :gamma, c.gamma))
with_parameters(c::Naumann2013, p::NamedTuple) =
    Naumann2013(; alpha = get(p, :alpha, c.alpha), gamma = get(p, :gamma, c.gamma))
with_parameters(c::CuijpersBechtoldFlux, p::NamedTuple) =
    CuijpersBechtoldFlux(; decay = get(p, :decay, c.decay))
with_parameters(c::NaumannFlux, p::NamedTuple) =
    NaumannFlux(; scale = get(p, :scale, c.scale), skew_gain = get(p, :skew_gain, c.skew_gain))
with_parameters(c::ADG1, p::NamedTuple) =
    ADG1(; sigma_w_ratio = get(p, :sigma_w_ratio, c.sigma_w_ratio),
         qt_skew_ratio = get(p, :qt_skew_ratio, c.qt_skew_ratio))
with_parameters(c::LiquidFractionRamp, p::NamedTuple) =
    LiquidFractionRamp(get(p, :tmin, c.tmin), get(p, :tmax, c.tmax),
                       get(p, :exponent, c.exponent))

"""
    parameter_bounds(c::AbstractClosure) -> NamedTuple

Admissible interval `(lo, hi)` per free parameter, shaped like [`free_parameters`](@ref). This is the
domain over which the published form stays meaningful, not a prior: a fit may narrow it and may not
widen it.
"""
parameter_bounds(::AbstractClosure) = NamedTuple()
# a width ratio is 1 +/- gamma * sk/sqrt(alpha + sk^2), whose factor tends to 1, so |gamma| < 1 keeps
# both component widths positive at every skewness
parameter_bounds(::Larson2001) = (alpha = (1.0e-6, 1.0e3), gamma = (-1.0, 1.0))
parameter_bounds(::Naumann2013) =
    (alpha = (1.0e-6, 1.0e3), gamma = ((-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0), (-1.0, 1.0)))
# F = exp(-decay * Q1) is an enhancement on the subsaturated side, so decay is non-negative
parameter_bounds(::CuijpersBechtoldFlux) = (decay = (0.0, 10.0),)
parameter_bounds(::NaumannFlux) = (scale = (0.0, 20.0), skew_gain = (-2.0, 2.0))
# the ADG1 constructor already restricts sigma_w_ratio to (0, 1)
parameter_bounds(::ADG1) = (sigma_w_ratio = (1.0e-3, 1.0 - 1.0e-3), qt_skew_ratio = (-5.0, 5.0))
parameter_bounds(::LiquidFractionRamp) =
    (tmin = (180.0, 273.15), tmax = (233.0, 300.0), exponent = (0.1, 5.0))

"Whether `c` has any constant to calibrate."
is_calibratable(c::AbstractClosure) = !isempty(free_parameters(c))

_width(::Real) = 1
_width(::NTuple{N,Real}) where {N} = N

_names(name::Symbol, ::Real) = (name,)
_names(name::Symbol, ::NTuple{N,Real}) where {N} = ntuple(i -> Symbol(name, "[", i, "]"), N)

_offsets(::Tuple{}) = ()
_offsets(w::Tuple) = (0, cumsum(Base.front(w))...)

_cat() = ()
_cat(a::Tuple) = a
_cat(a::Tuple, rest::Tuple...) = (a..., _cat(rest...)...)

_as_tuple(v::Real) = (v,)
_as_tuple(v::NTuple{N,Real}) where {N} = v

"""
    parameter_names(c::AbstractClosure) -> Tuple{Vararg{Symbol}}

One name per scalar degree of freedom, with a tuple-valued constant expanded as `gamma[1]`, `gamma[2]`
and so on. Empty when `c` has no constant to calibrate.
"""
parameter_names(c::AbstractClosure) = _flat_names(free_parameters(c))
_flat_names(::NamedTuple{(),Tuple{}}) = ()
_flat_names(p::NamedTuple) = _cat(map(_names, keys(p), values(p))...)

"""
    parameter_values(c::AbstractClosure) -> Tuple

The free constants flattened in the order [`parameter_names`](@ref) reports, each in the type `c`
itself stores it in. A tuple rather than a vector, so an empty one raises no question of what its
element type would have been and a full one is typed by the closure rather than by this protocol.
"""
parameter_values(c::AbstractClosure) = _flat_values(free_parameters(c))
_flat_values(::NamedTuple{(),Tuple{}}) = ()
_flat_values(p::NamedTuple) = _cat(map(_as_tuple, values(p))...)

"""
    parameter_bounds_flat(c::AbstractClosure) -> Tuple

The bounds flattened to match [`parameter_values`](@ref), each interval converted to the type of the
constant it bounds.
"""
function parameter_bounds_flat(c::AbstractClosure)
    p, b = free_parameters(c), parameter_bounds(c)
    isempty(p) && return ()
    keys(b) === keys(p) || throw(ArgumentError(
        "$(nameof(typeof(c))) declares parameters $(keys(p)) but bounds $(keys(b))"))
    for k in keys(p)
        v, bk = p[k], b[k]
        if v isa Real
            bk isa Tuple{Real,Real} ||
                throw(ArgumentError("bounds for :$k should be one (lo, hi)"))
        else
            length(bk) == length(v) || throw(ArgumentError(
                "bounds for :$k should hold $(length(v)) intervals, got $(length(bk))"))
        end
    end
    vals = parameter_values(c)
    flat = _cat(map(_as_bounds, values(p), values(b))...)
    return ntuple(i -> (oftype(vals[i], flat[i][1]), oftype(vals[i], flat[i][2])), length(vals))
end

_as_bounds(::Real, b::Tuple{Real,Real}) = (b,)
_as_bounds(::NTuple{N,Real}, b::NTuple{N,Tuple{Real,Real}}) where {N} = b

"""
    parameter_vector(c::AbstractClosure) -> Vector

[`parameter_values`](@ref) as a mutable vector, for the one boundary that needs one: an optimiser.
"""
parameter_vector(c::AbstractClosure) = collect(parameter_values(c))

"[`parameter_bounds_flat`](@ref) as a vector, for the same boundary."
bounds_vector(c::AbstractClosure) = collect(parameter_bounds_flat(c))

"""
    rebuild(c::AbstractClosure, theta::AbstractVector{<:Real}) -> typeof(c)

`c` with its free constants taken from `theta`, in the order [`parameter_names`](@ref) reports. A
`theta` the closure's own constructor rejects throws.
"""
function rebuild(c::AbstractClosure, theta::Union{AbstractVector{<:Real},Tuple{Vararg{Real}}})
    p = free_parameters(c)
    isempty(p) && return c
    w = map(_width, values(p))
    total = sum(w)
    length(theta) == total || throw(DimensionMismatch(
        "$(nameof(typeof(c))) has $total free parameter(s), got $(length(theta))"))
    offs = _offsets(w)
    # each constant comes back in the type the closure holds it in, so a reduced-precision closure
    # stays there instead of being widened by whatever an optimiser happened to work in
    vals = ntuple(length(w)) do k
        v, o = values(p)[k], offs[k]
        v isa Real ? oftype(v, theta[o + 1]) : ntuple(j -> oftype(v[j], theta[o + j]), _width(v))
    end
    return with_parameters(c, NamedTuple{keys(p)}(vals))
end

end # module
