"""
Synthetic rows whose truth is a chosen closure at chosen constants.

Because the rows are generated *from* a closure, a correct fit has to recover the constants that made
them, and a skill of one is the right answer. That is what makes the calibration test a test rather
than a pin of whatever the optimiser happened to return.

The rows carry Schema column names throughout, so nothing here knows about any particular dataset.
"""
module MakeFixture

using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD

export StubThermo, stub_provider, synthetic_rows, retype

"A provider with this file's own constants, so the fixture depends on no model."
struct StubThermo{FT} <: MLCD.ClosureInputs.AbstractThermodynamics
    Rd::FT
    Rv::FT
    cp::FT
    Lv::FT
    Ls::FT
    T0::FT
    e0::FT
    p0::FT
    g::FT
end

stub_provider() = StubThermo(287.0, 461.5, 1004.0, 2.5e6, 2.834e6, 273.16, 611.657, 1.0e5, 9.81)

MLCD.ClosureInputs.exner(t::StubThermo, p) = (p / t.p0)^(t.Rd / t.cp)
MLCD.ClosureInputs.liquid_temperature(t::StubThermo, thetali, p) = thetali * MLCD.ClosureInputs.exner(t, p)
MLCD.ClosureInputs.lv_over_cp(t::StubThermo) = t.Lv / t.cp
_esat(t::StubThermo, L, T) = t.e0 * exp(-L / t.Rv * (1 / T - 1 / t.T0))
function _qsat(t::StubThermo, L, T, p)
    eps = t.Rd / t.Rv
    e = _esat(t, L, T)
    return eps * e / (p - (1 - eps) * e)
end
MLCD.ClosureInputs.qsat_liquid(t::StubThermo, T, p) = _qsat(t, t.Lv, T, p)
MLCD.ClosureInputs.qsat_ice(t::StubThermo, T, p) = _qsat(t, t.Ls, T, p)
MLCD.ClosureInputs.beta_liquid(t::StubThermo, T, p) = t.Lv * MLCD.ClosureInputs.qsat_liquid(t, T, p) / (t.Rv * T^2)
MLCD.ClosureInputs.eta_liquid_ice(t::StubThermo, T) = exp((t.Ls - t.Lv) / t.Rv * (1 / T - 1 / t.T0))
MLCD.ClosureInputs.squires_a0(t::StubThermo, T, p) =
    MLCD.Closures.squires_coefficient(g = t.g, Lv = t.Lv, cp = t.cp, Rv = t.Rv, Rd = t.Rd, T = T)
MLCD.ClosureInputs.constant_provenance(::StubThermo) = Dict("source" => "MakeFixture.StubThermo")

"""
    synthetic_rows(c, tp = stub_provider(); kwargs...) -> DataFrame

Rows spanning `q1s` by `sks`, whose `n__cloud/n` and `mean_ql` are exactly what `c` predicts there.

`n__cloud` is stored as a real number rather than a count, so the cloud fraction a fit sees is exact
and recovery is limited by the optimiser rather than by rounding to whole samples.

The saturation deficit is `q1 * sigma_s` in every case whatever the case temperature, because
`mean_qt` is built back from it, so the cloud fraction and condensate a double-Gaussian closure sees
do not depend on `dthetali`.

The column sits in the mixed-phase band by default, so a phase-partitioning closure has a temperature
range it is defined over. Above `t_liquid` every such closure returns all-liquid and the fixture's own
phase split would have to invent ice at temperatures where none exists.
"""
function synthetic_rows(c::MLCD.Closures.AbstractClosure, tp::MLCD.ClosureInputs.AbstractThermodynamics = stub_provider();
                        q1s = range(-2.0, 2.0; length = 13),
                        sks = range(-0.4, 1.2; length = 5),
                        sigma_s::FT = 2.0e-4, p::FT = 9.5e4,
                        thetali::FT = 265.0, n::FT = 1024.0,
                        var_w::FT = 0.36, sk_w::FT = 0.3,
                        var_thetali::FT = 0.04, dthetali::FT = 4.0,
                        t_ice::FT = 233.15, t_liquid::FT = 273.15) where {FT}
    rows = DataFrames.DataFrame()
    for (k, sk) in enumerate(sks), q1 in q1s
        # the case temperature and the turbulence vary by case, so `tke`, `liquid_fraction` and any
        # temperature-dependent closure have a variance to explain rather than one value repeated
        thl = thetali + dthetali * oftype(thetali, k - 3)
        vw = var_w * (oftype(var_w, 3 + k) / 5)

        Tl = MLCD.ClosureInputs.liquid_temperature(tp, thl, p)
        qs = MLCD.ClosureInputs.qsat_liquid(tp, Tl, p)
        beta = MLCD.ClosureInputs.beta_liquid(tp, Tl, p)
        a_L = 1 / (1 + MLCD.ClosureInputs.lv_over_cp(tp) * beta)

        # sigma_s^2 = a_L^2 (m2_qt_qt + (beta P)^2 m2_thetali_thetali) with the cross term zero, so the
        # total-water variance is whatever leaves the requested spread once thetali has contributed. A
        # zero thetali variance would leave the fixture unable to feed ADG1, which rejects one.
        bP = beta * MLCD.ClosureInputs.exner(tp, p)
        var_qt = (sigma_s / a_L)^2 - bP^2 * var_thetali
        var_qt > 0 || throw(ArgumentError(
            "sigma_s = $sigma_s is too small to carry var_thetali = $var_thetali at p = $p, T = $Tl"))

        sbar = q1 * sigma_s
        row = (source = "fixture", case = "c$(k)", z = 100.0 + 50.0 * k, dz = 50.0,
               extent_x = 400.0, n = n,
               mean_p = p, mean_ta = Tl, mean_thetali = thl,
               mean_qt = qs + sbar / a_L, mean_w = 0.0,
               m2_qt_qt = var_qt, m2_qt_thetali = 0.0, m2_thetali_thetali = var_thetali,
               m2_s_s = sigma_s^2, m3_s_s_s = sk * sigma_s^3,
               m2_w_w = vw, m3_w_w_w = sk_w * vw^1.5,
               m2_u_u = 0.25 * vw, m2_v_v = 0.3 * vw,
               m2_qt_w = 1.0e-5, m2_thetali_w = -0.02, m2_s_w = 1.5e-5)

        inp = MLCD.ClosureInputs.closure_inputs(row, c, tp)
        MLCD.Closures.can_evaluate(c, inp) || throw(ArgumentError(
            "the fixture cannot feed $(nameof(typeof(c))); it needs " *
            "$(join(MLCD.Closures.missing_inputs(c, inp), ", "))"))
        out = MLCD.Closures.evaluate(c, inp)

        cf = get(out, :cloud_fraction, nothing)
        ql = get(out, :ql, nothing)
        # the phase split follows a linear ramp in temperature, which is what an LES that splits its
        # condensate by temperature does; a closure whose ramp has a different shape is then a real
        # structural comparison rather than a restatement of the fixture's own rule
        xl = clamp((Tl - t_ice) / (t_liquid - t_ice), oftype(Tl, 1//20), one(Tl))
        extra = (n__cloud = cf === nothing ? 0.0 : n * cf,
                 mean_ql = ql === nothing ? 0.0 : ql,
                 mean_qi = ql === nothing ? 0.0 : ql * (1 / xl - 1),
                 m2_ql_w = 1.0e-6)
        push!(rows, merge(row, extra); promote = true)
    end
    return rows
end

"""
    retype(df, FT) -> DataFrame

`df` with every floating-point column converted to `FT`, for exercising a precision the generating
arithmetic does not itself produce.
"""
function retype(df, ::Type{FT}) where {FT<:AbstractFloat}
    out = copy(df)
    for c in DataFrames.names(out)
        v = out[!, c]
        eltype(v) <: AbstractFloat && (out[!, c] = FT.(v))
    end
    return out
end

end # module
