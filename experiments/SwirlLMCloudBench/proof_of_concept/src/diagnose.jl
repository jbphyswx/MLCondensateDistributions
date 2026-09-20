"""
This experiment's thermodynamics, and the closures it plots.

Swirl-LM states its dry-air gas constant, heat capacities and molar masses, which `swirl_lm_constants`
reads from the model. It states no latent heat and no saturation-vapour-pressure reference, so a
saturation curve needs more than the model supplies; [`SUBSTITUTED`](@ref) holds what comes from
elsewhere and [`thermo_provenance`](@ref) writes that into every stored table.

Rows reach the closures through `MLCondensateDistributions.ClosureInputs`, which owns that mapping.
"""
module Diagnose

using DataFrames: DataFrames
using MLCondensateDistributionsSwirlLMCloudBench: MLCondensateDistributionsSwirlLMCloudBench as SL
using MLCondensateDistributions: MLCondensateDistributions as MLCD


export SwirlLMThermo, provider, constants, SUBSTITUTED, thermo_provenance, deficit_only
export add_closure_predictions!, CLOSURES, CLOSURE_LABELS

# ── Thermodynamics ──────────────────────────────────────────────────────────────

"""
Constants Swirl-LM does not state, in SI units: the latent heats of vaporisation and sublimation, the
triple-point temperature and the saturation vapour pressure there, and the Exner reference pressure.

These are standard reference values, so a cloud fraction computed with them is not a quantity the
simulation itself produced.
"""
const SUBSTITUTED = (Lv = 2.501e6, Ls = 2.834e6, T0 = 273.16, e0 = 611.657, p0 = 1.0e5)

"""
    constants() -> NamedTuple

Swirl-LM's own constants where the model states them, [`SUBSTITUTED`](@ref) where it does not.
"""
constants() = merge(SL.swirl_lm_constants(), SUBSTITUTED)

"""
    SwirlLMThermo(c = constants())

Saturation thermodynamics for this dataset, as integrated Clausius-Clapeyron at constant latent heat —
the approximation the closure linearisation itself assumes.
"""
struct SwirlLMThermo{C<:NamedTuple} <: MLCD.ClosureInputs.AbstractThermodynamics
    c::C
end

SwirlLMThermo() = SwirlLMThermo(constants())

"The provider this experiment evaluates every closure through."
provider() = SwirlLMThermo()

MLCD.ClosureInputs.exner(t::SwirlLMThermo, p) = (p / t.c.p0)^(t.c.Rd / t.c.cp)
MLCD.ClosureInputs.liquid_temperature(t::SwirlLMThermo, thetali, p) = thetali * MLCD.ClosureInputs.exner(t, p)
MLCD.ClosureInputs.lv_over_cp(t::SwirlLMThermo) = t.c.Lv / t.c.cp

_esat(t::SwirlLMThermo, L, T) = t.c.e0 * exp(-L / t.c.Rv * (1 / T - 1 / t.c.T0))

function _qsat(t::SwirlLMThermo, L, T, p)
    eps = t.c.Rd / t.c.Rv
    e = _esat(t, L, T)
    return eps * e / (p - (1 - eps) * e)
end

MLCD.ClosureInputs.qsat_liquid(t::SwirlLMThermo, T, p) = _qsat(t, t.c.Lv, T, p)
MLCD.ClosureInputs.qsat_ice(t::SwirlLMThermo, T, p) = _qsat(t, t.c.Ls, T, p)
MLCD.ClosureInputs.beta_liquid(t::SwirlLMThermo, T, p) = t.c.Lv * MLCD.ClosureInputs.qsat_liquid(t, T, p) / (t.c.Rv * T^2)
MLCD.ClosureInputs.eta_liquid_ice(t::SwirlLMThermo, T) = exp((t.c.Ls - t.c.Lv) / t.c.Rv * (1 / T - 1 / t.c.T0))
MLCD.ClosureInputs.squires_a0(t::SwirlLMThermo, T, p) = MLCD.Closures.squires_coefficient(
    g = t.c.g, Lv = t.c.Lv, cp = t.c.cp, Rv = t.c.Rv, Rd = t.c.Rd, T = T)

"Which thermodynamic constants came from the model and which were substituted."
MLCD.ClosureInputs.constant_provenance(t::SwirlLMThermo) = thermo_provenance(t.c)

thermo_provenance(c) = Dict{String,String}(
    "thermo_from_model" => "Rd=$(c.Rd) Rv=$(c.Rv) cp=$(c.cp) (SwirlLMCloudBench SWIRL_LM_CONSTANTS)",
    "thermo_substituted" =>
        join(("$k=$(getfield(SUBSTITUTED, k))" for k in keys(SUBSTITUTED)), " "),
)

"""
    deficit_only(tp, qt, thetali, p)

Saturation deficit at one grid point, shaped for broadcasting over a slab:
`deficit_only.(Ref(tp), qt, thetali, p)`. Deriving `s` per grid point before reduction is what makes
its third moment a single-field moment.
"""
function deficit_only(tp::MLCD.ClosureInputs.AbstractThermodynamics, qt, thetali, p)
    Tl = MLCD.ClosureInputs.liquid_temperature(tp, thetali, p)
    s, _ = MLCD.Closures.saturation_deficit(qt, MLCD.ClosureInputs.qsat_liquid(tp, Tl, p), MLCD.ClosureInputs.beta_liquid(tp, Tl, p),
                                 MLCD.ClosureInputs.lv_over_cp(tp))
    return s
end

# ── The closures this experiment plots ──────────────────────────────────────────

"""
The closures this experiment plots, each under the column prefix its predictions get.

Kept to three because the scatter and one-to-one figures put them on screen together, and the palette
clears its separation floors for three series with every pair in play.
"""
const CLOSURES = (sd77 = MLCD.Closures.SommeriaDeardorff(),
                  dg_larson = MLCD.Closures.Larson2001(),
                  dg_naumann = MLCD.Closures.Naumann2013())

"Human-readable name for each closure, for legends and titles."
const CLOSURE_LABELS = (sd77 = "Sommeria–Deardorff",
                        dg_larson = "Double Gaussian (Larson)",
                        dg_naumann = "Double Gaussian (Naumann)")

"""
    add_closure_predictions!(df, tp = provider(); set = :all) -> DataFrame

Add `Q1`, `sigma_s`, `skewness_s` and, per closure, its predicted cloud fraction and condensate.

A row a closure cannot evaluate keeps `NaN` for that closure, so one unusable row does not remove a
whole column.
"""
function add_closure_predictions!(df::DataFrames.DataFrame,
                                  tp::MLCD.ClosureInputs.AbstractThermodynamics = provider(); set::Symbol = :all)
    n = DataFrames.nrow(df)
    coords = (Q1 = fill(NaN, n), sigma_s = fill(NaN, n), skewness_s = fill(NaN, n))
    preds = Dict{Symbol,Vector{Float64}}()
    for name in keys(CLOSURES)
        preds[Symbol(name, :_cloud_fraction)] = fill(NaN, n)
        preds[Symbol(name, :_ql)] = fill(NaN, n)
    end

    for (i, row) in enumerate(DataFrames.eachrow(df))
        coord = MLCD.ClosureInputs.saturation_coordinate(row, tp; set = set)
        isfinite(coord.sigma_s) && coord.sigma_s > 0 || continue
        coords.Q1[i] = coord.Q1
        coords.sigma_s[i] = coord.sigma_s
        coords.skewness_s[i] = get(coord, :skewness_s, NaN)
        for (name, closure) in pairs(CLOSURES)
            inp = MLCD.ClosureInputs.closure_inputs(row, closure, tp; set = set)
            MLCD.Closures.can_evaluate(closure, inp) || continue
            out = try
                MLCD.Closures.evaluate(closure, inp)
            catch e
                e isa ArgumentError || rethrow()
                continue
            end
            preds[Symbol(name, :_cloud_fraction)][i] = out.cloud_fraction
            preds[Symbol(name, :_ql)][i] = out.ql
        end
    end

    for (k, v) in pairs(coords)
        df[!, k] = v
    end
    for (k, v) in preds
        df[!, k] = v
    end
    return df
end

end # module
