"""
Swirl-LM's saturation thermodynamics, as this experiment uses it.

Swirl-LM states its dry-air gas constant and heat capacities, which `swirl_lm_constants` reads from the
model. It states no latent heat and no saturation-vapour-pressure reference, so a saturation curve
needs more than the dataset supplies; [`SUBSTITUTED`](@ref) holds what comes from elsewhere and the
provenance travels into every artifact.

Saturation is integrated Clausius-Clapeyron at constant latent heat, which is the approximation the
closure linearisation itself assumes.

This duplicates `experiments/SwirlLMCloudBench/proof_of_concept/src/diagnose.jl`. It belongs in the
source adapter package instead, so that every experiment on this dataset reads one definition of its
constants; that move is recorded in the plan rather than done here, because it changes a package two
other experiments depend on.
"""
module Thermodynamics

using MLCondensateDistributions: MLCondensateDistributions as MLCD
using MLCondensateDistributionsSwirlLMCloudBench: MLCondensateDistributionsSwirlLMCloudBench as SL

export SwirlLMThermo, provider, constants, SUBSTITUTED, provenance, deficit_only

const CI = MLCD.ClosureInputs

"""
Constants Swirl-LM does not state, in SI units: the latent heats of vaporisation and sublimation, the
triple-point temperature and the saturation vapour pressure there, and the Exner reference pressure.

Standard reference values, so a cloud fraction computed with them is not a quantity the simulation
itself produced.
"""
const SUBSTITUTED = (Lv = 2.501e6, Ls = 2.834e6, T0 = 273.16, e0 = 611.657, p0 = 1.0e5)

"Swirl-LM's own constants where the model states them, [`SUBSTITUTED`](@ref) where it does not."
constants() = merge(SL.swirl_lm_constants(), SUBSTITUTED)

struct SwirlLMThermo{C <: NamedTuple} <: CI.AbstractThermodynamics
    c::C
end

SwirlLMThermo() = SwirlLMThermo(constants())

"The provider every feature group and closure in this experiment is evaluated through."
provider() = SwirlLMThermo()

CI.exner(t::SwirlLMThermo, p) = (p / t.c.p0)^(t.c.Rd / t.c.cp)
CI.liquid_temperature(t::SwirlLMThermo, thetali, p) = thetali * CI.exner(t, p)
CI.lv_over_cp(t::SwirlLMThermo) = t.c.Lv / t.c.cp

_esat(t::SwirlLMThermo, L, T) = t.c.e0 * exp(-L / t.c.Rv * (1 / T - 1 / t.c.T0))

function _qsat(t::SwirlLMThermo, L, T, p)
    eps = t.c.Rd / t.c.Rv
    e = _esat(t, L, T)
    return eps * e / (p - (1 - eps) * e)
end

CI.qsat_liquid(t::SwirlLMThermo, T, p) = _qsat(t, t.c.Lv, T, p)
CI.qsat_ice(t::SwirlLMThermo, T, p) = _qsat(t, t.c.Ls, T, p)
CI.beta_liquid(t::SwirlLMThermo, T, p) = t.c.Lv * CI.qsat_liquid(t, T, p) / (t.c.Rv * T^2)
CI.eta_liquid_ice(t::SwirlLMThermo, T) = exp((t.c.Ls - t.c.Lv) / t.c.Rv * (1 / T - 1 / t.c.T0))
CI.squires_a0(t::SwirlLMThermo, T, p) = MLCD.Closures.squires_coefficient(
    g = t.c.g, Lv = t.c.Lv, cp = t.c.cp, Rv = t.c.Rv, Rd = t.c.Rd, T = T)

CI.constant_provenance(t::SwirlLMThermo) = provenance(t.c)

"Which constants came from the model and which were substituted, for the artifact to record."
provenance(c = constants()) = Dict{String,String}(
    "thermo_from_model" => "Rd=$(c.Rd) Rv=$(c.Rv) cp=$(c.cp) (SwirlLMCloudBench SWIRL_LM_CONSTANTS)",
    "thermo_substituted" =>
        join(("$k=$(getfield(SUBSTITUTED, k))" for k in keys(SUBSTITUTED)), " "),
)

"""
    deficit_only(tp, qt, thetali, p)

Saturation deficit at one grid point, shaped for broadcasting over a slab. Deriving `s` per grid point
before the reduction is what makes its moments single-field moments the engine can produce directly.
"""
function deficit_only(tp::CI.AbstractThermodynamics, qt, thetali, p)
    Tl = CI.liquid_temperature(tp, thetali, p)
    s, _ = MLCD.Closures.saturation_deficit(qt, CI.qsat_liquid(tp, Tl, p),
                                            CI.beta_liquid(tp, Tl, p), CI.lv_over_cp(tp))
    return s
end

end # module
