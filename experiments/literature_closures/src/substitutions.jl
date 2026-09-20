"""
Every constant the literature closures need that no dataset on disk supplies.

Each entry records what the quantity is, whether it is a parameterisation of real physics or a free
tuning coefficient, which closures cannot run without it, and — once decided — its value and where
that value came from. [`substituted`](@ref) throws for an undecided entry, so a closure reaches a
number only after someone has chosen it.
"""
module Substitutions

export Substitution, KINDS, registry, unresolved, isdecided, substituted, decide!, provenance,
    blocked_closures, report

"""
What kind of quantity a substitution is.

  * `:closure` — a parameterisation of real physics, taking an established form, preferring the form
    the source itself ships. Never fitted.
  * `:free` — a tuning coefficient of the scheme. Fitted, within bounds.
  * `:data` — measurable from the source; the route and the scale it belongs to travel with each row.
  * `:structural` — a discrete choice of form, enumerated as separate variants rather than fitted.
"""
const KINDS = (:closure, :free, :data, :structural)

"""
    Substitution(; key, quantity, kind, blocks, question, value = nothing, origin = "")

One constant, parametric in the type of its `value`. An undecided entry is a `Substitution{Nothing}`,
so [`isdecided`](@ref) is dispatch rather than a test. `blocks` names the closure ids that cannot run
until it is decided.
"""
struct Substitution{V,N}
    key::Symbol
    quantity::String
    kind::Symbol
    blocks::NTuple{N,Symbol}
    question::String
    value::V
    origin::String
    function Substitution(; key, quantity, kind, blocks::NTuple{N,Symbol}, question,
                          value::V = nothing, origin = "") where {V,N}
        kind in KINDS || throw(ArgumentError("kind :$kind is not one of $(KINDS)"))
        if V === Nothing
            isempty(origin) || throw(ArgumentError("substitution :$key has an origin but no value"))
        else
            isempty(origin) && throw(ArgumentError(
                "substitution :$key has a value but no origin; say where it came from"))
        end
        return new{V,N}(Symbol(key), String(quantity), Symbol(kind), blocks, String(question),
                        value, String(origin))
    end
end

isdecided(::Substitution{Nothing}) = false
isdecided(::Substitution) = true

const REGISTRY = Dict{Symbol,Substitution}()

function _register!(s::Substitution)
    haskey(REGISTRY, s.key) && throw(ArgumentError("substitution :$(s.key) is already registered"))
    REGISTRY[s.key] = s
    return s
end

registry() = [REGISTRY[k] for k in sort!(collect(keys(REGISTRY)))]
unresolved() = [s for s in registry() if !isdecided(s)]

"""
    substituted(key::Symbol)

The decided value of `key`, or an error naming the closures it blocks and the question to answer.
"""
function substituted(key::Symbol)
    haskey(REGISTRY, key) || throw(ArgumentError(
        "no substitution registered as :$key; registered keys are $(sort!(collect(keys(REGISTRY))))"))
    s = REGISTRY[key]
    isdecided(s) || throw(ArgumentError(
        "$(s.quantity) (:$key) has not been decided, and no default is substituted. " *
        "It blocks $(isempty(s.blocks) ? "no closure" : join(s.blocks, ", ")). $(s.question)"))
    return s.value
end

"""
    decide!(key::Symbol, value; origin::AbstractString)

Fix `key` to `value`, recording where the value came from. `origin` is required.
"""
function decide!(key::Symbol, value; origin::AbstractString)
    haskey(REGISTRY, key) || throw(ArgumentError("no substitution registered as :$key"))
    isempty(origin) && throw(ArgumentError(
        "deciding :$key needs an origin saying where the value came from"))
    old = REGISTRY[key]
    REGISTRY[key] = Substitution(; key = old.key, quantity = old.quantity, kind = old.kind,
                                 blocks = old.blocks, question = old.question,
                                 value = value, origin = origin)
    return REGISTRY[key]
end

"Closure ids that cannot run because some substitution they need is undecided."
blocked_closures() =
    sort!(unique!(collect(Iterators.flatten(s.blocks for s in unresolved()))))

"Every decided constant and its origin, for a stored table's metadata."
provenance() = Dict{String,String}(
    string(s.key) => "$(repr(s.value)) [$(s.kind)] $(s.origin)" for s in registry() if isdecided(s))

"""
    report(io = stdout) -> Int

Print the undecided substitutions and return how many there are.
"""
function report(io::IO = stdout)
    open_ = unresolved()
    if isempty(open_)
        println(io, "All substitutions decided.")
        return 0
    end
    println(io, "$(length(open_)) undecided substitution(s). Nothing they block will be evaluated.\n")
    for s in open_
        println(io, "  :$(s.key)  [$(s.kind)]  $(s.quantity)")
        println(io, "      blocks: ", isempty(s.blocks) ? "nothing" : join(s.blocks, ", "))
        println(io, "      ", s.question, "\n")
    end
    println(io, "Blocked closures: ", join(blocked_closures(), ", "))
    return length(open_)
end

# ── Decided by the rulings on this experiment ───────────────────────────────────

_register!(Substitution(
    key = :fall_speed, quantity = "hydrometeor terminal fall speed", kind = :closure,
    blocks = (:korolev_field, :field_furtado),
    question = "Which fall-speed form?",
    value = :source_own,
    origin = "each source's own published form: sb3_fall_speed for MOSAiC, Morrison for SOCRATES"))

_register!(Substitution(
    key = :ice_capacitance, quantity = "ice crystal capacitance", kind = :closure,
    blocks = (:field_furtado,),
    question = "Which habit's capacitance?",
    value = :source_own,
    origin = "the capacitance in each source's own particle table"))

_register!(Substitution(
    key = :ice_species_for_tau_p, quantity = "hydrometeors counted as pre-existing ice mass",
    kind = :structural, blocks = (:field_furtado,),
    question = "Which species count toward the ice mass the vapour relaxes onto?",
    value = ((:qi,), (:qi, :qs)),
    origin = "reported as two variants; graupel excluded as negligible"))

_register!(Substitution(
    key = :dissipation_route, quantity = "route by which the dissipation rate is obtained",
    kind = :data, blocks = (:field_furtado,),
    question = "How is the dissipation rate obtained per source?",
    value = (socrates = :published, mosaic = :from_subgrid_closure, swirl_lm = :from_subgrid_closure),
    origin = "published where published, computed from the model's own subgrid closure otherwise; " *
             "each value tagged with its route and filter scale"))

# ── Undecided. Each blocks what it names, and `substituted` throws for all of them ──

_register!(Substitution(
    key = :saturation_formulation, quantity = "saturation vapour pressure formulation",
    kind = :structural,
    blocks = (:sd77, :dg_larson, :dg_naumann, :flux_cb95, :flux_naumann, :korolev_field,
              :field_furtado),
    question = "Clausius-Clapeyron at constant latent heat, which the closure linearisation assumes, " *
               "or each source model's own curve? Running both as a variant pair turns the choice into " *
               "a measured difference."))

_register!(Substitution(
    key = :latent_heats, quantity = "Lv, Ls, T0, e0 for sources that publish none", kind = :closure,
    blocks = (:sd77, :dg_larson, :dg_naumann, :flux_cb95, :flux_naumann, :korolev_field,
              :field_furtado),
    question = "Swirl-LM publishes no latent heat and no vapour-pressure reference, and SOCRATES's " *
               "file carries none. Keep the values the SwirlLM experiment already substitutes and " *
               "record them, or restrict those sources to closures needing no saturation curve?"))

_register!(Substitution(
    key = :exner_reference_pressure, quantity = "p0 in the Exner function", kind = :closure,
    blocks = (:sd77, :dg_larson, :dg_naumann, :flux_cb95, :flux_naumann),
    question = "1e5 Pa everywhere, or each model's own reference where it publishes one? " *
               "MOSAiC publishes p_ref; SOCRATES's Ps is a surface pressure, not a reference."))

_register!(Substitution(
    key = :beta_convention, quantity = "the dqsat/dT appearing in a_L and sigma_s", kind = :structural,
    blocks = (:sd77, :dg_larson, :dg_naumann, :flux_cb95, :flux_naumann),
    question = "The closure papers' mixing-ratio form Lv*qsat/(Rv*T^2), or the exact derivative? " *
               "They differ by about 1 percent near the surface. The core currently uses the papers'."))

_register!(Substitution(
    key = :socrates_skewness_surrogate, quantity = "saturation-deficit skewness on SOCRATES",
    kind = :structural, blocks = (:dg_larson, :dg_naumann),
    question = "SOCRATES carries no third moment of qt, thetal or s, only W3. Mark the double " *
               "Gaussians unevaluable there, or evaluate under a tagged surrogate Sk_s = k*WSKEW " *
               "whose k is recorded as substituted rather than as closure error?"))

_register!(Substitution(
    key = :socrates_moment_convention, quantity = "resolved versus total moments on SOCRATES",
    kind = :structural, blocks = (:sd77, :dg_larson, :dg_naumann, :adg1),
    question = "SOCRATES's fluxes are totals while W2 and DISSIP are resolved, with SGS parts " *
               "reported separately. Resolved-only throughout, or total throughout?"))

_register!(Substitution(
    key = :cloud_fraction_truth, quantity = "the definition of cloud fraction used as truth",
    kind = :structural, blocks = (:sd77, :dg_larson, :dg_naumann, :adg1),
    question = "Three sources define a cloudy sample three ways. Each model's own, making truth " *
               "self-consistent per source, or one imposed threshold, making skill comparable across " *
               "sources? Storing both as two targets would report the spread as a truth-uncertainty band."))

_register!(Substitution(
    key = :b_i_star, quantity = "Korolev and Mazin's b_i* in the threshold updraught", kind = :closure,
    blocks = (:korolev_field,),
    question = "No dataset states it. Derive it per source from that model's own transport " *
               "coefficients, which makes it as-published per source but different between sources, " *
               "or quote one tabulated value at a reference temperature and pressure? And which " *
               "habit sits inside it? The form itself still needs reading out of the paper."))

_register!(Substitution(
    key = :ice_radius_moment, quantity = "which moment of the ice distribution r_i is", kind = :closure,
    blocks = (:korolev_field, :field_furtado),
    question = "Number-weighted mean, the capacitance-weighted first moment the derivation wants, or " *
               "effective radius? The three differ by a factor of order two."))

_register!(Substitution(
    key = :C0, quantity = "Lagrangian structure-function constant in tau_d", kind = :free,
    blocks = (:field_furtado,),
    question = "Literature puts it near 3 to 7. Fix it, or fit it within those bounds?"))

_register!(Substitution(
    key = :gamma_tau_d, quantity = "the tuning coefficient in tau_d", kind = :free,
    blocks = (:field_furtado,),
    question = "Fix at the published value or fit it? The source paper fits it."))

_register!(Substitution(
    key = :homogenisation_environment, quantity = "tau_E and s_E for the homogenising variant",
    kind = :structural, blocks = (:field_furtado_hom,),
    question = "Neither is in any dataset. Run only the non-homogenising variant, or supply them? " *
               "Taking s_E from the row's own mean ice supersaturation is circular and would have to " *
               "be flagged as such."))

_register!(Substitution(
    key = :activated_fraction_truth, quantity = "the truth for the activated fraction",
    kind = :structural, blocks = (:korolev_field,),
    question = "P(w > u_z*) is computable from the row's own w distribution, but compared against " *
               "what? The liquid-bearing fraction of a mixed-phase box, which MOSAiC can supply and " *
               "SwirlLM cannot, or something else?"))

end # module
