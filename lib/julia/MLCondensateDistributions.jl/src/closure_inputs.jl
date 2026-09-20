"""
The seam between a stored row and a closure's inputs.

A row holds sufficient statistics under `Schema`'s column grammar; a closure reads the coordinates its
paper is written in. This module maps one onto the other, and is the only place the two vocabularies
meet.

It holds no thermodynamic constant and evaluates no saturation curve. Everything of that kind arrives
through a provider the caller implements, so the constants belong to whichever model produced the
fields. An input this module cannot build is **absent** from its result rather than substituted, which
leaves `Closures.can_evaluate` as the honest gate.
"""
module ClosureInputs

using ..Closures: Closures, AbstractClosure
using ..Quantities: Quantities
using ..Schema: Schema

export AbstractThermodynamics, AbstractIceRelaxation, AbstractTurbulenceScales
export exner, liquid_temperature, qsat_liquid, qsat_ice, beta_liquid, lv_over_cp, eta_liquid_ice,
    squires_a0, constant_provenance
export phase_relaxation_time, relaxation_provenance, dissipation_rate
export saturation_coordinate, closure_inputs, resolve_input, input_report

# ── Provider contracts ──────────────────────────────────────────────────────────

"""
Moist thermodynamics of the model that produced a source's fields.

A source package implements these; this module calls them and stores none of their constants.
"""
abstract type AbstractThermodynamics end

"Exner function at pressure `p`."
exner(tp::AbstractThermodynamics, p) = throw(MethodError(exner, (tp, p)))
"Liquid water temperature from the liquid-ice potential temperature."
liquid_temperature(tp::AbstractThermodynamics, thetali, p) =
    throw(MethodError(liquid_temperature, (tp, thetali, p)))
"Saturation specific humidity over liquid."
qsat_liquid(tp::AbstractThermodynamics, T, p) = throw(MethodError(qsat_liquid, (tp, T, p)))
"Saturation specific humidity over ice."
qsat_ice(tp::AbstractThermodynamics, T, p) = throw(MethodError(qsat_ice, (tp, T, p)))
"The temperature derivative of the saturation humidity that the closure linearisation uses."
beta_liquid(tp::AbstractThermodynamics, T, p) = throw(MethodError(beta_liquid, (tp, T, p)))
"Latent heat of vaporisation over the specific heat at constant pressure."
lv_over_cp(tp::AbstractThermodynamics) = throw(MethodError(lv_over_cp, (tp,)))
"Ratio of the saturation vapour pressures over liquid and over ice."
eta_liquid_ice(tp::AbstractThermodynamics, T) = throw(MethodError(eta_liquid_ice, (tp, T)))
"The coefficient multiplying vertical velocity in the supersaturation budget."
squires_a0(tp::AbstractThermodynamics, T, p) = throw(MethodError(squires_a0, (tp, T, p)))
"Which constants came from the model and which were substituted."
constant_provenance(tp::AbstractThermodynamics) = throw(MethodError(constant_provenance, (tp,)))

"""
The phase relaxation time of a source's own ice population.

Implemented against that model's particle table, so the fall speed, capacitance and size distribution
are the ones the simulation ran with.
"""
abstract type AbstractIceRelaxation end

"""
    phase_relaxation_time(p::AbstractIceRelaxation, row; set = :all, species = (:qi,))

Time over which vapour relaxes onto the pre-existing ice in `row`. `species` names the hydrometeors
counted as that ice, which differs between the schemes and is reported as separate variants.
"""
phase_relaxation_time(p::AbstractIceRelaxation, row; set::Symbol = :all, species = (:qi,)) =
    throw(MethodError(phase_relaxation_time, (p, row)))
"Which constants the relaxation time was built from."
relaxation_provenance(p::AbstractIceRelaxation) = throw(MethodError(relaxation_provenance, (p,)))

"""
Turbulence scales a source can report.

`dissipation_rate` returns its value together with the route it came by and the filter scale it
belongs to, because a resolved-scale and a subgrid dissipation are different quantities and neither is
comparable across sources without its scale.
"""
abstract type AbstractTurbulenceScales end

"""
    dissipation_rate(t::AbstractTurbulenceScales, row; set = :all)
        -> (; value, route, filter_scale)
"""
dissipation_rate(t::AbstractTurbulenceScales, row; set::Symbol = :all) =
    throw(MethodError(dissipation_rate, (t, row)))

# ── Reading a row ───────────────────────────────────────────────────────────────

_has(row, col::Symbol) = haskey(row, col)

"The stored value of `q` for `set`, or `nothing` when the row does not carry that column."
function _maybe(row, q::Quantities.AbstractQuantity, set::Symbol)
    col = Schema.column_name(q, set)
    return _has(row, col) ? row[col] : nothing
end

_moment(row, set::Symbol, fields::Symbol...) = _maybe(row, Quantities.Moment(fields...), set)
_mean(row, set::Symbol, f::Symbol) = _maybe(row, Quantities.Mean(f), set)

# ── The saturation-deficit coordinate ───────────────────────────────────────────

"""
    saturation_coordinate(row, tp; set = :all, skewness_from = :s, pressure = :mean_p)

The coordinate the warm closures are written in:
`(; sbar, sigma_s, skewness_s, Q1, a_L, beta, exner, from)`.

`sigma_s` is built from this row's own `m2_qt_qt`, `m2_qt_thetali` and `m2_thetali_thetali`, so the
deficit and its spread cannot drift apart.

`skewness_from = :s` reads the reduced `m3_s_s_s`; `:none` omits `skewness_s` from the result, which is
what makes a source lacking that moment report as unevaluable instead of being given a surrogate.
"""
function saturation_coordinate(row, tp::AbstractThermodynamics; set::Symbol = :all,
                               skewness_from::Symbol = :s, pressure::Symbol = :mean_p)
    skewness_from in (:s, :none) ||
        throw(ArgumentError("skewness_from must be :s or :none, got :$skewness_from"))
    _has(row, pressure) || throw(ArgumentError(
        "the row carries no :$pressure, so no thermodynamic quantity can be placed"))
    p = row[pressure]

    mean_thetali = _mean(row, set, :thetali)
    mean_qt = _mean(row, set, :qt)
    (mean_thetali === nothing || mean_qt === nothing) && throw(ArgumentError(
        "the saturation coordinate needs mean_thetali and mean_qt for set :$set"))

    ex = exner(tp, p)
    Tl = liquid_temperature(tp, mean_thetali, p)
    beta = beta_liquid(tp, Tl, p)
    sbar, a_L = Closures.saturation_deficit(mean_qt, qsat_liquid(tp, Tl, p), beta, lv_over_cp(tp))

    m_qq = _moment(row, set, :qt, :qt)
    m_qt = _moment(row, set, :qt, :thetali)
    m_tt = _moment(row, set, :thetali, :thetali)
    (m_qq === nothing || m_qt === nothing || m_tt === nothing) && throw(ArgumentError(
        "the spread of the saturation deficit needs m2_qt_qt, m2_qt_thetali and m2_thetali_thetali " *
        "for set :$set"))
    sigma_s = Closures.sigma_saturation_deficit(a_L, beta, ex, m_qq, m_qt, m_tt)

    base = (; sbar, sigma_s, a_L, beta, exner = ex,
            Q1 = sigma_s > 0 ? sbar / sigma_s : NaN,
            from = (; skewness = skewness_from, pressure))
    skewness_from === :none && return base
    m3 = _moment(row, set, :s, :s, :s)
    m2 = _moment(row, set, :s, :s)
    (m3 === nothing || m2 === nothing) && return base
    sk = m2 > 0 ? m3 / m2^(3 // 2) : zero(m3)
    return merge(base, (; skewness_s = sk))
end

# ── One route per input ─────────────────────────────────────────────────────────

"""
    resolve_input(::Val{name}, row, tp, coord, opts) -> Union{Nothing,Any}

The single route by which `name` is obtained from the row and the providers. `nothing` means that
route cannot supply it; [`closure_inputs`](@ref) then looks in `opts.extra`, so a caller fills gaps
without overriding anything the data already answers.
"""
resolve_input(::Val{name}, _row, _tp, _coord, _opts) where {name} = nothing

for f in (:sbar, :sigma_s, :skewness_s, :Q1)
    @eval resolve_input(::Val{$(QuoteNode(f))}, _row, _tp, coord, _opts) =
        coord === nothing ? nothing : get(coord, $(QuoteNode(f)), nothing)
end

resolve_input(::Val{:mean_ta}, row, _tp, _coord, opts) = _mean(row, opts.set, :ta)

resolve_input(::Val{:cloud_fraction}, row, _tp, _coord, opts) =
    _has(row, Schema.column_name(Quantities.SampleCount(), opts.cloud_set)) &&
    _has(row, Schema.column_name(Quantities.SampleCount(), :all)) ?
        Schema.sample_fraction(row, opts.cloud_set) : nothing

for (name, fields) in ((:m2_w_w, (:w, :w)), (:m3_w_w_w, (:w, :w, :w)),
                       (:m2_thetali_thetali, (:thetali, :thetali)), (:m2_qt_qt, (:qt, :qt)),
                       (:m2_thetali_w, (:thetali, :w)), (:m2_qt_w, (:qt, :w)))
    @eval resolve_input(::Val{$(QuoteNode(name))}, row, _tp, _coord, opts) =
        _moment(row, opts.set, $(fields)...)
end

resolve_input(::Val{:w}, row, _tp, _coord, opts) = _mean(row, opts.set, :w)

function resolve_input(::Val{:sigma_w}, row, _tp, _coord, opts)
    v = _moment(row, opts.set, :w, :w)
    return v === nothing ? nothing : sqrt(max(v, zero(v)))
end

"""
`⟨w's'⟩`, by one of two named definitions: the reduced covariance of the derived deficit, or the same
quantity linearised in `qt` and `thetali`. Which one was used travels in `coord.from`.
"""
function resolve_input(::Val{:flux_ws}, row, tp, coord, opts)
    if opts.flux_ws_from === :s
        return _moment(row, opts.set, :s, :w)
    end
    coord === nothing && return nothing
    qw = _moment(row, opts.set, :qt, :w)
    tw = _moment(row, opts.set, :thetali, :w)
    (qw === nothing || tw === nothing) && return nothing
    return coord.a_L * (qw - coord.beta * coord.exner * tw)
end

function resolve_input(::Val{:a0}, row, tp, coord, opts)
    T = _mean(row, opts.set, :ta)
    (T === nothing || !_has(row, opts.pressure)) && return nothing
    return squires_a0(tp, T, row[opts.pressure])
end

function resolve_input(::Val{:eta}, row, tp, coord, opts)
    T = _mean(row, opts.set, :ta)
    return T === nothing ? nothing : eta_liquid_ice(tp, T)
end

function resolve_input(::Val{:s_iw}, row, tp, coord, opts)
    T = _mean(row, opts.set, :ta)
    return T === nothing ? nothing : eta_liquid_ice(tp, T) - 1
end

function resolve_input(::Val{:qsi}, row, tp, coord, opts)
    stored = _mean(row, opts.set, :qsi)
    stored === nothing || return stored
    T = _mean(row, opts.set, :ta)
    (T === nothing || !_has(row, opts.pressure)) && return nothing
    return qsat_ice(tp, T, row[opts.pressure])
end

resolve_input(::Val{:ni}, row, tp, coord, opts) = _mean(row, opts.set, :ni)

function resolve_input(::Val{:tau_p}, row, tp, coord, opts)
    opts.ice === nothing && return nothing
    return phase_relaxation_time(opts.ice, row; set = opts.set, species = opts.ice_species)
end

function resolve_input(::Val{:tau_d}, row, tp, coord, opts)
    opts.turbulence === nothing && return nothing
    sw = resolve_input(Val(:sigma_w), row, tp, coord, opts)
    (sw === nothing || !haskey(opts.extra, :C0)) && return nothing
    eps = dissipation_rate(opts.turbulence, row; set = opts.set)
    return Closures.lagrangian_decorrelation_time(; sigma_w = sw, dissipation = eps.value,
                                                  C0 = opts.extra[:C0],
                                                  gamma = get(opts.extra, :gamma_tau_d, 1.0))
end

# ── Assembling a closure's inputs ───────────────────────────────────────────────

_opts(; set, cloud_set, flux_ws_from, pressure, ice, turbulence, ice_species, extra) =
    (; set, cloud_set, flux_ws_from, pressure, ice, turbulence, ice_species, extra)

_needs_coordinate(names) = any(n -> n in (:sbar, :sigma_s, :skewness_s, :Q1, :flux_ws), names)

"""
    closure_inputs(row, c::AbstractClosure, tp; kwargs...) -> NamedTuple

Exactly the subset of `Closures.required_inputs(c)` that `row`, `tp`, the providers and `extra` can
supply between them. A key none of them can build is absent, so `Closures.can_evaluate(c, result)`
decides whether the closure runs and `Closures.evaluate` throws naming what is missing.
"""
function closure_inputs(row, c::AbstractClosure, tp::AbstractThermodynamics;
                        set::Symbol = :all, cloud_set::Symbol = :cloud,
                        flux_ws_from::Symbol = :s, pressure::Symbol = :mean_p,
                        ice = nothing, turbulence = nothing, ice_species = (:qi,),
                        extra::NamedTuple = NamedTuple())
    opts = _opts(; set, cloud_set, flux_ws_from, pressure, ice, turbulence, ice_species, extra)
    names = Closures.required_inputs(c)
    coord = _needs_coordinate(names) ?
        saturation_coordinate(row, tp; set, pressure,
                              skewness_from = :skewness_s in names ? :s : :none) : nothing

    pairs_ = Pair{Symbol,Any}[]
    for n in names
        v = resolve_input(Val(n), row, tp, coord, opts)
        v === nothing && haskey(extra, n) && (v = extra[n])
        v === nothing || push!(pairs_, n => v)
    end
    return NamedTuple(pairs_)
end

"""
    input_report(row, c::AbstractClosure, tp; kwargs...)
        -> Vector{@NamedTuple{input::Symbol, resolved::Bool, value::Any}}

Per declared input of `c`, whether this row can supply it and what it came to. Run with no providers
and an empty `extra`, this is the list of what a source would still have to be told.
"""
function input_report(row, c::AbstractClosure, tp::AbstractThermodynamics; kwargs...)
    got = closure_inputs(row, c, tp; kwargs...)
    return [(input = n, resolved = haskey(got, n), value = get(got, n, nothing))
            for n in Closures.required_inputs(c)]
end

end # module
