"""
How far a closure's skill moves when its own constants move.

This is the measurable form of the experiment's central question. A closure whose answer barely changes
when a constant moves 20% had the right idea, and its error is structural; one whose answer is
overhauled by that same move was only ever reporting its tuning. Both are recorded next to the constant
that produced them, so neither reading has to be taken on trust.

A profile over a constant's whole published domain answers a different question: whether the fitted
value was pinned down at all. A minimum that stays flat across half the domain names a constant the
data cannot constrain, which is not the same finding as a closure that is wrong.

Constants are probed multiplicatively, in the type the closure holds them in, and a probe the closure's
own constructor refuses is recorded as refused rather than clamped back into range.
"""
module Sensitivity

using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using ..Calibrate: Calibrate

export DELTAS, STATUSES, skill_of, profile_of, sensitivity_rows,
       max_abs_dskill, max_abs_elasticity, max_width_fraction, underdetermined

"Relative moves applied to each constant. The +/-20% pair is the headline."
const DELTAS = (-0.2, -0.1, 0.1, 0.2)

"""
Why a probe has or has no skill.

  * `:ok` — the perturbed closure ran
  * `:rejected` — the closure's own constructor refused the perturbed value
  * `:no_scale` — the constant is zero, so it has no multiplicative neighbourhood
  * `:no_sample` — no row could be evaluated at the perturbed value
"""
const STATUSES = (:ok, :rejected, :no_scale, :no_sample)

"""
    skill_of(c, rows, target, tp, truth; scale, ...) -> (skill, n_used)

One minus the share of the observed variance `c` leaves unexplained: one is exact, zero is no better
than predicting the observed mean, and negative is worse than that.
"""
function skill_of(c::MLCD.Closures.AbstractClosure, rows, target::Symbol,
                  tp::MLCD.ClosureInputs.AbstractThermodynamics, truth;
                  scale::Real = true, set::Symbol = :all, cloud_set::Symbol = :cloud,
                  extra::NamedTuple = NamedTuple(), ice = nothing, turbulence = nothing)
    return _skill(c, rows, target, tp, truth, (; scale, set, cloud_set, extra, ice, turbulence))
end

function _skill(c, rows, target, tp, truth, kw)
    l, n = Calibrate.loss_on(c, rows, target, tp, truth; kw...)
    return (1 - l, n)
end

"`c` with its `i`-th flat constant set to `w`, or `nothing` when its constructor refuses that value."
function _rebuild_at(c::MLCD.Closures.AbstractClosure, i::Int, w)
    theta = MLCD.Closures.parameter_values(c)
    try
        return MLCD.Closures.rebuild(c, ntuple(k -> k == i ? w : theta[k], length(theta)))
    catch e
        e isa Union{ArgumentError,DimensionMismatch} || rethrow()
        return nothing
    end
end

"""
    _probe(c, i, delta) -> (closure_or_nothing, value, status)

`c` with its `i`-th flat constant scaled by `1 + delta`, in that constant's own type.
"""
function _probe(c::MLCD.Closures.AbstractClosure, i::Int, delta::Real)
    v = MLCD.Closures.parameter_values(c)[i]
    iszero(v) && return (nothing, v, :no_scale)
    w = v * (one(v) + oftype(v, delta))
    cand = _rebuild_at(c, i, w)
    return (cand, w, cand === nothing ? :rejected : :ok)
end

# a bound spanning orders of magnitude is scanned logarithmically, so the grid resolves its small end
_islog(lo, hi) = lo > 0 && hi / lo >= 100

_grid(lo, hi, n::Int) = _islog(lo, hi) ? exp.(range(log(lo), log(hi); length = n)) :
                        collect(range(lo, hi; length = n))

"The accepted range as a share of the bound, measured in the same spacing the bound was scanned in."
_width_fraction(lo, hi, plo, phi) = _islog(lo, hi) ?
                                    (log(phi) - log(plo)) / (log(hi) - log(lo)) :
                                    (phi - plo) / (hi - lo)

"""
    profile_of(c, i, rows, target, tp, truth; npoints, rise, ...) -> NamedTuple

Scan the `i`-th flat constant across its own published bounds and report the range of values that
explain the rows to within `rise` of the observed variance.

Returns `(; profile_lo, profile_hi, width_fraction, identifiable, loss_min)`. `width_fraction` is that
range as a share of the bound width, so `1` means the data says nothing about this constant.
"""
function profile_of(c::MLCD.Closures.AbstractClosure, i::Int, rows, target::Symbol,
                    tp::MLCD.ClosureInputs.AbstractThermodynamics, truth;
                    npoints::Int = 41, rise = 1//100, scale::Real = true,
                    set::Symbol = :all, cloud_set::Symbol = :cloud,
                    extra::NamedTuple = NamedTuple(), ice = nothing, turbulence = nothing)
    theta = MLCD.Closures.parameter_values(c)
    lo, hi = MLCD.Closures.parameter_bounds_flat(c)[i]
    kw = (; scale, set, cloud_set, extra, ice, turbulence)

    vals = [oftype(theta[i], g) for g in _grid(lo, hi, npoints)]
    probed = [(w, _rebuild_at(c, i, w)) for w in vals]
    scored = [(w, Calibrate.loss_on(cc, rows, target, tp, truth; kw...))
              for (w, cc) in probed if cc !== nothing]
    usable = [(w, first(r)) for (w, r) in scored if last(r) > 0 && isfinite(first(r))]

    isempty(usable) && return (; profile_lo = missing, profile_hi = missing,
                               width_fraction = missing, identifiable = missing,
                               loss_min = missing)
    lmin = minimum(last, usable)
    keep = [w for (w, l) in usable if l <= lmin + rise]
    plo, phi = minimum(keep), maximum(keep)
    frac = _width_fraction(lo, hi, plo, phi)
    return (; profile_lo = plo, profile_hi = phi, width_fraction = frac,
            identifiable = frac <= 1//2, loss_min = lmin)
end

"""
    sensitivity_rows(c, rows, target, tp, truth; kwargs...) -> DataFrame

One row per (constant, delta): the skill at the perturbed constant, how far it moved, and the profile
of that constant over its whole domain.

A closure with no free constant yields a table with no rows, which is the honest statement that there
is nothing to perturb. Read any table through [`max_abs_dskill`](@ref),
[`max_abs_elasticity`](@ref) and [`max_width_fraction`](@ref) rather than by column, since those take
the closure and so can tell "no constants" apart from "not measured".
"""
function sensitivity_rows(c::MLCD.Closures.AbstractClosure, rows, target::Symbol,
                          tp::MLCD.ClosureInputs.AbstractThermodynamics, truth;
                          closure_id::Symbol = nameof(typeof(c)), mode::Symbol = :published,
                          variant::Symbol = :base, source::AbstractString = "",
                          deltas = DELTAS, npoints::Int = 41, rise = 1//100,
                          set::Symbol = :all, cloud_set::Symbol = :cloud,
                          extra::NamedTuple = NamedTuple(), ice = nothing, turbulence = nothing)
    names = MLCD.Closures.parameter_names(c)
    isempty(names) && return DataFrames.DataFrame()
    theta = MLCD.Closures.parameter_values(c)
    bounds = MLCD.Closures.parameter_bounds_flat(c)
    scale = Calibrate.observed_scale(rows, target, truth; cloud_set = cloud_set)
    scale === nothing && throw(ArgumentError(
        "$(target) does not vary over these rows, so a change in the share of its variance explained " *
        "is not defined; score a target that varies"))
    kw = (; scale, set, cloud_set, extra, ice, turbulence)
    base, nbase = _skill(c, rows, target, tp, truth, kw)
    records = NamedTuple[]

    for i in eachindex(names)
        pr = profile_of(c, i, rows, target, tp, truth; npoints, rise, kw...)
        for d in deltas
            cand, w, status = _probe(c, i, d)
            sk, nused = cand === nothing ? (missing, 0) :
                        _skill(cand, rows, target, tp, truth, kw)
            if cand !== nothing && nused == 0
                status = :no_sample
                sk = missing
            end
            dsk = sk === missing ? missing : sk - base
            # d log skill / d log theta, defined only where both skills are positive
            el = (sk === missing || sk <= 0 || base <= 0) ? missing : log(sk / base) / log1p(d)
            push!(records, (source = String(source), closure = closure_id, variant = variant,
                            mode = mode, target = target, parameter = names[i], delta = d,
                            value_published = theta[i], value_perturbed = w,
                            in_bounds = bounds[i][1] <= w <= bounds[i][2],
                            admissible = cand !== nothing, status = status,
                            n_used = nused, n_base = nbase, skill_base = base, skill = sk,
                            dskill = dsk, elasticity = el,
                            profile_lo = pr.profile_lo, profile_hi = pr.profile_hi,
                            profile_rise = float(rise), width_fraction = pr.width_fraction,
                            identifiable = pr.identifiable))
        end
    end
    return DataFrames.DataFrame(records)
end

"""
    max_abs_dskill(df; delta = 0.2)
    max_abs_dskill(c, df; delta = 0.2)

The largest skill move at that relative perturbation — the number decision 13 turns on.

Given the closure, a closure with no free constant answers `0`: there is no constant to move, which is
a fact about it and not a measurement that failed. Given only the table, an empty one answers `missing`,
because a table alone cannot tell the two apart.
"""
function max_abs_dskill(df; delta::Real = 0.2)
    isempty(df) && return missing
    v = [abs(x) for (x, d) in zip(df.dskill, df.delta) if x !== missing && abs(d) ≈ delta]
    return isempty(v) ? missing : maximum(v)
end

max_abs_dskill(c::MLCD.Closures.AbstractClosure, df; delta::Real = 0.2) =
    isempty(MLCD.Closures.parameter_names(c)) ? 0 : max_abs_dskill(df; delta = delta)

"""
    max_abs_elasticity(df)
    max_abs_elasticity(c, df)

The steepest log-log response of skill to any one constant, `0` for a closure that has none.
"""
function max_abs_elasticity(df)
    isempty(df) && return missing
    v = [abs(x) for x in df.elasticity if x !== missing && isfinite(x)]
    return isempty(v) ? missing : maximum(v)
end

max_abs_elasticity(c::MLCD.Closures.AbstractClosure, df) =
    isempty(MLCD.Closures.parameter_names(c)) ? 0 : max_abs_elasticity(df)

"""
    max_width_fraction(df)
    max_width_fraction(c, df)

The widest profile among the constants, as a share of its bound. `0` for a closure that has none.
"""
function max_width_fraction(df)
    isempty(df) && return missing
    v = [x for x in df.width_fraction if x !== missing && isfinite(x)]
    return isempty(v) ? missing : maximum(v)
end

max_width_fraction(c::MLCD.Closures.AbstractClosure, df) =
    isempty(MLCD.Closures.parameter_names(c)) ? 0 : max_width_fraction(df)

"Constants whose profile stays flat across more than half their domain, so the data does not pin them."
function underdetermined(df)
    isempty(df) && return Symbol[]
    return unique(p for (p, ok) in zip(df.parameter, df.identifiable) if ok === false)
end

end # module
