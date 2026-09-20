"""
Fitting a closure's own free constants to the data, so its published form and its behavioural form can
be reported side by side.

Only constants the closure's paper itself exposes are fitted. A quantity that is a parameterisation of
real physics — a fall speed, a capacitance — is taken from the source's own published form and never
fitted, because a fit there would let it absorb structural error and make a broken closure look sound.

Fits work inside the closure's own `parameter_bounds`, the domain where its published form stays
meaningful, and a parameter set the closure's constructor rejects scores as no fit at all rather than
being clamped to the edge of that domain.

The objective is the share of the observed variance a closure leaves unexplained, so it is order one
whichever target is fitted. A raw mean squared error is not: against a condensate flux of order `1e-6`
it is of order `1e-12`, which an optimiser's tolerances read as converged before it starts.
"""
module Calibrate

using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Optim: Optim
using Statistics: Statistics
using ..Evaluate: Evaluate

export ORIGINS, FitResult, fit_closure, loss_on, observed_scale, structural_fraction,
       parametric_gain, parameter_rows

"""
Where a constant's value came from.

  * `:paper` — the closure's own published value
  * `:model` — taken from the model that wrote the data
  * `:substituted` — no dataset provides it, so it was decided and recorded
  * `:fitted` — obtained here, by fitting
"""
const ORIGINS = (:paper, :model, :substituted, :fitted)

"""
    observed_scale(rows, target, truth; cloud_set = :cloud) -> Union{Nothing,Real}

Variance of the observed `target` over every row that carries one, in the type the rows hold it in, or
`nothing` when the target does not vary over those rows.

Computed once from the whole row set and held fixed while a closure is fitted: a scale recomputed from
whichever rows a candidate happened to evaluate would reward a closure for evaluating fewer.

`nothing` rather than a substituted one, because with no variance to divide by the objective silently
becomes a raw mean squared error carrying the target's own units, and `1 - loss` is then not a skill.
"""
function observed_scale(rows, target::Symbol, truth; cloud_set::Symbol = :cloud)
    obs = [v for row in DataFrames.eachrow(rows)
           for v in (truth(row, target; cloud_set = cloud_set),) if v !== nothing]
    Evaluate.constant_to_rounding(obs) && return nothing
    return Statistics.var(obs; corrected = false)
end

"The message a constant target earns, in one place, since three entry points raise it."
_constant_target(target::Symbol) = ArgumentError(
    "$(target) does not vary over these rows, so there is no share of its variance to explain; " *
    "score a target that varies, or supply an explicit scale to loss_on")

"""
    loss_on(c, rows, target, tp, truth; scale, ...) -> (loss, n_used)

Share of `scale` that `c` leaves unexplained on `target`, and how many rows it could be evaluated on.

`truth(row, target; cloud_set)` supplies the observed value and returns `nothing` when the row carries
none. It is passed in, so this module needs no opinion about what any dataset calls its own truth.

Rows the closure cannot be fed are skipped rather than penalised, and `n_used` travels with the loss so
a parameter set that wins by evaluating fewer rows is visible instead of flattering.
"""
function loss_on(c::MLCD.Closures.AbstractClosure, rows, target::Symbol,
                 tp::MLCD.ClosureInputs.AbstractThermodynamics, truth;
                 scale::Real = true, set::Symbol = :all, cloud_set::Symbol = :cloud,
                 extra::NamedTuple = NamedTuple(), ice = nothing, turbulence = nothing)
    total = zero(scale)
    used = 0
    for row in DataFrames.eachrow(rows)
        obs = truth(row, target; cloud_set = cloud_set)
        obs === nothing && continue
        inp = MLCD.ClosureInputs.closure_inputs(row, c, tp; set, cloud_set, extra, ice, turbulence)
        MLCD.Closures.can_evaluate(c, inp) || continue
        out = try
            MLCD.Closures.evaluate(c, inp)
        catch e
            e isa ArgumentError || rethrow()
            continue
        end
        haskey(out, target) || continue
        p = out[target]
        isfinite(p) || continue
        total += (p - obs)^2
        used += 1
    end
    loss = total / max(used, 1) / scale
    return used == 0 ? (oftype(loss, Inf), 0) : (loss, used)
end

"""
The outcome of fitting one closure to one target.

`loss_published` and `loss_calibrated` are the two numbers the whole comparison rests on: their ratio
is how much of the error the closure's structure is responsible for.
"""
struct FitResult{C<:MLCD.Closures.AbstractClosure,NM<:Tuple,TP<:Tuple,TC<:Tuple,L<:Real,S<:Real}
    published::C
    calibrated::C
    target::Symbol
    names::NM
    theta_published::TP
    theta_calibrated::TC
    loss_published::L
    loss_calibrated::L
    scale::S
    n_used::Int
    n_total::Int
    converged::Bool
    iterations::Int
end

"How much of the published error survives the best available retuning. One means retuning buys nothing."
structural_fraction(f::FitResult) =
    f.loss_published > 0 ? f.loss_calibrated / f.loss_published : one(f.loss_published)
"How much of the published error the constants alone can remove."
parametric_gain(f::FitResult) = 1 - structural_fraction(f)

_squash(u, lo, hi) = lo + (hi - lo) / (1 + exp(-u))

function _unsquash(t, lo, hi)
    x = clamp((t - lo) / (hi - lo), 1.0e-9, 1 - 1.0e-9)
    return log(x / (1 - x))
end

"Optimiser tolerances, on an objective already normalised to order one."
const FIT_OPTIONS = Optim.Options(iterations = 2000, f_abstol = 1.0e-14, x_abstol = 1.0e-10)

"""
    fit_closure(c, rows, target, tp, truth; kwargs...) -> FitResult

Fit `c`'s free constants to `target` over `rows`, inside the closure's own bounds.

A closure with no free constant comes back with its calibrated form equal to its published one, so it
appears in every table with all of its error attributed to structure, which is the honest statement.
"""
function fit_closure(c::MLCD.Closures.AbstractClosure, rows, target::Symbol,
                     tp::MLCD.ClosureInputs.AbstractThermodynamics, truth;
                     set::Symbol = :all, cloud_set::Symbol = :cloud,
                     extra::NamedTuple = NamedTuple(), ice = nothing, turbulence = nothing)
    names = MLCD.Closures.parameter_names(c)
    theta0 = MLCD.Closures.parameter_values(c)
    bounds = MLCD.Closures.parameter_bounds_flat(c)
    scale = observed_scale(rows, target, truth; cloud_set = cloud_set)
    scale === nothing && throw(_constant_target(target))
    kw = (; scale, set, cloud_set, extra, ice, turbulence)
    lp, used = loss_on(c, rows, target, tp, truth; kw...)
    ntot = DataFrames.nrow(rows)

    isempty(names) && return FitResult(c, c, target, names, theta0, theta0,
                                       lp, lp, scale, used, ntot, true, 0)

    # a parameter set the closure's own constructor rejects is scored out, never clamped into range
    inadmissible = oftype(lp, Inf)
    objective = function (u)
        theta = ntuple(i -> _squash(u[i], bounds[i][1], bounds[i][2]), length(u))
        cand = try
            MLCD.Closures.rebuild(c, theta)
        catch e
            e isa Union{ArgumentError,DimensionMismatch} || rethrow()
            return inadmissible
        end
        return first(loss_on(cand, rows, target, tp, truth; kw...))
    end

    # the optimiser is the one place a mutable vector is wanted; the closure's own precision is
    # restored by rebuild, which converts each constant back to the type the closure holds it in
    u0 = [_unsquash(Float64(theta0[i]), Float64(bounds[i][1]), Float64(bounds[i][2]))
          for i in eachindex(theta0)]
    # Brent for a single constant, because a one-dimensional Nelder-Mead simplex is degenerate
    res = length(u0) == 1 ? Optim.optimize(u -> objective((u,)), -12.0, 12.0) :
          Optim.optimize(objective, u0, Optim.NelderMead(), FIT_OPTIONS)
    uhat = length(u0) == 1 ? (Optim.minimizer(res),) : Optim.minimizer(res)
    theta_hat = ntuple(i -> _squash(uhat[i], bounds[i][1], bounds[i][2]), length(u0))

    best = try
        MLCD.Closures.rebuild(c, theta_hat)
    catch e
        e isa Union{ArgumentError,DimensionMismatch} || rethrow()
        c
    end
    lc, uc = loss_on(best, rows, target, tp, truth; kw...)
    # a fit that ends no better than the paper's own constants is reported as the paper's constants
    !(lc < lp) && return FitResult(c, c, target, names, theta0, theta0, lp, lp, scale, used, ntot,
                                   Optim.converged(res), Optim.iterations(res))
    return FitResult(c, best, target, names, theta0, MLCD.Closures.parameter_values(best),
                     lp, lc, scale, uc, ntot, Optim.converged(res), Optim.iterations(res))
end

"""
    parameter_rows(f::FitResult; closure_id, citation, variant, source, stratum) -> DataFrame

One row per constant per mode: the value used, the value the paper states, and how far the fit moved it.

Both modes appear for every constant, so the published number is always on the page beside the fitted
one rather than only whichever happened to be used. `log_ratio` is the displacement on a log axis, and
is absent when a value or its published counterpart is not positive, since no such axis exists there.

A closure with no free constant yields a table with no rows.
"""
function parameter_rows(f::FitResult; closure_id::Symbol = nameof(typeof(f.published)),
                        citation::AbstractString = "", variant::Symbol = :base,
                        source::AbstractString = "", stratum::Symbol = :all)
    bounds = MLCD.Closures.parameter_bounds_flat(f.published)
    records = NamedTuple[]
    for (mode, c, theta, origin) in ((:published, f.published, f.theta_published, :paper),
                                     (:calibrated, f.calibrated, f.theta_calibrated, :fitted))
        psid = Evaluate.param_set_id(c, mode)
        for i in eachindex(f.names)
            v, pv = theta[i], f.theta_published[i]
            push!(records, (source = String(source), closure = closure_id, variant = variant,
                            mode = mode, param_set_id = psid, parameter = f.names[i],
                            value = v, published_value = pv,
                            log_ratio = (v > 0 && pv > 0) ? log(v / pv) : missing,
                            lo = bounds[i][1], hi = bounds[i][2], origin = origin,
                            provenance = String(citation), fit_target = f.target,
                            fit_stratum = stratum, converged = f.converged,
                            n_used = f.n_used, n_total = f.n_total))
        end
    end
    return DataFrames.DataFrame(records)
end

end # module
