"""
Running a closure over stored rows, at one parameter set, into a long predictions table.

One output row per (input row, closure, mode, target). Long rather than wide because ten
heterogeneous closures predicting different quantities would otherwise give a forest of empty columns.

A row a closure cannot be fed is still reported, with the status saying why, so coverage is visible
instead of silently shrinking the sample.

Every number keeps the precision the rows hold it in; the table's column types come from the data.
"""
module Evaluate

using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD

export MODES, STATUSES, truth, prediction, param_set_id, evaluate_rows, constant_to_rounding

"Which set of constants a closure was run at."
const MODES = (:published, :calibrated)

"""
Why a prediction is or is not there.

  * `:ok` — evaluated
  * `:missing_input` — the row and the providers could not supply something the closure declares
  * `:no_truth` — the closure ran but the row carries nothing to compare against
  * `:domain_error` — the closure rejected this row's own coordinates
"""
const STATUSES = (:ok, :missing_input, :no_truth, :domain_error)

"""
    truth(row, target::Symbol; cloud_set = :cloud)

What the row itself says the target is, in the row's own precision, or `nothing` when it carries no
such quantity.
"""
function truth(row, target::Symbol; cloud_set::Symbol = :cloud)
    target === :cloud_fraction && return _fraction(row, cloud_set)
    target === :ql && return _col(row, :mean_ql)
    target === :flux_wql && return _moment(row, :ql, :w)
    target === :tke && return _tke(row)
    target === :liquid_fraction && return _liquid_fraction(row)
    return nothing
end

_col(row, c::Symbol) = haskey(row, c) ? row[c] : nothing

function _fraction(row, set::Symbol)
    n = _col(row, :n)
    nc = _col(row, Symbol("n__", set))
    return (n === nothing || nc === nothing || n <= 0) ? nothing : nc / n
end

_moment(row, a::Symbol, b::Symbol) =
    _col(row, MLCD.Schema.column_name(MLCD.Quantities.Moment(a, b), :all))

function _tke(row)
    vs = (_moment(row, :u, :u), _moment(row, :v, :v), _moment(row, :w, :w))
    any(isnothing, vs) && return nothing
    return sum(vs) / 2
end

function _liquid_fraction(row)
    l, i = _col(row, :mean_ql), _col(row, :mean_qi)
    (l === nothing || i === nothing) && return nothing
    tot = l + i
    return tot > 0 ? l / tot : nothing
end

"""
    prediction(out::NamedTuple, target::Symbol)

The closure's own value for `target`. The target names are the field names `evaluate` returns, so no
per-closure translation table exists to fall out of step.
"""
prediction(out::NamedTuple, target::Symbol) = haskey(out, target) ? out[target] : nothing

"""
    constant_to_rounding(values) -> Bool

Whether a sample spans no more than its own rounding error, judged against the data's own precision.

A target that does not vary has no variance to explain, so a share-of-variance skill against it is
undefined rather than large. Without this test a liquid fraction that is `0.8` in every row, arrived at
by two slightly different routes, scores a skill of `-1e29`.
"""
function constant_to_rounding(values)
    v = [x for x in values if x !== nothing && x !== missing && isfinite(x)]
    length(v) < 2 && return true
    m = maximum(abs, v)
    return maximum(v) - minimum(v) <= 8 * eps(float(typeof(m))) * max(m, one(m))
end

"""
    param_set_id(c::MLCD.Closures.AbstractClosure, mode::Symbol) -> String

A readable, deterministic identifier for the constants `c` was run at, so no prediction exists without
a resolvable parameter set.
"""
function param_set_id(c::MLCD.Closures.AbstractClosure, mode::Symbol)
    names, vals = MLCD.Closures.parameter_names(c), MLCD.Closures.parameter_values(c)
    isempty(names) && return "$(nameof(typeof(c)))/$(mode)/none"
    body = join(("$(n)=$(v)" for (n, v) in zip(names, vals)), ",")
    return "$(nameof(typeof(c)))/$(mode)/$(body)"
end

_m(row, c::Symbol) = haskey(row, c) ? row[c] : missing
_m(x) = x === nothing ? missing : x

"""
    evaluate_rows(df, e, c, mode, tp; set, cloud_set, source, extra, providers...) -> DataFrame

Run closure `c` (catalogue entry `e`, at constants `mode`) over every row of `df`.

Columns: `source, row_uid, closure, mode, param_set_id, target, predicted, observed, status`, plus the
coordinate block `Q1, sigma_s, skewness_s, z, extent_x, n` so the figures need no join back.
"""
function evaluate_rows(df::DataFrames.DataFrame, e, c::MLCD.Closures.AbstractClosure, mode::Symbol,
                       tp::MLCD.ClosureInputs.AbstractThermodynamics;
                       set::Symbol = :all, cloud_set::Symbol = :cloud,
                       source::AbstractString = "", extra::NamedTuple = NamedTuple(),
                       ice = nothing, turbulence = nothing)
    mode in MODES || throw(ArgumentError("mode must be one of $(MODES), got :$mode"))
    DataFrames.nrow(df) > 0 ||
        throw(ArgumentError("no rows to evaluate $(e.id) on; an empty table would give a table with " *
                            "no columns and no types"))
    psid = param_set_id(c, mode)
    records = NamedTuple[]

    for (i, row) in enumerate(DataFrames.eachrow(df))
        coord = try
            MLCD.ClosureInputs.saturation_coordinate(row, tp; set = set)
        catch err
            err isa ArgumentError || rethrow()
            nothing
        end
        inp = MLCD.ClosureInputs.closure_inputs(row, c, tp; set = set, cloud_set = cloud_set,
                                extra = extra, ice = ice, turbulence = turbulence)
        feedable = MLCD.Closures.can_evaluate(c, inp)
        evaluated = if !feedable
            nothing
        else
            try
                MLCD.Closures.evaluate(c, inp)
            catch err
                err isa ArgumentError || rethrow()
                nothing
            end
        end

        for target in e.targets
            obs = truth(row, target; cloud_set = cloud_set)
            pred = evaluated === nothing ? nothing : prediction(evaluated, target)
            status = if !feedable
                :missing_input
            elseif evaluated === nothing
                :domain_error
            elseif obs === nothing
                :no_truth
            else
                :ok
            end
            push!(records, (source = String(source), row_uid = i, closure = e.id, mode = mode,
                            param_set_id = psid, target = target,
                            predicted = _m(pred), observed = _m(obs), status = status,
                            Q1 = coord === nothing ? missing : coord.Q1,
                            sigma_s = coord === nothing ? missing : coord.sigma_s,
                            skewness_s = coord === nothing ? missing :
                                         get(coord, :skewness_s, missing),
                            z = _m(row, :z), extent_x = _m(row, :extent_x), n = _m(row, :n)))
        end
    end
    return DataFrames.DataFrame(records)
end

end # module
