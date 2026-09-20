"""
Turning a table of predictions into one row of metrics per closure, and then into a verdict.

Metrics are chosen per target, because the targets are not commensurate: a cloud fraction lives in
`[0, 1]` and a condensate flux spans orders of magnitude, so one error measure cannot serve both. Every
row also carries `coverage`, so a closure that runs on two percent of the data is never silently ranked
against one that runs on all of it.

The headline is `skill = 1 - MSE/MSE_ref` with its reference named in its own column. Against the
observed mean that quantity *is* the coefficient of determination, so it is reported once under one
name rather than twice under two that could disagree.

The verdict thresholds are struct fields, copied into every row, so a reader can recompute any verdict
from the row that carries it instead of trusting this file's defaults.
"""
module Skill

using DataFrames: DataFrames
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Statistics: Statistics
using ..Evaluate: Evaluate

export TARGET_KINDS, VERDICTS, Thresholds, target_kind, metrics_of, skill_rows, verdict

"Targets bounded to `[0, 1]`, compared as distributions as well as point by point."
const BOUNDED_TARGETS = (:cloud_fraction, :liquid_fraction, :activated_fraction)

"Targets that are non-negative and span orders of magnitude, compared in the log as well."
const POSITIVE_TARGETS = (:ql, :qi, :flux_wql, :tke)

"The kinds a target can have. `:unclassified` gets the common metrics and no kind-specific ones."
const TARGET_KINDS = (:bounded, :positive, :unclassified)

"""
    target_kind(target::Symbol) -> Symbol

Which metric set `target` takes.
"""
target_kind(target::Symbol) = target in BOUNDED_TARGETS ? :bounded :
                              target in POSITIVE_TARGETS ? :positive : :unclassified

"""
The declared thresholds the verdict is read off, in one place and carried into every row.
"""
struct Thresholds{FT<:AbstractFloat}
    skill_hi::FT
    skill_lo::FT
    dskill_sound::FT
    dskill_artefact::FT
    gain_artefact::FT
    gain_failure::FT
    width_underdetermined::FT
end

function Thresholds(; skill_hi = 0.7, skill_lo = 0.2, dskill_sound = 0.05, dskill_artefact = 0.10,
                    gain_artefact = 0.3, gain_failure = 0.10, width_underdetermined = 0.5)
    v = promote(float(skill_hi), float(skill_lo), float(dskill_sound), float(dskill_artefact),
                float(gain_artefact), float(gain_failure), float(width_underdetermined))
    skill_hi > skill_lo ||
        throw(ArgumentError("skill_hi must exceed skill_lo, got $skill_hi and $skill_lo"))
    return Thresholds(v...)
end

"""
What the published-versus-calibrated comparison says about a closure.

  * `:structurally_sound` — skilful as published, and retuning barely moves it
  * `:parametric_artefact` — most of its skill comes from retuning, not from its structure
  * `:structural_failure` — unskilful even retuned, so its constants are not the problem
  * `:underdetermined` — the data does not pin some constant down, so neither verdict is earned
  * `:inconclusive` — none of the above applies
"""
const VERDICTS = (:structurally_sound, :parametric_artefact, :structural_failure,
                  :underdetermined, :inconclusive)

# twice the average rank, which correlates identically and stays an exact integer
function _double_ranks(x)
    p = sortperm(x)
    r = zeros(Int, length(x))
    i = 1
    while i <= length(x)
        j = i
        while j < length(x) && isequal(x[p[j + 1]], x[p[i]])
            j += 1
        end
        for k in i:j
            r[p[k]] = i + j
        end
        i = j + 1
    end
    return r
end

# every rank ties when a sample does not vary, and the correlation of a constant is undefined
function _spearman(o, p)
    (Evaluate.constant_to_rounding(o) || Evaluate.constant_to_rounding(p)) && return missing
    return Statistics.cor(_double_ranks(o), _double_ranks(p))
end

# the two-sample statistic on paired samples: the largest gap between the two empirical distributions
function _ks(o, p)
    so, sp = sort(o), sort(p)
    gaps = (abs(searchsortedlast(so, v) - searchsortedlast(sp, v)) for v in Iterators.flatten((so, sp)))
    return maximum(gaps) / length(so)
end

# the first Wasserstein distance, which on paired samples is the mean gap between the sorted values
_w1(o, p) = sum(abs, sort(p) .- sort(o)) / length(o)

"""
    metrics_of(observed, predicted, target; n_total) -> NamedTuple

The metric set `target` takes, over the pairs where both values are present and finite.

`coverage` is the share of `n_total` that survived, so a closure cannot improve its ranking by
declining to predict.
"""
function metrics_of(observed, predicted, target::Symbol; n_total::Integer = length(observed))
    kind = target_kind(target)
    keep = [(o, p) for (o, p) in zip(observed, predicted)
            if o !== missing && p !== missing && isfinite(o) && isfinite(p)]
    n = length(keep)
    cvg = n_total > 0 ? n / n_total : zero(n / 1)
    n < 2 && return (; target_kind = kind, n_pairs = n, coverage = cvg, target_constant = true,
                     bias = missing, mae = missing, rmse = missing, skill = missing,
                     skill_reference = :observed_mean, slope = missing, spearman = missing,
                     w1 = missing, ks = missing, log10_bias = missing, zero_agreement = missing,
                     n_both_positive = 0)

    o = [first(x) for x in keep]
    p = [last(x) for x in keep]
    d = p .- o
    mse = sum(abs2, d) / n
    ref = Statistics.var(o; corrected = false)
    # a target that does not vary has no variance to explain; a skill against it is undefined, not huge
    flat = Evaluate.constant_to_rounding(o)

    common = (; target_kind = kind, n_pairs = n, coverage = cvg, target_constant = flat,
              bias = Statistics.mean(d), mae = sum(abs, d) / n, rmse = sqrt(mse),
              skill = flat ? missing : 1 - mse / ref, skill_reference = :observed_mean,
              slope = flat ? missing : Statistics.cov(o, p; corrected = false) / ref)

    if kind === :bounded
        return (; common..., spearman = _spearman(o, p), w1 = _w1(o, p), ks = _ks(o, p),
                log10_bias = missing, zero_agreement = missing, n_both_positive = 0)
    elseif kind === :positive
        both = [(a, b) for (a, b) in zip(o, p) if a > 0 && b > 0]
        agree = sum(((a, b),) -> (a > 0) == (b > 0), zip(o, p)) / n
        lb = isempty(both) ? missing :
             sum(((a, b),) -> log10(b) - log10(a), both) / length(both)
        return (; common..., spearman = _spearman(o, p), w1 = missing, ks = missing,
                log10_bias = lb, zero_agreement = agree, n_both_positive = length(both))
    end
    return (; common..., spearman = _spearman(o, p), w1 = missing, ks = missing,
            log10_bias = missing, zero_agreement = missing, n_both_positive = 0)
end

"""
    skill_rows(pred; by, thresholds) -> DataFrame

One row of metrics per group of `pred`, which is the long predictions table `Evaluate.evaluate_rows`
writes. A skill matrix is a pivot of this.

Rows whose `status` is not `:ok` are counted in `n_total` and excluded from the metrics, which is what
makes `coverage` mean something.
"""
function skill_rows(pred::DataFrames.DataFrame;
                    by = (:source, :closure, :variant, :mode, :target),
                    thresholds::Thresholds = Thresholds())
    DataFrames.nrow(pred) > 0 || throw(ArgumentError("no predictions to score"))
    keys_ = Tuple(k for k in by if k in DataFrames.propertynames(pred))
    records = NamedTuple[]
    for g in DataFrames.groupby(pred, collect(keys_))
        target = first(g.target)
        m = metrics_of(g.observed, g.predicted, target; n_total = DataFrames.nrow(g))
        ident = NamedTuple{keys_}(Tuple(first(g[!, k]) for k in keys_))
        push!(records, (; ident..., m...,
                        skill_hi = thresholds.skill_hi, skill_lo = thresholds.skill_lo,
                        dskill_sound = thresholds.dskill_sound,
                        dskill_artefact = thresholds.dskill_artefact,
                        gain_artefact = thresholds.gain_artefact,
                        gain_failure = thresholds.gain_failure,
                        width_underdetermined = thresholds.width_underdetermined))
    end
    return DataFrames.DataFrame(records)
end

"""
    verdict(; skill_published, skill_calibrated, parametric_gain, max_dskill, width_fraction_max,
            thresholds = Thresholds()) -> Symbol

Read the structural-versus-parametric verdict off the declared thresholds.

`:structurally_sound` is the requirement stated plainly: the closure is skilful at the constants its
paper published, and its answer is not overhauled when a constant moves.
"""
function verdict(; skill_published, skill_calibrated, parametric_gain, max_dskill,
                 width_fraction_max = missing, thresholds::Thresholds = Thresholds())
    t = thresholds
    _known(x) = x !== missing && !(x isa AbstractFloat && isnan(x))
    if _known(skill_published) && _known(max_dskill) &&
       skill_published >= t.skill_hi && max_dskill <= t.dskill_sound
        return :structurally_sound
    elseif _known(parametric_gain) && _known(max_dskill) &&
           parametric_gain >= t.gain_artefact && max_dskill > t.dskill_artefact
        return :parametric_artefact
    elseif _known(skill_calibrated) && _known(parametric_gain) &&
           skill_calibrated <= t.skill_lo && parametric_gain <= t.gain_failure
        return :structural_failure
    elseif _known(width_fraction_max) && width_fraction_max > t.width_underdetermined
        return :underdetermined
    end
    return :inconclusive
end

end # module
