"""
The subgrid condensate relations a learned closure predicts, as dimensionless quantities of a stored
row.

The mirror of [`Features`](@ref). A host carries the grid mean of everything it prognoses and carries
no subgrid relation, so a grid mean is a feature and a subgrid relation is a target: a conditional
sample count, or a central moment involving condensate. [`admissible_target`](@ref) is that rule, and a
group whose `predicts` list names anything else cannot be registered.

Only `predicts` is checked. A group's `reads` may also name columns used purely to make the target
dimensionless, and those may be features or other targets — a correlation coefficient is one truth
divided by two others, which is legitimate and carries no information about the answer.

Every target is dimensionless: a fraction, a spread in units of the saturation-deficit spread, or a
correlation in `[-1, 1]`. That is what lets §5's heads express their bounds as exact parameterisations
instead of loss penalties.
"""
module Targets

using ..ClosureInputs: ClosureInputs
using ..Quantities: Quantities
using ..Schema: Schema
using ..Vocabulary: Vocabulary

export TargetGroup, register_target!, target, registered_targets, target_reads, target_predicts
export TargetSpec, target_names, target_kinds, build_targets
export admissible_target, target_refusal_reason, TARGET_KINDS
export CONDENSATE_TARGETS

"""
Likelihood family a target belongs to, which is what [`Targets`](@ref) declares and the training loss
dispatches on rather than matching names.

`:fraction` is a count out of the window's samples and takes a binomial likelihood. `:spread` is
non-negative. `:correlation` is bounded by `[-1, 1]` through Cauchy-Schwarz.
"""
const TARGET_KINDS = (:fraction, :spread, :correlation)

_is_condensate(f::Symbol) =
    Vocabulary.field(f).kind === :condensate || f in (:dqldz, :dqidz)

"""
    target_refusal_reason(col::Symbol) -> Union{Nothing,String}

Why `col` may not be predicted, or `nothing` when it may.
"""
function target_refusal_reason(col::Symbol)
    q, set = try
        Schema.parse_column(col)
    catch err
        err isa ArgumentError && return "not a quantity column, so it is not a subgrid relation"
        rethrow()
    end
    if q isa Quantities.SampleCount
        set === :all && return "the window's total sample count, which weights the loss rather than " *
                               "being predicted"
        return nothing
    end
    q isa Quantities.Moment ||
        return "a grid mean, which a host model carries and so is read rather than predicted"
    any(_is_condensate, Quantities.fields_of(q)) && return nothing
    return "a subgrid moment of $(join(Quantities.fields_of(q), " and ")), which a turbulence scheme " *
           "prognoses and so is read rather than predicted"
end

"""
    admissible_target(col::Symbol) -> Bool

Whether `col` may be predicted. See [`target_refusal_reason`](@ref) for why not.
"""
admissible_target(col::Symbol) = target_refusal_reason(col) === nothing

# ── A group ─────────────────────────────────────────────────────────────────────

"""
    TargetGroup(; name, predicts, reads, kind, fn, needs_coord = false)

One dimensionless target. `fn(row, tp, coord)` is called only when every column in `reads` is present.

`predicts` names the columns this target is the truth for, and every one must satisfy
[`admissible_target`](@ref). `reads` is everything `fn` touches, `predicts` included; the extra entries
are normalisers and are deliberately unconstrained.
"""
struct TargetGroup{VS <: AbstractVector{<:Symbol}, F}
    name::Symbol
    predicts::VS
    reads::VS
    kind::Symbol
    needs_coord::Bool
    fn::F
end

function TargetGroup(; name::Symbol, predicts, reads, kind::Symbol, fn::Function,
                     needs_coord::Bool = false)
    kind in TARGET_KINDS || throw(ArgumentError("target kind :$kind is not one of $(TARGET_KINDS)"))
    p = collect(Symbol.(predicts))
    r = collect(Symbol.(reads))
    isempty(p) && throw(ArgumentError("target group :$name predicts nothing"))
    missing_ = [c for c in p if !(c in r)]
    isempty(missing_) || throw(ArgumentError(
        "target group :$name predicts $(join(missing_, ", ")) without reading them"))
    return TargetGroup(name, p, r, kind, needs_coord, fn)
end

const REGISTRY = Dict{Symbol, TargetGroup}()

"""
    register_target!(g::TargetGroup) -> TargetGroup

Add `g` to the registry, refusing a group that predicts something a host model already carries and
naming both the column and the reason.
"""
function register_target!(g::TargetGroup)
    for col in g.predicts
        why = target_refusal_reason(col)
        why === nothing || throw(ArgumentError(
            "target group :$(g.name) predicts :$col, which is $why. A target is a subgrid relation; " *
            "what a host model carries is an input."))
    end
    haskey(REGISTRY, g.name) && throw(ArgumentError("target group :$(g.name) is already registered"))
    REGISTRY[g.name] = g
    return g
end

"""
    target(name::Symbol) -> TargetGroup

The registered target `name`, or an error naming the registered alternatives.
"""
function target(name::Symbol)
    haskey(REGISTRY, name) && return REGISTRY[name]
    throw(ArgumentError(
        "target group :$name is not registered; registered targets are $(join(registered_targets(), ", "))"))
end

registered_targets() = sort!(collect(keys(REGISTRY)))

"Every column the targets of `names` read, deduplicated."
function target_reads(names)
    cols = Symbol[]
    for n in names, c in target(n).reads
        c in cols || push!(cols, c)
    end
    return cols
end

"Every column the targets of `names` are the truth for, deduplicated."
function target_predicts(names)
    cols = Symbol[]
    for n in names, c in target(n).predicts
        c in cols || push!(cols, c)
    end
    return cols
end

# ── The targets ─────────────────────────────────────────────────────────────────

_spread(row, col) = sqrt(max(row[col], zero(row[col])))

"""
A correlation from a covariance and the two spreads it is bounded by, `NaN` where a spread is zero.

A window holding no condensate has no condensate correlation to observe. `build_targets` masks a `NaN`;
a zero is a fabricated observation it would mark valid and fit.
"""
function _corr(row, cov, aa, bb)
    d = _spread(row, aa) * _spread(row, bb)
    return d > 0 ? row[cov] / d : oftype(d, NaN)
end

const SAT = (:mean_qt, :mean_thetali, :mean_p, :m2_qt_qt, :m2_qt_thetali, :m2_thetali_thetali)

for (name, predicts, reads, kind, coord_, fn) in (
    # The cloud set is part of a target's identity, not a knob: the source's own threshold and one
    # threshold common to every source are two different truths, and §3.3 reports the band between.
    (:cloud_fraction, (:n__cloud,), (:n, :n__cloud), :fraction, false,
     (row, tp, coord) -> row[:n__cloud] / row[:n]),

    (:cloud_fraction_fixed, (:n__cloudfixed,), (:n, :n__cloudfixed), :fraction, false,
     (row, tp, coord) -> row[:n__cloudfixed] / row[:n]),

    (:a_liq, (:n__liquid,), (:n, :n__liquid), :fraction, false,
     (row, tp, coord) -> row[:n__liquid] / row[:n]),

    (:a_ice, (:n__ice,), (:n, :n__ice), :fraction, false,
     (row, tp, coord) -> row[:n__ice] / row[:n]),

    (:sigma_qc, (:m2_qc_qc,), (SAT..., :m2_qc_qc), :spread, true,
     (row, tp, coord) -> _spread(row, :m2_qc_qc) / coord.sigma_s),

    (:sigma_ql, (:m2_ql_ql,), (SAT..., :m2_ql_ql), :spread, true,
     (row, tp, coord) -> _spread(row, :m2_ql_ql) / coord.sigma_s),

    (:sigma_qi, (:m2_qi_qi,), (SAT..., :m2_qi_qi), :spread, true,
     (row, tp, coord) -> _spread(row, :m2_qi_qi) / coord.sigma_s),

    (:r_w_qc, (:m2_qc_w,), (:m2_qc_w, :m2_w_w, :m2_qc_qc), :correlation, false,
     (row, tp, coord) -> _corr(row, :m2_qc_w, :m2_w_w, :m2_qc_qc)),

    (:r_w_ql, (:m2_ql_w,), (:m2_ql_w, :m2_w_w, :m2_ql_ql), :correlation, false,
     (row, tp, coord) -> _corr(row, :m2_ql_w, :m2_w_w, :m2_ql_ql)),

    (:r_w_qi, (:m2_qi_w,), (:m2_qi_w, :m2_w_w, :m2_qi_qi), :correlation, false,
     (row, tp, coord) -> _corr(row, :m2_qi_w, :m2_w_w, :m2_qi_qi)),

    (:r_ql_qi, (:m2_ql_qi,), (:m2_ql_qi, :m2_ql_ql, :m2_qi_qi), :correlation, false,
     (row, tp, coord) -> _corr(row, :m2_ql_qi, :m2_ql_ql, :m2_qi_qi)),

    (:r_qc_qt, (:m2_qc_qt,), (:m2_qc_qt, :m2_qc_qc, :m2_qt_qt), :correlation, false,
     (row, tp, coord) -> _corr(row, :m2_qc_qt, :m2_qc_qc, :m2_qt_qt)),
)
    register_target!(TargetGroup(; name = name, predicts = predicts, reads = reads, kind = kind,
                                 fn = fn, needs_coord = coord_))
end

"""
Targets every source with real condensate physics can supply, phase-resolved ones excluded.

A source that apportions total condensate by a temperature ramp rather than prognosing the phases
supplies no truth for `:a_liq`, `:a_ice`, `:sigma_ql`, `:sigma_qi`, `:r_w_ql`, `:r_w_qi` or
`:r_ql_qi`, so those are listed separately and masked by the experiment's configuration.
"""
const CONDENSATE_TARGETS = (:cloud_fraction_fixed, :sigma_qc, :r_w_qc, :r_qc_qt)

# ── A spec, and building the matrix ─────────────────────────────────────────────

"""
    TargetSpec(targets)

An ordered, duplicate-free list of registered target names. The output width of a model is
`length(spec.targets)`.
"""
struct TargetSpec{VS <: AbstractVector{<:Symbol}}
    targets::VS
    function TargetSpec(targets)
        ts = collect(Symbol.(targets))
        isempty(ts) && throw(ArgumentError("a target spec needs at least one target"))
        allunique(ts) || throw(ArgumentError("target spec repeats a target: $(ts)"))
        foreach(target, ts)
        return new{typeof(ts)}(ts)
    end
end

target_names(spec::TargetSpec) = copy(spec.targets)

"Likelihood family of each target in the spec, in order."
target_kinds(spec::TargetSpec) = [target(t).kind for t in spec.targets]

"""
    build_targets(rows, spec::TargetSpec, tp) -> (Y, valid, counts)

`Y` is `length(spec.targets) x length(rows)`, targets down the columns. `valid[i, j]` is false where row
`j` lacks a column target `i` reads, or where the target evaluated to something non-finite; `Y` is zero
there and contributes nothing to a loss.

`counts[j]` is row `j`'s total sample count `n`, which fixes the sampling error of every target in that
row. A `:fraction` target's binomial numerator is `Y[i, j] * counts[j]` exactly — both sides are
integers held in `Float64`, and a window holds far too few samples for that product to round.

A row missing a target is not an error. It is the partial-target case: a source that cannot observe a
relation constrains the others and nothing more.
"""
function build_targets(rows, spec::TargetSpec, tp::ClosureInputs.AbstractThermodynamics,
                       ::Type{T} = Float32) where {T <: AbstractFloat}
    n = length(rows)
    m = length(spec.targets)
    Y = zeros(T, m, n)
    valid = falses(m, n)
    counts = zeros(Int, n)
    groups = [target(t) for t in spec.targets]
    want_coord = any(g -> g.needs_coord, groups)

    for (j, row) in enumerate(rows)
        counts[j] = haskey(row, :n) ? Int(row[:n]) : 0
        coord = nothing
        if want_coord && all(c -> haskey(row, c), SAT)
            coord = try
                ClosureInputs.saturation_coordinate(row, tp)
            catch err
                err isa ArgumentError ? nothing : rethrow()
            end
        end
        for (i, g) in enumerate(groups)
            all(c -> haskey(row, c), g.reads) || continue
            g.needs_coord && coord === nothing && continue
            v = g.fn(row, tp, coord)
            isfinite(v) || continue
            Y[i, j] = T(v)
            valid[i, j] = true
        end
    end
    return (Y, valid, counts)
end

end # module
