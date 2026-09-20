"""
One training set from several sources.

Sources observe different things and state them in their own constants, so a training set drawn from
more than one is not a concatenation of finished matrices. Each source's rows are built against the
**same** specs, through its **own** thermodynamics, and what it cannot supply comes back unobserved
rather than absent or substituted — which is exactly the mask the partial-feature machinery reads.

Nothing here names a source. A source appears as its rows and its provider, so an adapter that lands
later needs no change to this.
"""
module MultiSource

using ..ClosureInputs: ClosureInputs
using ..Features: Features
using ..Targets: Targets

export SourcePart, combine, source_weights, balanced_weights

"""
    SourcePart(; name, rows, thermodynamics)

One source's contribution: its rows, and the provider its constants belong to.

The provider travels with the rows because a saturation curve evaluated with one model's latent heat
against another's temperature is a quantity nobody simulated. Two sources may disagree about those
constants, and neither is corrected to the other.
"""
struct SourcePart{R, T <: ClosureInputs.AbstractThermodynamics}
    name::Symbol
    rows::R
    thermodynamics::T
end

SourcePart(; name, rows, thermodynamics) = SourcePart(Symbol(name), rows, thermodynamics)

"""
    combine(parts, fspec, tspec; T = Float32) -> NamedTuple

Build every part against the same specs and lay them side by side.

Returns `features`, `targets`, `observed`, `valid`, `counts`, and `source`, one entry of the last per
sample saying which part it came from — which is what per-source weighting and per-source splitting
read, and what an observation operator would key on.

A part that cannot supply a group contributes rows with that group unobserved, so it constrains what it
does observe and nothing else. No column is dropped from the spec because one source lacks it: doing so
would let the weakest source decide what the strongest may use, which is the zero-bias tax.
"""
function combine(parts, fspec::Features.FeatureSpec, tspec::Targets.TargetSpec;
                 T::Type = Float32)
    isempty(parts) && throw(ArgumentError("a training set needs at least one source"))
    names = [p.name for p in parts]
    allunique(names) || throw(ArgumentError("two sources are both called $(names)"))

    built = map(parts) do part
        rows = collect(part.rows)
        isempty(rows) && throw(ArgumentError("source :$(part.name) contributes no rows"))
        X, observed, _ = Features.build_features(rows, fspec, part.thermodynamics, T)
        Y, valid, counts = Targets.build_targets(rows, tspec, part.thermodynamics, T)
        (; X, Y, observed, valid, counts, n = length(rows), name = part.name)
    end

    return (features = reduce(hcat, (b.X for b in built)),
            targets = reduce(hcat, (b.Y for b in built)),
            observed = reduce(hcat, (b.observed for b in built)),
            valid = reduce(hcat, (b.valid for b in built)),
            counts = reduce(vcat, (b.counts for b in built)),
            source = reduce(vcat, (fill(b.name, b.n) for b in built)))
end

"""
    source_weights(source, weights) -> Vector

One weight per sample, from a weight per source.

A source with a hundred times the rows of another otherwise contributes a hundred times the gradient,
which decides by volume what should be decided by how much each source is trusted. `weights` names that
choice explicitly; a source absent from it is an error rather than a silent one.
"""
function source_weights(source::AbstractVector, weights::AbstractDict)
    missing_ = unique([s for s in source if !haskey(weights, s)])
    isempty(missing_) || throw(ArgumentError(
        "no weight given for source(s) $(join(missing_, ", ")); the sources present are " *
        "$(join(unique(source), ", "))"))
    return [float(weights[s]) for s in source]
end

"""
    balanced_weights(source) -> Dict

Weights giving every source the same total, whatever its row count.

One choice among several — the alternative is to weight by trust, or by a measure of how much
independent information each source carries — so it is a function the caller may use rather than a
default applied on their behalf.
"""
function balanced_weights(source::AbstractVector)
    counts = Dict{eltype(source), Int}()
    for s in source
        counts[s] = get(counts, s, 0) + 1
    end
    return Dict(s => 1 / c for (s, c) in counts)
end

end # module
