"""
Storing a trained network so it can be read back and used.

A network is only useful later if what it reads, what it predicts and what it was fitted on travel
with its weights. An artifact is a directory holding both:

```
<name>/
├── manifest.toml    what it reads, what it predicts, how it was fitted, what it scored
└── model.jls        the network as built, with its fitted parameters and states
```

The manifest is text, so a listing of many runs reads it directly. It carries the feature and target
specs, and `load` rebuilds those, which keeps a saved network fed the columns it was fitted on in the
order it was fitted on them.

`model.jls` holds the network object beside its weights, so the two stay matched and `load` hands back
something ready to call. Its format belongs to whichever framework produced it.
"""
module Artifacts

using Dates: Dates
using Serialization: Serialization
using TOML: TOML

using ..Features: Features, FeatureSpec
using ..Targets: Targets, TargetSpec

export save, load, manifest, ARTIFACT_VERSION

"Bumped when the manifest layout changes."
const ARTIFACT_VERSION = "mlcd-model-1"

const MANIFEST = "manifest.toml"
const PAYLOAD = "model.jls"

"""
    save(dir, fspec, tspec, model, weights; hyperparameters = (;), metrics = (;), notes = "")

Write a trained network to `dir`, and return `dir`.

`model` is the network as built, and `weights` its fitted parameters and states. Both are serialised
together, so `load` returns a model the weights fit.

`hyperparameters` and `metrics` are recorded in the manifest as text, which a listing of many runs
reads directly.

The write is atomic: the payload lands at a temporary name and is moved into place.
"""
function save(dir::AbstractString, fspec::FeatureSpec, tspec::TargetSpec, model, weights;
              hyperparameters = (;), metrics = (;), notes::AbstractString = "")
    mkpath(dir)
    tmp = joinpath(dir, PAYLOAD * ".writing")
    Serialization.serialize(tmp, (; model, weights))
    mv(tmp, joinpath(dir, PAYLOAD); force = true)

    open(joinpath(dir, MANIFEST), "w") do io
        TOML.print(io, Dict(
            "artifact_version" => ARTIFACT_VERSION,
            "created_utc" => string(Dates.now(Dates.UTC)),
            "notes" => String(notes),
            "features" => String.(fspec.groups),
            "targets" => String.(tspec.targets),
            "target_kinds" => String.(Targets.target_kinds(tspec)),
            "reads" => String.(Features.group_reads(fspec.groups)),
            "predicts" => String.(Targets.target_predicts(tspec.targets)),
            "hyperparameters" => Dict(String(k) => string(v) for (k, v) in pairs(hyperparameters)),
            "metrics" => Dict(String(k) => string(v) for (k, v) in pairs(metrics)),
        ))
    end
    return dir
end

"""
    manifest(dir) -> Dict

The manifest alone, without touching the weights. This is what a listing of many runs reads.
"""
function manifest(dir::AbstractString)
    path = joinpath(dir, MANIFEST)
    isfile(path) || throw(ArgumentError("no artifact manifest at $path"))
    m = TOML.parsefile(path)
    v = get(m, "artifact_version", nothing)
    v == ARTIFACT_VERSION || throw(ArgumentError(
        "$path is artifact version $(repr(v)), but this code reads $ARTIFACT_VERSION"))
    return m
end

"""
    load(dir) -> (; fspec, tspec, model, weights, manifest)

Read a saved network back: the model as built, its fitted parameters and states, and the specs the
manifest records.

The specs come from the manifest, so the feature groups a model is given are the ones it was fitted on,
in that order.
"""
function load(dir::AbstractString)
    m = manifest(dir)
    fspec = FeatureSpec(Symbol.(m["features"]))
    tspec = TargetSpec(Symbol.(m["targets"]))
    payload = Serialization.deserialize(joinpath(dir, PAYLOAD))
    return (; fspec, tspec, payload.model, payload.weights, manifest = m)
end

end # module
