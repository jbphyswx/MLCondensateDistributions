"""
Storing a trained network so it can be read back and used.

A network is only useful later if what it reads, what it predicts and what it was fitted on travel
with its weights. An artifact is a directory holding both:

```
<name>/
├── manifest.toml    what it reads, what it predicts, how it was fitted, what it scored
└── weights.jls      the fitted parameters and states
```

The manifest is text so it can be read without loading anything, and it carries the feature and target
specs, so a saved network cannot be fed the wrong columns in the wrong order. `load` rebuilds the specs
from it and refuses a manifest whose version it does not know.

The weights are opaque: the format belongs to whichever framework produced them, and only that
framework needs to read them back.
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
const WEIGHTS = "weights.jls"

"""
    save(dir, fspec, tspec, weights; hyperparameters = (;), metrics = (;), notes = "")

Write a trained network to `dir`, and return `dir`.

`weights` is whatever the framework needs to rebuild the fitted model — for Lux, the parameters and
states. `hyperparameters` and `metrics` are recorded as text so a directory of runs can be compared
without loading any of them.

The write is atomic: the weights land at a temporary name and are moved into place, so an interrupted
save never leaves a manifest pointing at half a file.
"""
function save(dir::AbstractString, fspec::FeatureSpec, tspec::TargetSpec, weights;
              hyperparameters = (;), metrics = (;), notes::AbstractString = "")
    mkpath(dir)
    tmp = joinpath(dir, WEIGHTS * ".writing")
    Serialization.serialize(tmp, weights)
    mv(tmp, joinpath(dir, WEIGHTS); force = true)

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
    load(dir) -> (; fspec, tspec, weights, manifest)

Read a saved network back, with the specs rebuilt from the manifest rather than supplied by the
caller — so the feature groups a model is given are the ones it was fitted on, in that order.
"""
function load(dir::AbstractString)
    m = manifest(dir)
    fspec = FeatureSpec(Symbol.(m["features"]))
    tspec = TargetSpec(Symbol.(m["targets"]))
    weights = Serialization.deserialize(joinpath(dir, WEIGHTS))
    return (; fspec, tspec, weights, manifest = m)
end

end # module
