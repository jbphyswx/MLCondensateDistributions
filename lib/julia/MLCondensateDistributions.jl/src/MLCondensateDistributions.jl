"""
MLCondensateDistributions

Subgrid condensate distributions learned from high-resolution data.

Exported surfaces:
- The moment algebra: `Vocabulary`, `Quantities`, `Conditions`, `Schema`.
- Data sources: `Grids`, `Sources`.
- Reduction and storage: `Reduce`, `Store`.
- Reference parameterisations: `Closures`, and `ClosureInputs` to feed them from a stored row.
- Learned closures: `Features` and `Targets`, the dimensionless groups a model reads from a stored row
  and the subgrid relations it predicts; `Split`, which divides a table by case; `Training`, the loss
  and skill metrics, framework-free.
- Addressing and bookkeeping: `Depot`, `WorkflowState`, `EnvHelpers`.
- Diagnostics and analysis: `Dynamics`, `DataHandling`, `Analysis`, `Common`, `Viz`.
- Training/model APIs: `CondensateMLP`, `load_processed_data`, `standardize_data`, `train_model`.
- Optional diagnostics hook: `write_training_diagnostics`.
- Task-parallel fan-out over files, timesteps or cases.
"""
module MLCondensateDistributions

using Random: Random
using Dates: Dates

include("types.jl")
include("depot.jl")
using .Depot: Depot
include("vocabulary.jl")
using .Vocabulary: Vocabulary
include("quantities.jl")
using .Quantities: Quantities
include("conditions.jl")
using .Conditions: Conditions
include("schema.jl")
using .Schema: Schema
include("grid.jl")
using .Grids: Grids
include("sources.jl")
using .Sources: Sources
include("reduce.jl")
using .Reduce: Reduce
include("store.jl")
using .Store: Store
include("closures.jl")
using .Closures: Closures
include("closure_inputs.jl")
using .ClosureInputs: ClosureInputs
include("constraints.jl")
using .Constraints: Constraints
include("learned_closures.jl")
using .LearnedClosures: LearnedClosures
include("features.jl")
using .Features: Features
include("targets.jl")
using .Targets: Targets
include("columns.jl")
using .Columns: Columns
include("split.jl")
using .Split: Split
include("partial.jl")
using .Partial: Partial
include("multisource.jl")
using .MultiSource: MultiSource
include("training.jl")
using .Training: Training
include("artifacts.jl")
using .Artifacts: Artifacts

include("../utils/workflow_state.jl")
include("../utils/env_helpers.jl")
include("../utils/dynamics.jl")
include("../utils/analysis.jl")
include("../utils/dataloader.jl")
include("../utils/data_handling.jl")
include("../utils/common.jl")
include("../viz/viz.jl")

# Building and fitting a network is framework-specific and lives in an ML-backend extension, so the
# core stays framework-agnostic. These throw until one is loaded.
for f in (:CondensateMLP, :build_model, :build_masked_model, :build_anchored_model,
          :build_column_transformer, :train_model, :marginal_prediction, :consistency_loss,
          :rollout)
    @eval $f(args...; kwargs...) = error(
        "`", $(String(f)), "` requires an ML-backend extension — run `using Lux` to load ",
        "MLCondensateDistributionsLuxExt. Training additionally needs an automatic-differentiation ",
        "package for the `ad` backend you pass, such as Zygote for `Lux.AutoZygote()`.")
end

"""
	write_training_diagnostics(args...)

Extension hook for plotting diagnostics; a no-op returning `nothing` until an extension supplies a
more specific method.
"""
write_training_diagnostics(args...) = nothing

export Depot, Vocabulary, Quantities, Conditions, Schema
export Grids, Sources, Reduce, Store, Closures, ClosureInputs
export Features, Targets, Split, Training, Artifacts, Constraints, LearnedClosures, Partial, Columns
export MultiSource
export WorkflowState, Dynamics, EnvHelpers
export DataHandling, Analysis, Common, Viz
export CondensateMLP, build_model, build_masked_model, load_processed_data, standardize_data,
    train_model
export write_training_diagnostics
export AbstractParallelBackend, SerialParallelBackend, ThreadsParallelBackend,
    OhMyThreadsParallelBackend, DistributedParallelBackend, AutoParallelBackend,
    parallel_map, parallel_foreach

end # module
