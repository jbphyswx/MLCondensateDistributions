module MLCondensateDistributionsLuxExt

# The Lux-based model builder (`CondensateMLP`) and training loop (`train_model`) live in this extension
# so the core MLCondensateDistributions package stays agnostic to the ML framework: a Flux-based or
# hand-rolled backend can ship its own extension defining the same two functions. Loading Lux
# (`using Lux`) activates these methods; without it, the core fallbacks raise an informative error.
#
# `models.jl` and `utils/train_lux.jl` carry their own `using Lux/Optimisers/Zygote/...` lines, so we
# only need to (a) import the two functions we extend and (b) bring in the core helpers they call.
import MLCondensateDistributions: CondensateMLP, train_model
using MLCondensateDistributions: Paths, load_processed_data, standardize_data, write_training_diagnostics

include(joinpath(@__DIR__, "..", "src", "models.jl"))
include(joinpath(@__DIR__, "..", "utils", "train_lux.jl"))

end # module
