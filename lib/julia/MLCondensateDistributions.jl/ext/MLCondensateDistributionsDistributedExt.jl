module MLCondensateDistributionsDistributedExt

using Distributed: Distributed
import MLCondensateDistributions as MLCD

# Distributed pipeline fan-out. Availability, the zero-arg backend constructor, and execution all need
# Distributed, so they live here. Each is a method ADDITION on a core function/type (dispatch on a more
# specific `Val`, or on `DistributedParallelBackend`) — never an overwrite, so precompilation is clean.
MLCD._backend_available(::Val{:distributed}) = Distributed.nworkers() > 1

MLCD.DistributedParallelBackend() = MLCD.DistributedParallelBackend(Distributed.nworkers())

MLCD.parallel_map(f, xs, ::MLCD.DistributedParallelBackend) = Distributed.pmap(f, xs)
MLCD.parallel_foreach(f, xs, ::MLCD.DistributedParallelBackend) = (Distributed.pmap(f, xs); nothing)

end # module
