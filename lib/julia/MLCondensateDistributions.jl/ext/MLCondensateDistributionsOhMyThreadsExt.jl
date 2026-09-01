module MLCondensateDistributionsOhMyThreadsExt

using OhMyThreads: OhMyThreads
import MLCondensateDistributions as MLCD

# Loading OhMyThreads does two independent things:
#   1. Enables MLCD's better-scheduled threaded pipeline backend (the methods below), and
#   2. (separately) activates BlockwiseStatisticalReductions' own OhMyThreads extension — its
#      ThreadedBackend — which MLCD's coarse-graining reductions dispatch to.
# `_backend_available(::Val{:omt})` makes AutoParallelBackend prefer OhMyThreads over Base.Threads.
# All three are method additions (dispatch on `Val{:omt}` / `OhMyThreadsParallelBackend`), never overwrites.
MLCD._backend_available(::Val{:omt}) = true

MLCD.parallel_map(f, xs, ::MLCD.OhMyThreadsParallelBackend) = OhMyThreads.tmap(f, xs)
MLCD.parallel_foreach(f, xs, ::MLCD.OhMyThreadsParallelBackend) = (OhMyThreads.tforeach(f, xs); nothing)

end # module
