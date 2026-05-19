#
#
#
#

using Distributed: Distributed

abstract type AbstractParallelBackend end

struct DistributedParallelBackend <: AbstractParallelBackend
    nworkers::Int
    function DistributedParallelBackend(nworkers::Int)
        new(nworkers)
    end
end
function DistributedParallelBackend()
    n = Distributed.nprocs() - 1
    return DistributedParallelBackend(n)
end

struct ThreadsParallelBackend <: AbstractParallelBackend
    nthreads::Int
    function ThreadsParallelBackend()
        new(Threads.nthreads())
    end
end

struct SerialParallelBackend <: AbstractParallelBackend end

struct AutoParallelBackend{BT <: Union{SerialParallelBackend, ThreadsParallelBackend, DistributedParallelBackend}} <: AbstractParallelBackend
    backend::BT
end

function AutoParallelBackend(prefer_threads::Bool = False)
    if prefer_threads
       if Threads.nthreads() > 1
            return AutoParallelBackend{ThreadsParallelBackend}(ThreadsParallelBackend())
       elseif Distributed.nprocs() > 1
            return AutoParallelBackend{DistributedParallelBackend}(DistributedParallelBackend())
       else
            return AutoParallelBackend{SerialParallelBackend}(SerialParallelBackend())
       end
    else
        if Distributed.nprocs() > 1
            return AutoParallelBackend{DistributedParallelBackend}(DistributedParallelBackend())
        elseif Threads.nthreads() > 1
            return AutoParallelBackend{ThreadsParallelBackend}(ThreadsParallelBackend())
        else
            return AutoParallelBackend{SerialParallelBackend}(SerialParallelBackend())
        end
    end
end
