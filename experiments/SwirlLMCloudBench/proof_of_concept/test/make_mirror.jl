"""
Generate a local mirror with the layout and conventions of the published store, so `run.jl` can be
exercised end to end without the network.

The profile is a shallow cloud layer over a well-mixed sub-cloud layer. Total water is set *relative to
saturation* at each level, so the mean saturation deficit straddles zero and the closures are exercised
across their range rather than pinned at complete cover. It is still synthetic: the figures say the
pipeline runs and the closures receive the coordinates they expect, nothing about the atmosphere.
"""
module MakeMirror

using MLCondensateDistributions: MLCondensateDistributions as MLCD
using MLCondensateDistributionsSwirlLMCloudBench: MLCondensateDistributionsSwirlLMCloudBench as SL
using Random: Random
using SwirlLMCloudBench: Simulation
using Zarr: Zarr

include("../src/diagnose.jl")
using .Diagnose: Diagnose

export build!

"""
Mean relative-humidity offset from saturation: slightly subsaturated below the layer, straddling zero
inside it, and drier above. This is what puts the mean saturation deficit near zero where the cloud is.
"""
function inversion_offset(zk, base, top)
    zk < base && return -0.020 * (1 - zk / max(base, eps()))
    zk <= top && return 0.004 * (1 - 2 * (zk - base) / max(top - base, eps()))
    return -0.030
end

const NX, NY, NZ, NT = 32, 32, 24, 2

# the published grid's own steps, and its output interval in the nanoseconds the store writes
const DX = Simulation.CLOUDBENCH_LES_GRID.dx
const DZ = Simulation.CLOUDBENCH_LES_GRID.dz
const DT_NS = Simulation.CLOUDBENCH_OUTPUT_INTERVAL * 1.0e9

"""
    build!(root; case, seed) -> String

Write a store at the mirror path for `case` and return that path, replacing any store already there.
"""
function build!(root::AbstractString; case = SL.CloudBenchInstance(10, 1, :amip),
                seed::Int = 20260908)
    rng = Random.MersenneTwister(seed)
    tp = Diagnose.provider()
    c = Diagnose.constants()
    src = SL.SwirlLMSource(; root = root)
    path = SL.local_store_path(src, case)
    ispath(path) && rm(path; recursive = true)
    mkpath(dirname(path))
    g = Zarr.zgroup(Zarr.DirectoryStore(path), "")

    z = collect(0.0:DZ:DZ * (NZ - 1))
    for (name, values) in ("z" => z,
                           "y" => collect(0.0:DX:DX * (NY - 1)),
                           "x" => collect(0.0:DX:DX * (NX - 1)),
                           "t" => collect(0.0:DT_NS:DT_NS * (NT - 1)))
        a = Zarr.zcreate(Float64, g, name, length(values); attrs = Dict("_ARRAY_DIMENSIONS" => [name]))
        a[:] = values
    end

    # Julia indexes (z, y, x, t); the attribute is written in store order, which is the reverse
    dims = Dict("_ARRAY_DIMENSIONS" => ["t", "x", "y", "z"])
    shape = (NZ, NY, NX, NT)
    alloc() = Array{Float32}(undef, shape)

    p = alloc(); ta = alloc(); thetali = alloc(); qt = alloc(); qc = alloc(); w = alloc(); rho = alloc()
    cloud_base, cloud_top = 8, 16


    for t in 1:NT, i in 1:NX, j in 1:NY, k in 1:NZ
        zk = z[k]
        inlayer = cloud_base <= k <= cloud_top
        pk = 1.0e5 * exp(-zk / 8500)
        ex = MLCD.ClosureInputs.exner(tp, pk)
        # a well-mixed layer capped by a weak inversion
        th = 290.0 + (zk > cloud_top * DZ ? 0.010 * (zk - cloud_top * DZ) : 0.0)
        # horizontally coherent perturbations, so a block has real internal structure
        phase = 2pi * (i / NX + 0.7 * j / NY) + 0.3 * t
        th += 0.25 * sin(phase) + 0.06 * randn(rng)
        # anchor total water to saturation so the mean deficit crosses zero through the layer
        qs = MLCD.ClosureInputs.qsat_liquid(tp, th * ex, pk)
        offset = inversion_offset(zk, cloud_base * DZ, cloud_top * DZ)
        q = qs * (1 + offset) + 2.2e-4 * sin(phase + 0.9) + 5.0e-5 * randn(rng)
        # updraughts are narrower and stronger than downdraughts, so w is positively skewed
        wv = 0.55 * sin(phase) + 0.35 * randn(rng)
        wv > 0 && (wv *= 1.7)

        p[k, j, i, t] = pk
        thetali[k, j, i, t] = th
        ta[k, j, i, t] = th * ex
        qt[k, j, i, t] = q
        w[k, j, i, t] = wv
        rho[k, j, i, t] = pk / (c.Rd * th * ex)
        # condensate is the supersaturated part, which is what makes truth and closure comparable
        excess = q - qs
        qc[k, j, i, t] = excess > 0 ? Float32(0.35 * excess) : 0.0f0
    end

    for (name, field) in ("p_ref" => p, "T" => ta, "theta_li" => thetali,
                          "q_t" => qt, "q_c" => qc, "w" => w, "rho" => rho)
        a = Zarr.zcreate(Float32, g, name, shape...; attrs = dims)
        a[:, :, :, :] = field
    end
    return path
end

end # module
