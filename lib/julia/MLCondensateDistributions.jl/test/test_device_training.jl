using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Lux: Lux
using Zygote: Zygote
using Functors: Functors
using JLArrays: JLArrays
using Random: Random
using Test: Test

# JLArray is the GPUArrays reference backend. It refuses scalar indexing exactly as CuArray does, so
# a training loop that runs on it runs on a real GPU array type for the same reasons — without needing
# a GPU to find out. Any `A[i, j]` on a device array in the training path fails here.

# left at its default, a scalar index only warns, and a warning in a passing test is one nobody reads
JLArrays.allowscalar(false)

const Fe = MLCD.Features
const Ta = MLCD.Targets

function device_case(; n = 2048, seed = 4)
    rng = Random.MersenneTwister(seed)
    fspec = Fe.FeatureSpec((:Q1, :rh, :log_dx, :s_iw))
    tspec = Ta.TargetSpec((:cloud_fraction_fixed, :sigma_qc, :r_w_qc))
    X = randn(rng, Float32, length(fspec.groups), n)
    counts = rand(rng, 50:2000, n)
    Y = vcat(rand(rng, Float32, n)', (0.5f0 .+ rand(rng, Float32, n))',
             (2 .* rand(rng, Float32, n) .- 1)')
    Y[1, :] = Float32.(round.(Float64.(Y[1, :]) .* counts) ./ counts)
    # Array{Bool}, not a BitArray: a packed bit vector has no device representation
    valid = ones(Bool, size(Y)...)
    return (X, Y, valid, Ta.target_kinds(tspec), Float32.(counts), fspec, tspec)
end

Test.@testset "The loss runs on a device array type" begin
    X, Y, valid, kinds, counts, _, _ = device_case()
    plan = MLCD.Training.LossPlan(kinds)

    Yhat = Y .+ 0.01f0                      # predictions are targets x rows, like the truth
    host = MLCD.Training.loss(plan, Yhat, Y, valid, counts)
    devd = MLCD.Training.loss(plan, JLArrays.JLArray(Yhat), JLArrays.JLArray(Y),
                              JLArrays.JLArray(valid), JLArrays.JLArray(counts))
    Test.@test devd isa Number
    Test.@test Float64(devd) ≈ Float64(host) rtol = 1e-4

    # and so does the closed-form gradient
    gh = MLCD.Training.loss_gradient(plan, Yhat, Y, valid, counts)
    gd = MLCD.Training.loss_gradient(plan, JLArrays.JLArray(Yhat), JLArrays.JLArray(Y), JLArrays.JLArray(valid),
                                     JLArrays.JLArray(counts))
    Test.@test Array(gd) ≈ gh rtol = 1e-4
end

Test.@testset "A whole training run works on a device array type" begin
    X, Y, valid, kinds, counts, fspec, tspec = device_case()
    model = MLCD.build_model(fspec, tspec; hidden = [16, 16])

    dX, dY = JLArrays.JLArray(X), JLArrays.JLArray(Y)
    dV, dC = JLArrays.JLArray(valid), JLArrays.JLArray(counts)
    # the parameters must live where the data does, so the caller places them
    ps, st = Lux.setup(Random.MersenneTwister(2), model)
    # 2048 rows in batches of 500 leaves a short final batch, so the epoch boundary is exercised here
    # as well as on the host
    out = MLCD.train_model(model, dX, dY, dV, kinds, dC;
                           ad = Lux.AutoZygote(), epochs = 4, batchsize = 500, lr = 3.0f-3,
                           rng = Random.MersenneTwister(2),
                           parameters = Functors.fmap(JLArrays.JLArray, ps), states = st)

    Test.@test length(out.history) == 4
    Test.@test all(isfinite, out.history)
    Test.@test out.history[end] < out.history[1]

    # the fitted parameters really are device arrays, so the work happened there
    leaves = Functors.fleaves(out.parameters)
    Test.@test !isempty(leaves)
    Test.@test all(l -> l isa JLArrays.JLArray, leaves)
end

Test.@testset "Device and host compute the same loss and the same gradient" begin
    # Comparing whole loss curves across backends is not a valid invariant: Float32 reduction order
    # differs, and Adam turns a last-digit difference into a different trajectory within a few steps.
    # What must agree is the arithmetic on identical inputs — the loss and the parameter gradient.
    X, Y, valid, kinds, counts, fspec, tspec = device_case()
    plan = MLCD.Training.LossPlan(kinds)
    model = MLCD.build_model(fspec, tspec; hidden = [16, 16])
    ps, st = Lux.setup(Random.MersenneTwister(7), model)
    dps = Functors.fmap(JLArrays.JLArray, ps)
    r = 1:512

    lh = MLCD.Training.loss(plan, first(Lux.apply(model, X[:, r], ps, st)),
                            Y[:, r], valid[:, r], counts[r])
    ld = MLCD.Training.loss(plan, first(Lux.apply(model, JLArrays.JLArray(X[:, r]), dps, st)),
                            JLArrays.JLArray(Y[:, r]), JLArrays.JLArray(valid[:, r]),
                            JLArrays.JLArray(counts[r]))
    Test.@test Float64(ld) ≈ Float64(lh) rtol = 1e-6

    # the output-bounding layer has no parameters, so it contributes no weights to flatten
    flat(g) = reduce(vcat, [vec(Array(l.weight)) for l in values(g)
                            if l isa NamedTuple && haskey(l, :weight)])
    gh = Zygote.gradient(p -> MLCD.Training.loss(plan, first(Lux.apply(model, X[:, r], p, st)),
                                                 Y[:, r], valid[:, r], counts[r]), ps)[1]
    gd = Zygote.gradient(p -> MLCD.Training.loss(
                             plan, first(Lux.apply(model, JLArrays.JLArray(X[:, r]), p, st)),
                             JLArrays.JLArray(Y[:, r]), JLArrays.JLArray(valid[:, r]),
                             JLArrays.JLArray(counts[r])), dps)[1]
    Test.@test flat(gd) ≈ flat(gh) rtol = 1e-4
end

Test.@testset "A precisely measured target is weighted in proportion, not absolutely" begin
    # ivar = n/max((1-r^2)^2, floor), so a correlation near +-1 carries a huge inverse variance. That
    # is not a pathology: the miss is judged relative to how well the quantity was measured, so a
    # proportionally equal miss costs the same however precise the measurement.
    plan = MLCD.Training.LossPlan([:correlation])
    one_row(yhat, y) = MLCD.Training.loss(plan, fill(Float32(yhat), 1, 1), fill(Float32(y), 1, 1),
                                          ones(Bool, 1, 1), Float32[1000])

    loose = one_row(0.1, 0.0)        # ivar 1e3, miss 1e-1
    tight = one_row(1.0, 0.9999)     # ivar 1e9, miss 1e-4
    Test.@test loose ≈ tight rtol = 1e-3

    # what does dominate is being badly wrong about a precisely measured target, which is why a head
    # that starts at the analytic closure matters more than one that starts at random
    ignorant = one_row(0.0, 0.9999)
    Test.@test ignorant / tight > 1.0e6
    Test.@test isfinite(ignorant)
end
