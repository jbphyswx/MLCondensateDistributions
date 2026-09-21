using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Lux: Lux
using Zygote: Zygote
using Random: Random
using Test: Test

const Fe = MLCD.Features
const Ta = MLCD.Targets

"Every weight in a gradient, flattened; the output-bounding layer has no parameters to contribute."
weights_of(g) = reduce(vcat, [vec(l.weight) for l in values(g)
                              if l isa NamedTuple && haskey(l, :weight)])

"""
64 synthetic rows: features drawn at random, targets inside the ranges their kinds allow.

`Float32`, because that is what `build_features` produces and what `Lux.setup` initialises to. Drawing
the fixture in `Float64` puts a `Float32` weight matrix against a `Float64` batch, which drops off the
optimised matmul onto a generic fallback — so the backend tests would exercise a path no real batch
takes, and warn about it loudly enough to bury a real warning.
"""
function synthetic(; n = 64, seed = 7)
    rng = Random.MersenneTwister(seed)
    fspec = Fe.FeatureSpec((:Q1, :rh, :log_dx, :s_iw))
    tspec = Ta.TargetSpec((:cloud_fraction_fixed, :sigma_qc, :r_w_qc))
    X = randn(rng, Float32, length(fspec.groups), n)
    counts = Float32.(rand(rng, 50:2000, n))
    Y = vcat(rand(rng, Float32, n)',                      # a fraction in [0,1]
             (0.5f0 .+ rand(rng, Float32, n))',           # a positive spread
             (2 .* rand(rng, Float32, n) .- 1)')          # a correlation in [-1,1]
    # a fraction's truth must be a whole number of samples out of n
    Y[1, :] = Float32.(round.(Float64.(Y[1, :]) .* counts) ./ counts)
    return (X, Y, trues(size(Y)...), Ta.target_kinds(tspec), counts, fspec, tspec)
end

Test.@testset "Loading Lux is enough to build a model" begin
    # the extension triggers on Lux alone: Optimisers arrives as a Lux dependency, and the
    # automatic-differentiation package is the caller's choice at training time, not a load-time
    # requirement
    Test.@test Base.get_extension(MLCD, :MLCondensateDistributionsLuxExt) !== nothing

    _, _, _, _, _, fspec, tspec = synthetic()
    model = MLCD.build_model(fspec, tspec; hidden = [8, 8])
    Test.@test model isa Lux.Chain

    # the specs size the layers, so no width is written down twice
    rng = Random.MersenneTwister(1)
    ps, st = Lux.setup(rng, model)
    x = randn(rng, Float64, length(fspec.groups), 5)
    y, _ = model(x, ps, st)
    Test.@test size(y) == (length(tspec.targets), 5)

    wider = MLCD.build_model(Fe.FeatureSpec((:Q1, :rh)), tspec; hidden = [8])
    ps2, st2 = Lux.setup(rng, wider)
    Test.@test size(first(wider(randn(rng, 2, 5), ps2, st2))) == (length(tspec.targets), 5)
end

Test.@testset "One optimiser step changes the loss" begin
    X, Y, valid, kinds, counts, fspec, tspec = synthetic()
    model = MLCD.build_model(fspec, tspec; hidden = [16, 16])

    rng = Random.MersenneTwister(3)
    ps, st = Lux.setup(rng, model)
    before = MLCD.Training.total_loss(first(model(X, ps, st)), Y, valid, kinds, counts).loss

    out = MLCD.train_model(model, X, Y, valid, kinds, counts;
                           ad = Lux.AutoZygote(), epochs = 1, batchsize = 16,
                           rng = Random.MersenneTwister(3))
    after = MLCD.Training.total_loss(first(model(X, out.parameters, out.states)),
                                     Y, valid, kinds, counts).loss

    Test.@test isfinite(before)
    Test.@test isfinite(after)
    Test.@test after != before
    Test.@test length(out.history) == 1
    Test.@test all(isfinite, out.history)
end

Test.@testset "Training reduces the loss it is given" begin
    X, Y, valid, kinds, counts, fspec, tspec = synthetic()
    model = MLCD.build_model(fspec, tspec; hidden = [32, 32])

    out = MLCD.train_model(model, X, Y, valid, kinds, counts;
                           ad = Lux.AutoZygote(), epochs = 25, batchsize = 32, lr = 3.0e-3,
                           rng = Random.MersenneTwister(11))

    Test.@test length(out.history) == 25
    Test.@test all(isfinite, out.history)
    # not monotone batch to batch, but twenty-five epochs of a fitted model beat the first
    Test.@test out.history[end] < out.history[1]
end

Test.@testset "An epoch whose last batch is short trains like any other" begin
    # every other case here divides evenly, which is the one arrangement in which reusing a batch
    # buffer across epochs cannot go wrong: 70 rows in batches of 32 leaves a final batch of 6, and
    # the epoch after it opens with a full one
    X, Y, valid, kinds, counts, fspec, tspec = synthetic(; n = 70)
    Test.@test size(X, 2) % 32 != 0

    model = MLCD.build_model(fspec, tspec; hidden = [8, 8])
    out = MLCD.train_model(model, X, Y, valid, kinds, counts;
                           ad = Lux.AutoZygote(), epochs = 3, batchsize = 32, lr = 3.0e-3,
                           rng = Random.MersenneTwister(4))

    Test.@test length(out.history) == 3
    Test.@test all(isfinite, out.history)
    Test.@test all(isfinite, first(model(X, out.parameters, out.states)))
end

Test.@testset "The gradient reaches the loss through every target kind" begin
    # the three likelihood families differentiate: a fraction through the binomial, a spread and a
    # correlation through their sampling laws. A kind that silently produced no gradient would train
    # to whatever its head was initialised at.
    X, Y, valid, kinds, counts, fspec, tspec = synthetic()
    model = MLCD.build_model(fspec, tspec; hidden = [8])
    rng = Random.MersenneTwister(5)
    ps, st = Lux.setup(rng, model)

    for (i, kind) in enumerate(kinds)
        only_i = falses(size(valid)...)
        only_i[i, :] .= true
        plan = MLCD.Training.LossPlan(kinds)
        g = Zygote.gradient(p -> MLCD.Training.loss(plan, first(model(X, p, st)), Y, only_i,
                                                    counts), ps)[1]
        flat = weights_of(g)
        Test.@test any(!iszero, flat)
        Test.@test all(isfinite, flat)
    end
end

Test.@testset "An invalid entry contributes no gradient" begin
    X, Y, valid, kinds, counts, fspec, tspec = synthetic()
    model = MLCD.build_model(fspec, tspec; hidden = [8])
    rng = Random.MersenneTwister(9)
    ps, st = Lux.setup(rng, model)

    plan = MLCD.Training.LossPlan(kinds)
    grad(v, yy) = Zygote.gradient(
        p -> MLCD.Training.loss(plan, first(model(X, p, st)), yy, v, counts), ps)[1]
    masked = copy(valid)
    masked[2, 1:10] .= false
    base = weights_of(grad(masked, Y))

    # whatever sits in a masked slot cannot move the gradient
    wild = copy(Y)
    wild[2, 1:10] .= 1.0e6
    Test.@test weights_of(grad(masked, wild)) ≈ base atol = 1e-12
end

Test.@testset "A fitted network survives a round trip and predicts the same thing" begin
    # the store keeps the model beside its weights, so what comes back is callable without the caller
    # remembering how it was built
    X, Y, valid, kinds, counts, fspec, tspec = synthetic()
    model = MLCD.build_column_transformer(fspec, tspec; d_model = 8, layers = 1, heads = 2)
    ps, st = Lux.setup(Random.MersenneTwister(12), model)

    profile = reshape(X, size(X, 1), 1, size(X, 2))       # one level, many columns
    level = trues(1, size(X, 2))
    before, _ = model((profile, level), ps, st)

    mktempdir() do root
        dir = MLCD.Artifacts.save(joinpath(root, "t"), fspec, tspec, model, (; ps, st))
        back = MLCD.Artifacts.load(dir)
        after, _ = back.model((profile, level), back.weights.ps, back.weights.st)
        Test.@test after ≈ before rtol = 1e-12
        Test.@test back.fspec.groups == collect(fspec.groups)
    end
end

Test.@testset "A diverged run stops instead of reporting a fitted model" begin
    X, Y, valid, kinds, counts, fspec, tspec = synthetic()
    model = MLCD.build_model(fspec, tspec; hidden = [8])

    # both likelihoods are clamped so that no single row can make the loss infinite, which is why a
    # merely large learning rate does not trigger this. What does is a prediction that is not a
    # number at all, and continuing from there would report a model whose parameters are all NaN.
    poisoned = copy(X)
    poisoned[1, 1] = NaN
    Test.@test_throws Exception MLCD.train_model(
        model, poisoned, Y, valid, kinds, counts; ad = Lux.AutoZygote(), epochs = 1, batchsize = 8,
        rng = Random.MersenneTwister(2))

    Test.@test_throws ArgumentError MLCD.train_model(
        model, X, Y, valid, kinds, counts; ad = Lux.AutoZygote(), epochs = 0)
    Test.@test_throws ArgumentError MLCD.train_model(
        model, X, Y, valid, kinds, counts; ad = Lux.AutoZygote(), batchsize = 0)
end
