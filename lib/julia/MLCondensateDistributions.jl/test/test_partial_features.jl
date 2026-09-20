using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Lux: Lux
using Random: Random
using Zygote: Zygote
using Test: Test

const Fe = MLCD.Features
const Ta = MLCD.Targets

fspec() = Fe.FeatureSpec((:Q1, :rh, :log_dx, :s_iw))
tspec() = Ta.TargetSpec((:cloud_fraction_fixed, :sigma_qc, :r_w_qc))

Test.@testset "A masked model reads the features and the mask" begin
    spec_in, spec_out = fspec(), tspec()
    model = MLCD.build_masked_model(spec_in, spec_out; hidden = [8, 8])
    rng = Random.MersenneTwister(1)
    ps, st = Lux.setup(rng, model)

    X = randn(rng, Float32, length(spec_in.groups), 16)
    observed = trues(size(X)...)
    y, _ = model((X, observed), ps, st)
    Test.@test size(y) == (length(spec_out.targets), 16)
    Test.@test all(isfinite, y)

    # the outputs stay inside the range each target's kind allows, as the unmasked model's do
    Test.@test all(0 .<= y[1, :] .<= 1)
    Test.@test all(y[2, :] .>= 0)
    Test.@test all(-1 .<= y[3, :] .<= 1)
end

Test.@testset "An absent feature contributes its placeholder, not its value" begin
    spec_in, spec_out = fspec(), tspec()
    model = MLCD.build_masked_model(spec_in, spec_out; hidden = [8])
    rng = Random.MersenneTwister(2)
    ps, st = Lux.setup(rng, model)

    X = randn(rng, Float32, length(spec_in.groups), 8)
    observed = trues(size(X)...)
    observed[2, :] .= false

    # whatever sits in an unobserved slot cannot change the answer: that is what makes a row with a
    # feature missing usable rather than a row that has to be dropped or filled in
    wild = copy(X)
    wild[2, :] .= 1.0f6
    Test.@test model((X, observed), ps, st)[1] ≈ model((wild, observed), ps, st)[1] rtol = 1e-6

    # and while it is observed, it does change the answer
    Test.@test !isapprox(model((X, trues(size(X)...)), ps, st)[1],
                         model((wild, trues(size(X)...)), ps, st)[1]; rtol = 1e-6)
end

Test.@testset "The placeholder is learned, not a statistic of the data" begin
    spec_in, spec_out = fspec(), tspec()
    model = MLCD.build_masked_model(spec_in, spec_out; hidden = [8])
    rng = Random.MersenneTwister(3)
    ps, st = Lux.setup(rng, model)

    Test.@test haskey(ps.layer_1, :absent)
    Test.@test length(ps.layer_1.absent) == length(spec_in.groups)
    Test.@test all(iszero, ps.layer_1.absent)

    X = randn(rng, Float32, length(spec_in.groups), 32)
    observed = trues(size(X)...)
    observed[3, :] .= false

    # a gradient reaches the placeholder of the absent feature, so training can move it
    g = Zygote.gradient(p -> sum(first(model((X, observed), p, st))), ps)[1]
    Test.@test !iszero(g.layer_1.absent[3])
    # and not the placeholders of features that were present, which were never used
    Test.@test iszero(g.layer_1.absent[1])
end

Test.@testset "A masked model trains through the training loop" begin
    # building a masked model that the training loop cannot feed would be machinery around something
    # that does not run, so the loop takes the mask too
    spec_in, spec_out = fspec(), tspec()
    rng = Random.MersenneTwister(5)
    n = 300                                    # not a multiple of the batch size
    X = randn(rng, Float32, length(spec_in.groups), n)
    counts = Float32.(rand(rng, 50:2000, n))
    Y = vcat((round.(rand(rng, Float32, n) .* counts) ./ counts)',   # a fraction: k out of n
             (0.5f0 .+ rand(rng, Float32, n))',                      # a positive spread
             (2 .* rand(rng, Float32, n) .- 1)')                     # a correlation in [-1, 1]
    valid = trues(size(Y)...)
    observed = trues(size(X)...)
    observed[2, 1:150] .= false                # half the rows are missing one feature

    model = MLCD.build_masked_model(spec_in, spec_out; hidden = [16, 16])
    out = MLCD.train_model(model, X, Y, valid, Ta.target_kinds(spec_out), counts;
                           ad = Lux.AutoZygote(), epochs = 20, batchsize = 128, lr = 3.0f-3,
                           rng = Random.MersenneTwister(5), observed = observed)

    Test.@test length(out.history) == 20
    Test.@test all(isfinite, out.history)
    Test.@test out.history[end] < out.history[1]

    # a mask whose shape disagrees with the features is refused rather than silently recycled
    Test.@test_throws DimensionMismatch MLCD.train_model(
        model, X, Y, valid, Ta.target_kinds(spec_out), counts;
        ad = Lux.AutoZygote(), epochs = 1, observed = observed[:, 1:10])
end

Test.@testset "The marginal is the average prediction, and the masked path is fitted to it" begin
    spec_in, spec_out = fspec(), tspec()
    rng = Random.MersenneTwister(6)
    nfeat = length(spec_in.groups)
    X = randn(rng, Float32, nfeat, 256)
    observed = trues(size(X)...)
    sampler = MLCD.Partial.fit_conditional(X, observed)
    pattern = [true, false, true, true]          # the second feature is what a source cannot supply

    model = MLCD.build_masked_model(spec_in, spec_out; hidden = [8])
    ps, st = Lux.setup(rng, model)

    # more draws is a better estimate of the same quantity, so two large counts agree closely while a
    # single draw does not
    many = MLCD.marginal_prediction(model, ps, st, X, pattern, sampler, 400;
                                    rng = Random.MersenneTwister(1))
    also = MLCD.marginal_prediction(model, ps, st, X, pattern, sampler, 400;
                                    rng = Random.MersenneTwister(2))
    one = MLCD.marginal_prediction(model, ps, st, X, pattern, sampler, 1;
                                   rng = Random.MersenneTwister(3))
    Test.@test size(many) == (length(spec_out.targets), 256)
    Test.@test maximum(abs, many .- also) < maximum(abs, many .- one)

    # the consistency target carries no gradient: the marginal is what the masked path is fitted to,
    # not something that moves to meet it
    g = Zygote.gradient(p -> MLCD.consistency_loss(model, p, st, X, pattern, sampler, 8;
                                                   rng = Random.MersenneTwister(4)), ps)[1]
    Test.@test any(!iszero, vec(g.layer_2.weight))
    Test.@test all(isfinite, vec(g.layer_2.weight))

    # training on it reduces the gap between the masked path and the marginal it is distilled against
    before = MLCD.consistency_loss(model, ps, st, X, pattern, sampler, 64;
                                   rng = Random.MersenneTwister(5))
    opt = Lux.Optimisers.setup(Lux.Optimisers.Adam(1.0f-2), ps)
    for _ in 1:150
        grad = Zygote.gradient(p -> MLCD.consistency_loss(model, p, st, X, pattern, sampler, 8;
                                                          rng = Random.MersenneTwister(7)), ps)[1]
        opt, ps = Lux.Optimisers.update(opt, ps, grad)
    end
    after = MLCD.consistency_loss(model, ps, st, X, pattern, sampler, 64;
                                  rng = Random.MersenneTwister(5))
    Test.@test after < before
end

Test.@testset "A row missing a feature still trains the rest of the network" begin
    # the point of the whole mechanism: an incomplete source constrains what it does observe
    spec_in, spec_out = fspec(), tspec()
    model = MLCD.build_masked_model(spec_in, spec_out; hidden = [8])
    rng = Random.MersenneTwister(4)
    ps, st = Lux.setup(rng, model)

    X = randn(rng, Float32, length(spec_in.groups), 32)
    observed = trues(size(X)...)
    observed[2, :] .= false

    g = Zygote.gradient(p -> sum(first(model((X, observed), p, st))), ps)[1]
    reached = [any(!iszero, vec(l.weight)) for l in (g.layer_2, g.layer_3)]
    Test.@test all(reached)
end
