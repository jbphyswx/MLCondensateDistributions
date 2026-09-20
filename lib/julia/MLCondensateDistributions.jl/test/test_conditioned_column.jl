using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Lux: Lux
using Random: Random
using Zygote: Zygote
using Test: Test

const Cxx = MLCD.Columns

cond_fspec() = MLCD.Features.FeatureSpec((:Q1, :rh, :log_p, :log_dx))
cond_tspec() = MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :sigma_qc))

function profile_batch(; seed = 1, nlevels = 5, ncolumns = 6)
    rng = Random.MersenneTwister(seed)
    profile = randn(rng, Float32, length(cond_fspec().groups), nlevels, ncolumns)
    targets = abs.(randn(rng, Float32, length(cond_tspec().targets), nlevels, ncolumns))
    level = trues(nlevels, ncolumns)
    level[nlevels, ncolumns] = false
    return (profile, targets, level)
end

Test.@testset "The level below's state is shifted in, with a boundary for the lowest" begin
    _, targets, _ = profile_batch()
    below = Cxx.previous_level(targets; boundary = 0.25f0)

    Test.@test size(below) == size(targets)
    # the lowest level has nothing beneath it, so it reads the boundary
    Test.@test all(below[:, 1, :] .== 0.25f0)
    # and every other level reads the one below it
    Test.@test below[:, 2:end, :] == targets[:, 1:(end - 1), :]

    profile, targets, _ = profile_batch()
    joined = Cxx.with_previous_level(profile, targets)
    Test.@test size(joined, 1) == size(profile, 1) + size(targets, 1)
    Test.@test joined[1:size(profile, 1), :, :] == profile
    Test.@test_throws DimensionMismatch Cxx.with_previous_level(profile, targets[:, 1:2, :])
end

Test.@testset "Each conditioning is a different architecture, all one call" begin
    spec_in, spec_out = cond_fspec(), cond_tspec()
    profile, targets, level = profile_batch()
    rng = Random.MersenneTwister(2)

    for conditioning in (:markov, :history)
        model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1,
                                              heads = 4, conditioning = conditioning)
        ps, st = Lux.setup(rng, model)
        input = Cxx.with_previous_level(profile, targets)
        y, _ = model((input, level), ps, st)
        Test.@test size(y) == (length(spec_out.targets), size(profile, 2), size(profile, 3))
        Test.@test all(isfinite, y)
        Test.@test all(0 .<= y[1, :, :] .<= 1)         # the kind bounds still hold
        Test.@test all(y[2, :, :] .>= 0)
    end

    Test.@test_throws ArgumentError MLCD.build_column_transformer(spec_in, spec_out;
                                                                  conditioning = :nonsense)
end

Test.@testset "A conditioned level cannot read the state above it" begin
    # the whole point of the causal side: level k is conditioned on what is below, never on its own
    # future answer, or the rollout it is trained for would be reading something it will not have
    spec_in, spec_out = cond_fspec(), cond_tspec()
    profile, targets, level = profile_batch(; ncolumns = 1)
    level = trues(size(profile, 2), 1)
    rng = Random.MersenneTwister(3)

    for conditioning in (:markov, :history)
        model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1,
                                              heads = 4, conditioning = conditioning)
        ps, st = Lux.setup(rng, model)

        disturbed = copy(targets)
        disturbed[:, 4:end, :] .+= 3.0f0               # change the states at and above level 4
        base, _ = model((Cxx.with_previous_level(profile, targets), level), ps, st)
        moved, _ = model((Cxx.with_previous_level(profile, disturbed), level), ps, st)

        # levels 1..4 read states below level 4 only, so they cannot have moved
        Test.@test base[:, 1:4, :] ≈ moved[:, 1:4, :] rtol = 1e-5
        Test.@test !isapprox(base[:, 5, :], moved[:, 5, :]; rtol = 1e-5)
    end
end

Test.@testset "A rollout fed the truth reproduces the teacher-forced pass" begin
    # the rollout and the training pass must be the same function of the same inputs, or a model would
    # be judged on something other than what it was fitted to
    spec_in, spec_out = cond_fspec(), cond_tspec()
    profile, targets, level = profile_batch()
    rng = Random.MersenneTwister(4)

    for conditioning in (:markov, :history)
        model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1,
                                              heads = 4, conditioning = conditioning)
        ps, st = Lux.setup(rng, model)

        free = MLCD.rollout(model, profile, level, ps, st;
                            n_targets = length(spec_out.targets))
        Test.@test size(free) == (length(spec_out.targets), size(profile, 2), size(profile, 3))
        Test.@test all(isfinite, free)

        # feeding the rollout's own answers back as truth reproduces it in one pass
        forced, _ = model((Cxx.with_previous_level(profile, free), level), ps, st)
        Test.@test forced ≈ free rtol = 1e-5

        # and the truth-fed pass differs from the free run, which is the exposure the rollout exists
        # to measure
        teacher, _ = model((Cxx.with_previous_level(profile, targets), level), ps, st)
        Test.@test !isapprox(teacher, free; rtol = 1e-3)
    end
end

Test.@testset "A conditioned model trains through the ordinary loop" begin
    spec_in, spec_out = cond_fspec(), cond_tspec()
    rng = Random.MersenneTwister(5)
    nlevels, ncolumns = 4, 48
    profile = randn(rng, Float32, length(spec_in.groups), nlevels, ncolumns)
    level = trues(nlevels, ncolumns)
    counts = Float32.(rand(rng, 50:2000, nlevels, ncolumns))
    targets = vcat(reshape(round.(rand(rng, Float32, nlevels, ncolumns) .* counts) ./ counts,
                           1, nlevels, ncolumns),
                   reshape(0.5f0 .+ rand(rng, Float32, nlevels, ncolumns), 1, nlevels, ncolumns))
    valid = trues(length(spec_out.targets), nlevels, ncolumns)

    model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1, heads = 4,
                                          conditioning = :history)
    # teacher forcing is exactly this: the true states shifted in, so one pass fits every level
    input = Cxx.with_previous_level(profile, targets)
    out = MLCD.train_model(model, input, targets, valid, MLCD.Targets.target_kinds(spec_out),
                           counts; ad = Lux.AutoZygote(), epochs = 10, batchsize = 16,
                           lr = 3.0f-3, rng = Random.MersenneTwister(5), observed = level)

    Test.@test length(out.history) == 10
    Test.@test all(isfinite, out.history)
    Test.@test out.history[end] < out.history[1]

    # and the fitted model still rolls out
    free = MLCD.rollout(model, profile, level, out.parameters, out.states;
                        n_targets = length(spec_out.targets))
    Test.@test all(isfinite, free)
    Test.@test all(0 .<= free[1, :, :] .<= 1)
end

Test.@testset "The gradient reaches the decoder and the encoder both" begin
    spec_in, spec_out = cond_fspec(), cond_tspec()
    profile, targets, level = profile_batch()
    model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1, heads = 4,
                                          conditioning = :history)
    ps, st = Lux.setup(Random.MersenneTwister(6), model)
    input = Cxx.with_previous_level(profile, targets)

    g = Zygote.gradient(p -> sum(first(model((input, level), p, st))), ps)[1]
    Test.@test any(!iszero, vec(g.tokenise.weight))
    Test.@test any(!iszero, vec(g.encoder.layer_1.attention.q_proj.weight))
    Test.@test any(!iszero, vec(g.decoder.layer_1.self.q_proj.weight))
    Test.@test any(!iszero, vec(g.decoder.layer_1.cross.q_proj.weight))
    Test.@test any(!iszero, vec(g.project_state.weight))
end
