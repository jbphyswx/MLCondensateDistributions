using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Lux: Lux
using Random: Random
using Zygote: Zygote
using Test: Test

const Ext = Base.get_extension(MLCD, :MLCondensateDistributionsLuxExt)

fspec() = MLCD.Features.FeatureSpec((:Q1, :rh, :log_p, :log_dx))
tspec() = MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :sigma_qc, :r_w_qc))

"A batch of columns: four levels, three columns, the last of which is two levels short."
function column_batch(; seed = 1, nlevels = 4, ncolumns = 3)
    rng = Random.MersenneTwister(seed)
    features = randn(rng, Float32, length(fspec().groups), nlevels, ncolumns)
    level = trues(nlevels, ncolumns)
    level[3:4, ncolumns] .= false
    return (features, level)
end

Test.@testset "A column transformer is sized by the specs" begin
    spec_in, spec_out = fspec(), tspec()
    model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 2, heads = 4)
    rng = Random.MersenneTwister(2)
    ps, st = Lux.setup(rng, model)

    features, level = column_batch()
    y, _ = model((features, level), ps, st)
    Test.@test size(y) == (length(spec_out.targets), size(features, 2), size(features, 3))
    Test.@test all(isfinite, y)

    # a different choice of inputs or outputs needs no change to the model code
    wide = MLCD.build_column_transformer(MLCD.Features.FeatureSpec((:Q1, :rh)),
                                         MLCD.Targets.TargetSpec((:r_w_qc,));
                                         d_model = 8, layers = 1, heads = 2)
    ps2, st2 = Lux.setup(rng, wide)
    y2, _ = wide((randn(rng, Float32, 2, 4, 3), trues(4, 3)), ps2, st2)
    Test.@test size(y2) == (1, 4, 3)

    Test.@test_throws ArgumentError MLCD.build_column_transformer(spec_in, spec_out;
                                                                  d_model = 10, heads = 4)
end

Test.@testset "Every level's output stays inside its target's range" begin
    model = MLCD.build_column_transformer(fspec(), tspec(); d_model = 16, layers = 1, heads = 4)
    rng = Random.MersenneTwister(3)
    ps, st = Lux.setup(rng, model)
    features, level = column_batch()
    y, _ = model((features .* 20, level), ps, st)      # large inputs, to push the raw outputs far out

    Test.@test all(0 .<= y[1, :, :] .<= 1)
    Test.@test all(y[2, :, :] .>= 0)
    Test.@test all(-1 .<= y[3, :, :] .<= 1)
end

Test.@testset "A padded level cannot influence a real one" begin
    # a short column is short because those levels were never reduced; attending to them would let the
    # answer depend on slots invented to square the block
    model = MLCD.build_column_transformer(fspec(), tspec(); d_model = 16, layers = 2, heads = 4)
    rng = Random.MersenneTwister(4)
    ps, st = Lux.setup(rng, model)
    features, level = column_batch()

    wild = copy(features)
    wild[:, 3:4, 3] .= 1.0f6                            # nonsense in the padded slots
    base, _ = model((features, level), ps, st)
    moved, _ = model((wild, level), ps, st)

    Test.@test base[:, 1:2, 3] ≈ moved[:, 1:2, 3] rtol = 1e-5
    # and the other columns are untouched by it too
    Test.@test base[:, :, 1:2] ≈ moved[:, :, 1:2] rtol = 1e-5
end

Test.@testset "A causal column sees only the levels below it" begin
    spec_in, spec_out = fspec(), tspec()
    rng = Random.MersenneTwister(5)
    model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1, heads = 4,
                                          causal = true)
    ps, st = Lux.setup(rng, model)
    features = randn(rng, Float32, length(spec_in.groups), 4, 1)
    level = trues(4, 1)

    changed = copy(features)
    changed[:, 4, 1] .+= 5.0f0                          # disturb the top level only
    base, _ = model((features, level), ps, st)
    after, _ = model((changed, level), ps, st)

    # levels below it are unaffected, which is what makes a bottom-up rollout well posed
    Test.@test base[:, 1:3, 1] ≈ after[:, 1:3, 1] rtol = 1e-5
    Test.@test !isapprox(base[:, 4, 1], after[:, 4, 1]; rtol = 1e-5)

    # the bidirectional model is not causal, and the same disturbance does reach downward
    bidirectional = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1,
                                                  heads = 4)
    psb, stb = Lux.setup(rng, bidirectional)
    Test.@test !isapprox(first(bidirectional((features, level), psb, stb))[:, 1:3, 1],
                         first(bidirectional((changed, level), psb, stb))[:, 1:3, 1]; rtol = 1e-5)
end

Test.@testset "The gradient reaches every block" begin
    model = MLCD.build_column_transformer(fspec(), tspec(); d_model = 16, layers = 2, heads = 4)
    rng = Random.MersenneTwister(6)
    ps, st = Lux.setup(rng, model)
    features, level = column_batch()

    g = Zygote.gradient(p -> sum(first(model((features, level), p, st))), ps)[1]
    Test.@test any(!iszero, vec(g.tokenise.weight))
    Test.@test any(!iszero, vec(g.blocks.layer_1.attention.q_proj.weight))
    Test.@test any(!iszero, vec(g.blocks.layer_2.attention.q_proj.weight))
    Test.@test all(isfinite, vec(g.tokenise.weight))
end

Test.@testset "A column transformer trains through the same loop as a pointwise model" begin
    # one training loop, not two: a column batch differs from a row batch only in how the samples are
    # laid out, and the sample axis is the last in both
    spec_in, spec_out = fspec(), tspec()
    rng = Random.MersenneTwister(7)
    nlevels, ncolumns = 4, 40
    features = randn(rng, Float32, length(spec_in.groups), nlevels, ncolumns)
    level = trues(nlevels, ncolumns)
    level[4, 1:10] .= false                            # a tenth of the columns are a level short

    counts = Float32.(rand(rng, 50:2000, nlevels, ncolumns))
    targets = zeros(Float32, length(spec_out.targets), nlevels, ncolumns)
    targets[1, :, :] .= round.(rand(rng, Float32, nlevels, ncolumns) .* counts) ./ counts
    targets[2, :, :] .= 0.5f0 .+ rand(rng, Float32, nlevels, ncolumns)
    targets[3, :, :] .= 2 .* rand(rng, Float32, nlevels, ncolumns) .- 1
    valid = repeat(reshape(level, 1, nlevels, ncolumns), length(spec_out.targets), 1, 1)

    model = MLCD.build_column_transformer(spec_in, spec_out; d_model = 16, layers = 1, heads = 4)
    out = MLCD.train_model(model, features, targets, valid, MLCD.Targets.target_kinds(spec_out),
                           counts; ad = Lux.AutoZygote(), epochs = 12, batchsize = 16,
                           lr = 3.0f-3, rng = Random.MersenneTwister(7), observed = level)

    Test.@test length(out.history) == 12
    Test.@test all(isfinite, out.history)
    Test.@test out.history[end] < out.history[1]

    # the fitted model still produces columns of the right shape, bounded per target kind
    y, _ = model((features, level), out.parameters, out.states)
    Test.@test size(y) == (length(spec_out.targets), nlevels, ncolumns)
    Test.@test all(0 .<= y[1, :, :] .<= 1)
    Test.@test all(y[2, :, :] .>= 0)

    # a batch whose sample count disagrees with the features is refused
    Test.@test_throws DimensionMismatch MLCD.train_model(
        model, features, targets, valid, MLCD.Targets.target_kinds(spec_out), counts[:, 1:5];
        ad = Lux.AutoZygote(), epochs = 1, observed = level)
end

Test.@testset "The attention mask marks exactly the levels that hold a row" begin
    level = trues(4, 3)
    level[3:4, 3] .= false
    mask = Ext.attention_mask(level, false)
    Test.@test size(mask) == (4, 4, 1, 3)
    # a key is attendable for every query exactly when that level holds a row
    for c in 1:3, q in 1:4
        Test.@test mask[:, q, 1, c] == level[:, c]
    end

    # causality is folded into the same mask, because the attention will not take both
    causal = Ext.attention_mask(level, true)
    for c in 1:3, q in 1:4, k in 1:4
        Test.@test causal[k, q, 1, c] == (level[k, c] && k <= q)
    end
end
