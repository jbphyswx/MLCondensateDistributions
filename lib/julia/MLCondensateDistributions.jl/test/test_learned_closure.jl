using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Random: Random
using Test: Test

const Cl = MLCD.Closures
const LC = MLCD.LearnedClosures

"A row far from the ceiling, so the condensate bound is slack and the anchor governs."
cloudy_input(; sbar = 2.0e-5, sigma_s = 1.0e-4, sk = 0.8, qc = 1.0e-3) =
    (sbar = sbar, sigma_s = sigma_s, skewness_s = sk, mean_qc = qc, features = [0.0])

Test.@testset "An uncorrected learned closure is the closure it anchors on" begin
    # the correctness gate: a learned closure that cannot reproduce its own baseline is broken, and
    # the comparison against the literature is then meaningless
    for anchor in (Cl.SommeriaDeardorff(), Cl.Larson2001(), Cl.Naumann2013())
        c = LC.NNClosure(anchor, _ -> 0.0; q_threshold = 1.0e-6)
        for sbar in (-3.0e-4, -5.0e-5, 0.0, 4.0e-5, 2.0e-4), sk in (-1.5, -0.4, 0.0, 0.4, 1.5)
            input = cloudy_input(; sbar = sbar, sk = sk)
            want = Cl.evaluate(anchor, input)
            got = Cl.evaluate(c, input)
            Test.@test got.cloud_fraction ≈ want.cloud_fraction rtol = 1e-12
            Test.@test got.ql ≈ want.ql rtol = 1e-12
            Test.@test got.deficit_shift == 0.0
        end
    end
end

Test.@testset "A correction moves the answer, and only through the deficit" begin
    anchor = Cl.SommeriaDeardorff()
    input = cloudy_input()
    base = Cl.evaluate(LC.NNClosure(anchor, _ -> 0.0; q_threshold = 1.0e-6), input)
    up = Cl.evaluate(LC.NNClosure(anchor, _ -> 1.0; q_threshold = 1.0e-6), input)
    down = Cl.evaluate(LC.NNClosure(anchor, _ -> -1.0; q_threshold = 1.0e-6), input)

    Test.@test up.cloud_fraction > base.cloud_fraction > down.cloud_fraction
    Test.@test up.deficit_shift > 0 > down.deficit_shift
    # the shifted deficit is what the anchor was evaluated at, so the two agree by construction
    Test.@test up.cloud_fraction ≈
               Cl.evaluate(anchor, merge(input, (sbar = up.Q1 * input.sigma_s,))).cloud_fraction rtol = 1e-12
end

Test.@testset "The condensate ceiling binds however large the correction" begin
    anchor = Cl.SommeriaDeardorff()
    thresh = 1.0e-6
    # a cell holding a quarter of the threshold cannot be more than a quarter cloudy, whatever the
    # network says, because the cloudy samples alone would hold more condensate than the cell has
    input = cloudy_input(; sbar = 1.0e-3, qc = thresh / 4)
    for raw in (-50.0, -1.0, 0.0, 1.0, 50.0)
        out = Cl.evaluate(LC.NNClosure(anchor, _ -> raw; q_threshold = thresh), input)
        Test.@test out.cloud_fraction <= 0.25 + 1e-12
    end

    rng = Random.MersenneTwister(3)
    for _ in 1:20_000
        qc = exp(12 * rand(rng) - 16)
        raw = 20 * rand(rng) - 10
        out = Cl.evaluate(LC.NNClosure(anchor, _ -> raw; q_threshold = thresh),
                          cloudy_input(; sbar = 2.0e-4 * (rand(rng) - 0.5), qc = qc))
        Test.@test 0 <= out.cloud_fraction <= min(1.0, qc / thresh) + 1e-12
    end
end

Test.@testset "A learned closure declares what it reads and refuses what it lacks" begin
    c = LC.NNClosure(Cl.Naumann2013(), _ -> 0.0; q_threshold = 1.0e-6)
    reads = Cl.required_inputs(c)
    # everything the anchor needs, plus the condensate the ceiling needs and the features it reads
    Test.@test issubset(Cl.required_inputs(Cl.Naumann2013()), reads)
    Test.@test :mean_qc in reads && :features in reads
    Test.@test length(reads) == length(unique(reads))

    Test.@test !Cl.can_evaluate(c, (sbar = 1.0e-5, sigma_s = 1.0e-4))
    err = try
        Cl.evaluate(c, (sbar = 1.0e-5, sigma_s = 1.0e-4, skewness_s = 0.3))
        nothing
    catch e
        e
    end
    Test.@test err isa ArgumentError
    Test.@test occursin("mean_qc", err.msg) && occursin("features", err.msg)
end
