using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Random: Random
using Statistics: Statistics
using Test: Test

const Co = MLCD.Constraints

Test.@testset "The cloud-fraction ceiling is the bound the sample set implies" begin
    thresh = 1.0e-6

    # a cell with no condensate is not cloudy, reached as a limit rather than by a branch
    Test.@test Co.cloud_fraction_ceiling(0.0, thresh) == 0.0
    Test.@test Co.cloud_fraction_ceiling(thresh / 4, thresh) == 0.25
    # and plenty of condensate permits an overcast cell, never more than one
    Test.@test Co.cloud_fraction_ceiling(1.0e-3, thresh) == 1.0

    # the bound is what the definition of the cloudy set gives: mean_qc >= C * threshold
    rng = Random.MersenneTwister(4)
    for _ in 1:10_000
        qc = exp(10 * rand(rng) - 14)
        C = Co.cloud_fraction_ceiling(qc, thresh)
        Test.@test 0 <= C <= 1
        Test.@test qc >= C * thresh - eps(qc)
    end
end

Test.@testset "The condensate variance floor is attained, not merely respected" begin
    thresh = 0.0
    qc, C = 2.0e-4, 0.5
    # with a vanishing threshold the bound is qc^2 (1 - C) / C, attained by condensate uniform over
    # the cloudy area: a cell half full of 2 qc and half empty
    Test.@test Co.condensate_variance_floor(qc, C, thresh) ≈ qc^2 * (1 - C) / C rtol = 1e-12

    uniform = [fill(2 * qc, 500); zeros(500)]
    Test.@test Statistics.mean(uniform) ≈ qc
    population_variance = Statistics.mean(abs2, uniform .- Statistics.mean(uniform))
    Test.@test population_variance ≈ Co.condensate_variance_floor(qc, C, thresh) rtol = 1e-12

    # an overcast cell may be perfectly uniform, so nothing is required of its spread
    Test.@test Co.condensate_variance_floor(qc, 1.0, thresh) ≈ 0.0 atol = 1e-30
    # and a cloud fraction of zero leaves the bound with nothing to say
    Test.@test Co.condensate_variance_floor(qc, 0.0, thresh) == 0.0
end

Test.@testset "No sample of a bounded cell can fall below the variance floor" begin
    # draw real populations and check the floor is a lower bound on what they can produce
    rng = Random.MersenneTwister(11)
    thresh = 1.0e-6
    for _ in 1:2000
        n = 200
        k = rand(rng, 1:n)
        cloudy = thresh .+ exp.(6 .* rand(rng, k) .- 12)
        clear = rand(rng, n - k) .* thresh
        field = vcat(cloudy, clear)

        qc = Statistics.mean(field)
        C = k / n
        observed = Statistics.mean(abs2, field .- qc)
        Test.@test observed >= Co.condensate_variance_floor(qc, C, thresh) - 1e-18
    end
end

Test.@testset "A zero correction reproduces the closure it anchors on" begin
    # this is what makes the anchored form comparable with the published closure: an untrained
    # network is the closure, not an approximation of it
    for Q1 in (-6.0, -1.3, 0.0, 0.7, 4.2)
        Test.@test Co.anchored_deficit(Q1, 0.0) == Q1
    end
end

Test.@testset "The corrected deficit never decreases in the deficit" begin
    # cloud fraction must not fall as a cell approaches saturation, and that holds here for every
    # network output rather than for the ones training happens to find
    rng = Random.MersenneTwister(7)
    for _ in 1:200_000
        Q1 = 40 * rand(rng) - 20
        raw = 40 * rand(rng) - 20          # unbounded, as a network's output is
        h = 1e-5
        lo = Co.anchored_deficit(Q1 - h, raw)
        hi = Co.anchored_deficit(Q1 + h, raw)
        Test.@test hi >= lo - 1e-9
    end
end

Test.@testset "A predicted pair of correlations describes a field that could exist" begin
    # unit diagonal, so the matrix is positive semi-definite exactly when every entry is in [-1, 1]
    # and the determinant is non-negative
    det3(a, b, c) = 1 + 2 * a * b * c - a^2 - b^2 - c^2

    rng = Random.MersenneTwister(21)
    worst = 0.0
    for _ in 1:200_000
        r_uv = 2 * rand(rng) - 1
        r_uc, r_vc = Co.realisable_correlations(r_uv, 12 * rand(rng) - 6, 12 * rand(rng) - 6)
        Test.@test -1 <= r_uc <= 1
        Test.@test -1 <= r_vc <= 1
        worst = min(worst, det3(r_uv, r_uc, r_vc))
    end
    Test.@test worst >= -1e-12

    # the pair a network would happily emit unbounded, and which no field can produce
    Test.@test det3(-0.9, 0.9, 0.9) < 0
    # the parameterisation reaches the edge of what is attainable, so nothing admissible is excluded
    edge_lo = Co.realisable_correlations(-0.9, atanh(0.9), -40.0)
    edge_hi = Co.realisable_correlations(-0.9, atanh(0.9), 40.0)
    Test.@test det3(-0.9, edge_lo...) ≈ 0 atol = 1e-9
    Test.@test det3(-0.9, edge_hi...) ≈ 0 atol = 1e-9
    Test.@test edge_lo[2] < edge_hi[2]
end

Test.@testset "A constrained column integrates to what it was told to" begin
    rng = Random.MersenneTwister(31)
    levels, columns = 6, 40
    values = abs.(randn(rng, levels, columns))
    weights = 0.5 .+ rand(rng, levels, columns)
    target = 2 .* rand(rng, columns)

    scaled = Co.scale_to_integral(values, weights, target)
    Test.@test size(scaled) == size(values)
    Test.@test vec(sum(weights .* scaled; dims = 1)) ≈ target rtol = 1e-12
    # the amplitude is set, the shape the network predicted survives
    Test.@test all(scaled .>= 0)
    for c in 1:columns
        Test.@test scaled[:, c] ./ values[:, c] ≈ fill(scaled[1, c] / values[1, c], levels) rtol = 1e-12
    end
end

Test.@testset "A column that integrates to nothing is left alone" begin
    # scaling cannot reach a non-zero target from a zero profile, and inventing a vertical
    # distribution to hit one would fabricate the very thing the constraint is meant to pin down
    values = zeros(4, 3)
    values[:, 2] .= [1.0, 2.0, 0.0, 1.0]
    weights = ones(4, 3)
    target = [5.0, 8.0, 0.0]

    scaled = Co.scale_to_integral(values, weights, target)
    Test.@test all(iszero, scaled[:, 1])
    Test.@test sum(scaled[:, 2]) ≈ 8.0 rtol = 1e-12
    Test.@test all(iszero, scaled[:, 3])

    Test.@test_throws DimensionMismatch Co.scale_to_integral(values, ones(2, 3), target)
    Test.@test_throws DimensionMismatch Co.scale_to_integral(values, weights, [1.0])
end

Test.@testset "The correction vanishes far from saturation" begin
    # so the closure's own dry and saturated limits survive training untouched
    Test.@test Co.correction_window(0.0) == 1.0
    Test.@test Co.correction_window(40.0) < 1e-20
    Test.@test Co.anchored_deficit(40.0, 20.0) ≈ 40.0 rtol = 1e-12
    Test.@test Co.anchored_deficit(-40.0, -20.0) ≈ -40.0 rtol = 1e-12

    # and the bound on the correction is the one the monotonicity proof needs
    slope(Q1) = (Co.correction_window(Q1 + 1e-6) - Co.correction_window(Q1 - 1e-6)) / 2e-6
    worst = maximum(abs(slope(Q1)) for Q1 in range(-20, 20; length = 20_001))
    Test.@test Co.MAX_CORRECTION * worst <= 1 + 1e-6
end
