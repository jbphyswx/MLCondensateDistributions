using LinearAlgebra: LinearAlgebra
using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Random: Random
using Statistics: Statistics
using Test: Test

const Pa = MLCD.Partial

"A joint whose conditional is known in closed form, so the draws have something to be checked against."
known_joint() = Pa.GaussianConditional(
    [1.0, 2.0, 3.0],
    [2.0 0.5 0.3
     0.5 1.0 0.2
     0.3 0.2 1.5])

Test.@testset "Draws match the conditional the joint implies" begin
    gc = known_joint()
    x = [0.0, 2.7, 2.1]                       # the first entry is absent and its value ignored
    observed = [false, true, true]

    absent, present = [1], [2, 3]
    gain = gc.covariance[absent, present] / gc.covariance[present, present]
    want_mean = gc.mean[absent] + gain * (x[present] - gc.mean[present])
    want_var = (gc.covariance[absent, absent] - gain * gc.covariance[absent, present]')[1, 1]

    draws = Pa.conditional_draws(Random.MersenneTwister(1), gc, x, observed, 200_000)
    Test.@test size(draws) == (3, 200_000)
    # the observed entries are this row's own, in every draw: nothing is resampled that was measured
    Test.@test all(draws[2, :] .== 2.7)
    Test.@test all(draws[3, :] .== 2.1)

    Test.@test Statistics.mean(draws[1, :]) ≈ want_mean[1] atol = 4 * sqrt(want_var / 200_000)
    Test.@test Statistics.var(draws[1, :]) ≈ want_var rtol = 0.02
end

Test.@testset "A row observing everything is returned unchanged" begin
    gc = known_joint()
    x = [0.4, -1.2, 5.0]
    draws = Pa.conditional_draws(Random.MersenneTwister(2), gc, x, [true, true, true], 7)
    Test.@test draws == repeat(x, 1, 7)
end

Test.@testset "Averaging a linear model over draws is exactly its marginal" begin
    # the property that makes this the reference path: for a linear model the marginal is the model at
    # the conditional mean, so the Monte-Carlo average converges to it rather than to something else.
    # It is the loss applied to the average prediction, not the average of losses, that fits a marginal
    gc = known_joint()
    w = [0.7, -1.3, 0.45]
    x = [0.0, 2.7, 2.1]
    observed = [false, true, true]

    absent, present = [1], [2, 3]
    gain = gc.covariance[absent, present] / gc.covariance[present, present]
    exact = copy(x)
    exact[absent] = gc.mean[absent] + gain * (x[present] - gc.mean[present])

    draws = Pa.conditional_draws(Random.MersenneTwister(3), gc, x, observed, 400_000)
    Test.@test Statistics.mean(w' * draws) ≈ w' * exact rtol = 5e-3
end

Test.@testset "The joint is fitted only on rows that observe everything" begin
    rng = Random.MersenneTwister(4)
    truth = known_joint()
    factor = LinearAlgebra.cholesky(LinearAlgebra.Symmetric(truth.covariance)).L
    n = 40_000
    X = truth.mean .+ factor * randn(rng, 3, n)

    observed = trues(3, n)
    # the incomplete half carries nonsense in the unobserved feature; it must not reach the fit
    observed[1, 1:(n ÷ 2)] .= false
    X[1, 1:(n ÷ 2)] .= 1.0e6

    gc = Pa.fit_conditional(X, observed)
    Test.@test length(Pa.complete_columns(observed)) == n ÷ 2
    Test.@test gc.mean ≈ truth.mean atol = 0.05
    Test.@test gc.covariance ≈ truth.covariance atol = 0.05
end

Test.@testset "A fit with too few complete rows is refused rather than singular" begin
    observed = trues(3, 2)
    Test.@test_throws ArgumentError Pa.fit_conditional(randn(3, 2), observed)

    # and a feature that never varies among the complete rows leaves the joint invertible
    X = randn(Random.MersenneTwister(5), 3, 500)
    X[3, :] .= 1.5
    gc = Pa.fit_conditional(X, trues(3, 500))
    Test.@test all(isfinite, gc.covariance)
    draws = Pa.conditional_draws(Random.MersenneTwister(6), gc, X[:, 1], [true, true, false], 100)
    Test.@test all(isfinite, draws)
end
