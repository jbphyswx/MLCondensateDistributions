using MLCondensateDistributions: MLCondensateDistributions as MLCD
using Test: Test

const Tr = MLCD.Training

Test.@testset "The binomial likelihood says what the data says" begin
    # it is minimised where the prediction equals the observed fraction, and nowhere else
    for (k, n) in ((25, 100), (1, 4), (0, 50), (990, 1000))
        best = k / n
        here = Tr.binomial_nll(best, k, n)
        for d in (-0.2, -0.05, -0.001, 0.001, 0.05, 0.2)
            p = best + d
            0 < p < 1 || continue
            Test.@test Tr.binomial_nll(p, k, n) > here
        end
    end

    # a success and a failure are the same statement seen from either side
    Test.@test Tr.binomial_nll(0.3, 25, 100) ≈ Tr.binomial_nll(0.7, 75, 100)

    # k = 0 and k = n are ordinary observations, not singularities: a cloud-free window is data
    Test.@test isfinite(Tr.binomial_nll(0.01, 0, 100))
    Test.@test isfinite(Tr.binomial_nll(0.99, 100, 100))
    # and a confident wrong answer is finite rather than infinite, so one row cannot destroy a batch
    Test.@test isfinite(Tr.binomial_nll(0.0, 50, 100))
    Test.@test isfinite(Tr.binomial_nll(1.0, 50, 100))
end

Test.@testset "A window of many samples outweighs one of few" begin
    # this is the property that dividing the likelihood by n would destroy, and the reason not to
    frac = 0.5
    err = 0.1
    small = Tr.binomial_nll(frac + err, frac * 4, 4) - Tr.binomial_nll(frac, frac * 4, 4)
    large = Tr.binomial_nll(frac + err, frac * 4000, 4000) - Tr.binomial_nll(frac, frac * 4000, 4000)

    # the same error on a window holding a thousand times more samples costs a thousand times more
    Test.@test large / small ≈ 1000 rtol = 1e-9
    Test.@test large > small

    # the same is true of a spread target, where n enters through the observation's variance instead
    v_small = Tr.sampling_variance(:spread, 1.0, 4)
    v_large = Tr.sampling_variance(:spread, 1.0, 4000)
    Test.@test v_small / v_large ≈ 1000 rtol = 1e-9
    Test.@test Tr.gaussian_chisq(1.1, 1.0, v_large) > Tr.gaussian_chisq(1.1, 1.0, v_small)
end

Test.@testset "Each statistic carries its own sampling law, read off the observation" begin
    # the error bar belongs to the measurement, so it is a function of the observed value and the
    # sample count and never of the prediction. A model guessing badly does not change how well the
    # window was measured.
    Test.@test Tr.sampling_variance(:spread, 2.0, 50) ≈ 4.0 / 100
    Test.@test Tr.sampling_variance(:spread, 2.0, 50) ≈ 4 * Tr.sampling_variance(:spread, 1.0, 50)
    Test.@test Tr.sampling_variance(:spread, -3.0, 8) > 0

    # a correlation is pinned down tightly as it approaches plus or minus one
    Test.@test Tr.sampling_variance(:correlation, 0.0, 100) ≈ 1 / 100
    Test.@test Tr.sampling_variance(:correlation, 0.99, 100) <
               Tr.sampling_variance(:correlation, 0.0, 100)

    # a floor keeps an observation of exactly zero from claiming infinite certainty, which would let
    # one row own the whole batch
    Test.@test Tr.sampling_variance(:spread, 0.0, 100) > 0
    Test.@test Tr.sampling_variance(:correlation, 1.0, 100) > 0

    # a fraction has an exact likelihood, so it has no Gaussian surrogate to ask for
    Test.@test_throws ArgumentError Tr.sampling_variance(:fraction, 0.5, 100)
    Test.@test_throws ArgumentError Tr.sampling_variance(:nonsense, 0.5, 100)

    # the Gaussian term is minimised at the truth
    v = Tr.sampling_variance(:spread, 1.0, 100)
    Test.@test Tr.gaussian_chisq(1.0, 1.0, v) < Tr.gaussian_chisq(1.05, 1.0, v)
    Test.@test Tr.gaussian_chisq(1.0, 1.0, v) < Tr.gaussian_chisq(0.95, 1.0, v)
end

"A batch with two targets of different kinds over rows of very different sample counts."
function batch()
    kinds = [:fraction, :correlation]
    counts = [10, 100, 1000]
    Y = [0.5 0.5 0.5; 0.2 0.2 0.2]
    Yhat = [0.4 0.4 0.4; 0.3 0.3 0.3]
    return (Yhat, Y, trues(2, 3), kinds, counts)
end

Test.@testset "The batch is normalised so the two families are comparable" begin
    Yhat, Y, valid, kinds, counts = batch()
    out = Tr.total_loss(Yhat, Y, valid, kinds, counts)

    # a fraction target is normalised by the samples its rows held, not by how many rows there were
    expect_frac = sum(Tr.binomial_nll(0.4, 0.5 * n, n) for n in counts) / sum(counts)
    Test.@test out.per_target[1] ≈ expect_frac atol = 1e-12

    # the others already hold n inside the standard error, so they divide by the row count
    expect_corr = sum(Tr.gaussian_chisq(0.3, 0.2, Tr.sampling_variance(:correlation, 0.2, n))
                      for n in counts) / 3
    Test.@test out.per_target[2] ≈ expect_corr atol = 1e-12

    Test.@test out.loss ≈ expect_frac + expect_corr atol = 1e-12
    Test.@test out.contributions ≈ [expect_frac, expect_corr] atol = 1e-12

    # a weight scales exactly one target's contribution and nothing else
    w = Tr.total_loss(Yhat, Y, valid, kinds, counts; weights = [3.0, 1.0])
    Test.@test w.per_target ≈ out.per_target atol = 1e-12
    Test.@test w.loss ≈ 3 * expect_frac + expect_corr atol = 1e-12
end

Test.@testset "An invalid entry is skipped, not imputed and not penalised" begin
    Yhat, Y, valid, kinds, counts = batch()
    full = Tr.total_loss(Yhat, Y, valid, kinds, counts)

    # drop the largest window from the fraction target
    valid[1, 3] = false
    cut = Tr.total_loss(Yhat, Y, valid, kinds, counts)

    # a fraction's denominator is the samples it kept, so dropping a row changes both sums
    expect = sum(Tr.binomial_nll(0.4, 0.5 * n, n) for n in counts[1:2]) / sum(counts[1:2])
    Test.@test cut.per_target[1] ≈ expect atol = 1e-12
    Test.@test cut.per_target[1] != full.per_target[1]
    # and the other target is untouched
    Test.@test cut.per_target[2] ≈ full.per_target[2] atol = 1e-15

    # whatever is in an invalid slot is ignored, so a wild value there cannot move the loss
    Yhat[1, 3] = 1.0e6
    Y[1, 3] = -5.0
    Test.@test Tr.total_loss(Yhat, Y, valid, kinds, counts).loss ≈ cut.loss atol = 1e-15
end

Test.@testset "A target with nothing to learn from reports so, rather than reporting success" begin
    Yhat, Y, valid, kinds, counts = batch()
    valid[2, :] .= false
    out = Tr.total_loss(Yhat, Y, valid, kinds, counts)

    # NaN, not zero: zero would read as a target that fitted perfectly
    Test.@test isnan(out.per_target[2])
    Test.@test out.contributions[2] == 0
    Test.@test isfinite(out.loss)
    Test.@test out.loss ≈ out.contributions[1] atol = 1e-15
end

Test.@testset "Shapes that disagree are refused" begin
    Yhat, Y, valid, kinds, counts = batch()
    Test.@test_throws DimensionMismatch Tr.total_loss(Yhat[:, 1:2], Y, valid, kinds, counts)
    Test.@test_throws DimensionMismatch Tr.total_loss(Yhat, Y, valid[:, 1:2], kinds, counts)
    Test.@test_throws DimensionMismatch Tr.total_loss(Yhat, Y, valid, [:fraction], counts)
    Test.@test_throws DimensionMismatch Tr.total_loss(Yhat, Y, valid, kinds, counts[1:2])
    Test.@test_throws DimensionMismatch Tr.total_loss(Yhat, Y, valid, kinds, counts; weights = [1.0])
end

Test.@testset "Skill metrics" begin
    y = [1.0, 2.0, 3.0, 4.0]
    Test.@test Tr.target_metrics(y, y).r2 ≈ 1
    Test.@test Tr.target_metrics(y, y).mse ≈ 0
    Test.@test Tr.target_metrics(y, y).n == 4

    m = Tr.target_metrics(y, y .+ 1)
    Test.@test m.mae ≈ 1
    Test.@test m.rmse ≈ 1
    Test.@test m.r2 < 1

    # predicting the mean explains none of the variance
    Test.@test Tr.target_metrics(y, fill(2.5, 4)).r2 ≈ 0 atol = 1e-12

    # a constant truth has no variance to explain, which is not a perfect fit
    Test.@test isnan(Tr.target_metrics(fill(3.0, 4), fill(3.0, 4)).r2)
    Test.@test Tr.target_metrics(Float64[], Float64[]).n == 0
    Test.@test_throws DimensionMismatch Tr.target_metrics(y, y[1:2])
end

Test.@testset "The loss reads the kinds a target spec declares" begin
    # the kinds are not a list kept in step by hand: they come from the target registry
    spec = MLCD.Targets.TargetSpec((:cloud_fraction_fixed, :sigma_qc, :r_w_qc))
    kinds = MLCD.Targets.target_kinds(spec)
    Test.@test kinds == [:fraction, :spread, :correlation]

    Yhat = [0.3 0.3; 1.0 1.0; 0.5 0.5]
    Y = [0.25 0.25; 1.1 1.1; 0.4 0.4]
    out = Tr.total_loss(Yhat, Y, trues(3, 2), kinds, [100, 100])
    Test.@test all(isfinite, out.per_target)
    Test.@test isfinite(out.loss)
end

Test.@testset "The vectorised path and the scalar formulas agree" begin
    # `loss` is what a training step differentiates and `target_loss` is where each formula is
    # written down. They are separate code, so they are checked against each other on every kind,
    # over sample counts spanning three orders of magnitude.
    kinds = [:fraction, :spread, :correlation]
    counts = [4, 137, 9000]
    Y = [0.25 0.5 0.75; 0.8 1.2 2.0; -0.9 0.1 0.95]
    Yhat = [0.3 0.45 0.9; 0.7 1.4 1.8; -0.5 0.3 0.99]
    valid = trues(3, 3)
    plan = Tr.LossPlan(kinds)

    for i in 1:3, j in 1:3
        one_ = falses(3, 3)
        one_[i, j] = true
        scalar = Tr.target_loss(kinds[i], Yhat[i, j], Y[i, j], counts[j])
        denom = kinds[i] === :fraction ? counts[j] : 1
        Test.@test Tr.loss(plan, Yhat, Y, one_, counts) ≈ scalar / denom rtol = 1e-12
    end

    # and they agree on a whole batch, not only one entry at a time
    by_hand = 0.0
    for i in 1:3
        acc = sum(Tr.target_loss(kinds[i], Yhat[i, j], Y[i, j], counts[j]) for j in 1:3)
        by_hand += acc / (kinds[i] === :fraction ? sum(counts) : 3)
    end
    Test.@test Tr.loss(plan, Yhat, Y, valid, counts) ≈ by_hand rtol = 1e-12
    Test.@test Tr.breakdown(plan, Yhat, Y, valid, counts).loss ≈ by_hand rtol = 1e-12

    # Float32 gives the same answer to single precision, which is what training runs in
    Test.@test Tr.loss(plan, Float32.(Yhat), Float32.(Y), valid, counts) ≈ by_hand rtol = 1e-5
end

Test.@testset "The closed-form gradient matches a finite difference" begin
    # loss_gradient is hand-written, so it is checked against an independent numerical derivative
    # rather than against the automatic differentiation that now calls it.
    kinds = [:fraction, :spread, :correlation, :fraction]
    counts = [7, 250, 4000]
    Y = [0.3 0.5 0.8; 0.9 1.3 0.4; -0.7 0.2 0.85; 0.1 0.6 0.95]
    Yhat = [0.35 0.45 0.7; 0.8 1.5 0.5; -0.4 0.35 0.9; 0.2 0.5 0.9]
    valid = trues(4, 3)
    valid[2, 1] = false
    valid[4, :] .= false            # a target the batch says nothing about
    plan = Tr.LossPlan(kinds)

    analytic = Tr.loss_gradient(plan, Yhat, Y, valid, counts)
    h = 1.0e-6
    for i in axes(Yhat, 1), j in axes(Yhat, 2)
        up, dn = copy(Yhat), copy(Yhat)
        up[i, j] += h
        dn[i, j] -= h
        numeric = (Tr.loss(plan, up, Y, valid, counts) -
                   Tr.loss(plan, dn, Y, valid, counts)) / (2h)
        Test.@test analytic[i, j] ≈ numeric atol = 1e-5 rtol = 1e-5
    end

    # a masked entry and a target with no valid row both get exactly zero, not a small number
    Test.@test analytic[2, 1] == 0
    Test.@test all(iszero, analytic[4, :])
end
