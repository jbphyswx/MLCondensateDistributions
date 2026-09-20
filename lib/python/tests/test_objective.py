"""The loss, checked against the mathematics rather than against another implementation."""

import numpy as np
import pytest
import torch

from MLCondensateDistributions import objective as O


def test_binomial_is_minimised_at_the_observed_fraction():
    for k, n in ((25, 100), (1, 4), (0, 50), (990, 1000)):
        best = k / n
        here = O.binomial_nll(torch.tensor(best), torch.tensor(float(k)), torch.tensor(float(n)))
        for d in (-0.2, -0.05, -0.001, 0.001, 0.05, 0.2):
            p = best + d
            if not 0 < p < 1:
                continue
            there = O.binomial_nll(torch.tensor(p), torch.tensor(float(k)), torch.tensor(float(n)))
            assert float(there) > float(here)


def test_binomial_is_finite_at_the_edges():
    # a cloud-free window and an overcast one are data, not singularities, and a confidently wrong
    # answer must not be infinite or one row would destroy a batch
    for p, k, n in ((0.01, 0.0, 100.0), (0.99, 100.0, 100.0), (0.0, 50.0, 100.0),
                    (1.0, 50.0, 100.0)):
        v = O.binomial_nll(torch.tensor(p), torch.tensor(k), torch.tensor(n))
        assert torch.isfinite(v)


def test_a_window_of_many_samples_outweighs_one_of_few():
    # dividing the likelihood by n would destroy this, which is why it is not divided
    def cost(n):
        # float64: the ratio being checked is 1000, and float32 has only ~7 digits
        t = lambda x: torch.tensor(float(x), dtype=torch.float64)
        return float(O.binomial_nll(t(0.6), t(0.5 * n), t(n))) - float(
            O.binomial_nll(t(0.5), t(0.5 * n), t(n))
        )

    assert cost(4000) / cost(4) == pytest.approx(1000.0, rel=1e-6)


def test_the_probability_floor_scales_with_precision():
    # a fixed 1e-12 is below eps(float32), so 1 - 1e-12 would round to one and log1p(-q) to -inf
    assert O.prob_floor(torch.float32) > O.prob_floor(torch.float64)
    for dt in (torch.float32, torch.float64):
        f = O.prob_floor(dt)
        assert torch.tensor(1.0, dtype=dt) - torch.tensor(f, dtype=dt) < 1.0


def test_sampling_variance_reads_the_observation():
    t = lambda x: torch.tensor(float(x))
    # a standard deviation is known to a fixed relative precision, so variance scales as y^2 and 1/n
    assert float(O.sampling_variance("spread", t(2.0), t(50))) == pytest.approx(4.0 / 100)
    assert float(O.sampling_variance("spread", t(2.0), t(50))) == pytest.approx(
        4 * float(O.sampling_variance("spread", t(1.0), t(50)))
    )
    # a correlation is pinned down tightly near +-1
    assert float(O.sampling_variance("correlation", t(0.0), t(100))) == pytest.approx(0.01)
    assert O.sampling_variance("correlation", t(0.99), t(100)) < O.sampling_variance(
        "correlation", t(0.0), t(100)
    )
    # the floor stops an observation of exactly zero claiming infinite certainty
    assert float(O.sampling_variance("spread", t(0.0), t(100))) > 0
    assert float(O.sampling_variance("correlation", t(1.0), t(100))) > 0
    with pytest.raises(ValueError):
        O.sampling_variance("fraction", t(0.5), t(100))


def test_a_precisely_measured_target_is_weighted_in_proportion():
    plan = O.LossPlan(("correlation",))
    def one(yhat, y):
        return float(O.batch_loss(plan, torch.tensor([[yhat]]), torch.tensor([[y]]),
                            torch.ones(1, 1, dtype=torch.bool), torch.tensor([1000.0])))
    # ivar near |r| = 1 is huge, but the miss is judged relative to the precision, so a
    # proportionally equal miss costs the same however precisely the target was measured
    assert one(0.1, 0.0) == pytest.approx(one(1.0, 0.9999), rel=1e-3)
    # what dominates is being badly wrong about a precisely measured target
    assert one(0.0, 0.9999) / one(1.0, 0.9999) > 1e6


def batch(dtype=torch.float64):
    # float64 so that a normalisation can be checked to more digits than float32 carries
    kinds = ("fraction", "correlation")
    counts = torch.tensor([10.0, 100.0, 1000.0], dtype=dtype)
    Y = torch.tensor([[0.5, 0.5, 0.5], [0.2, 0.2, 0.2]], dtype=dtype)
    Yhat = torch.tensor([[0.4, 0.4, 0.4], [0.3, 0.3, 0.3]], dtype=dtype)
    return kinds, counts, Y, Yhat, torch.ones(2, 3, dtype=torch.bool)


def test_the_two_families_are_normalised_differently():
    kinds, counts, Y, Yhat, valid = batch()
    out = O.breakdown(O.LossPlan(kinds), Yhat, Y, valid, counts)

    # a fraction divides by the samples its rows held, so a window's influence is its sample count
    d = torch.float64
    want_frac = sum(
        float(O.binomial_nll(torch.tensor(0.4, dtype=d), torch.tensor(0.5 * n, dtype=d),
                             torch.tensor(n, dtype=d)))
        for n in (10.0, 100.0, 1000.0)
    ) / 1110.0
    assert out["per_target"][0] == pytest.approx(want_frac, rel=1e-10)

    # the others hold n inside their variance, so they divide by the row count
    want_corr = sum(
        float(O.gaussian_chisq(torch.tensor(0.3, dtype=d), torch.tensor(0.2, dtype=d),
                               O.sampling_variance("correlation", torch.tensor(0.2, dtype=d),
                                                   torch.tensor(n, dtype=d))))
        for n in (10.0, 100.0, 1000.0)
    ) / 3.0
    assert out["per_target"][1] == pytest.approx(want_corr, rel=1e-10)
    assert out["loss"] == pytest.approx(want_frac + want_corr, rel=1e-10)


def test_an_invalid_entry_is_skipped_not_imputed():
    kinds, counts, Y, Yhat, valid = batch()
    valid[0, 2] = False
    cut = O.breakdown(O.LossPlan(kinds), Yhat, Y, valid, counts)

    d = torch.float64
    want = sum(
        float(O.binomial_nll(torch.tensor(0.4, dtype=d), torch.tensor(0.5 * n, dtype=d),
                             torch.tensor(n, dtype=d)))
        for n in (10.0, 100.0)
    ) / 110.0
    assert cut["per_target"][0] == pytest.approx(want, rel=1e-10)

    # whatever sits in a masked slot cannot move the loss
    Yhat[0, 2], Y[0, 2] = 1e6, -5.0
    again = O.breakdown(O.LossPlan(kinds), Yhat, Y, valid, counts)
    assert again["loss"] == pytest.approx(cut["loss"], rel=1e-12)


def test_a_target_with_no_valid_row_reports_nan_not_zero():
    kinds, counts, Y, Yhat, valid = batch()
    valid[1, :] = False
    out = O.breakdown(O.LossPlan(kinds), Yhat, Y, valid, counts)
    # zero would read as a target that fitted perfectly
    assert np.isnan(out["per_target"][1])
    assert out["contributions"][1] == 0.0
    assert np.isfinite(out["loss"])


def test_weights_scale_one_target_only():
    kinds, counts, Y, Yhat, valid = batch()
    plain = O.breakdown(O.LossPlan(kinds), Yhat, Y, valid, counts)
    w = O.breakdown(O.LossPlan(kinds, (3.0, 1.0)), Yhat, Y, valid, counts)
    assert w["per_target"] == pytest.approx(plain["per_target"], rel=1e-12)
    assert w["loss"] == pytest.approx(3 * plain["per_target"][0] + plain["per_target"][1], rel=1e-12)


def test_the_gradient_matches_a_finite_difference():
    kinds = ("fraction", "spread", "correlation")
    counts = torch.tensor([7.0, 250.0, 4000.0])
    Y = torch.tensor([[0.3, 0.5, 0.8], [0.9, 1.3, 0.4], [-0.7, 0.2, 0.85]], dtype=torch.float64)
    valid = torch.ones(3, 3, dtype=torch.bool)
    valid[1, 0] = False
    plan = O.LossPlan(kinds)

    Yhat = torch.tensor(
        [[0.35, 0.45, 0.7], [0.8, 1.5, 0.5], [-0.4, 0.35, 0.9]],
        dtype=torch.float64, requires_grad=True,
    )
    O.batch_loss(plan, Yhat, Y, valid, counts.double()).backward()
    analytic = Yhat.grad.clone()

    h = 1e-7
    for i in range(3):
        for j in range(3):
            up, dn = Yhat.detach().clone(), Yhat.detach().clone()
            up[i, j] += h
            dn[i, j] -= h
            numeric = (
                float(O.batch_loss(plan, up, Y, valid, counts.double()))
                - float(O.batch_loss(plan, dn, Y, valid, counts.double()))
            ) / (2 * h)
            assert float(analytic[i, j]) == pytest.approx(numeric, rel=1e-4, abs=1e-6)
    assert float(analytic[1, 0]) == 0.0


def test_shapes_that_disagree_are_refused():
    kinds, counts, Y, Yhat, valid = batch()
    plan = O.LossPlan(kinds)
    with pytest.raises(ValueError):
        O.batch_loss(plan, Yhat[:, :2], Y, valid, counts)
    with pytest.raises(ValueError):
        O.batch_loss(plan, Yhat, Y, valid[:, :2], counts)
    with pytest.raises(ValueError):
        O.batch_loss(O.LossPlan(("fraction",)), Yhat, Y, valid, counts)
    with pytest.raises(ValueError):
        O.batch_loss(plan, Yhat, Y, valid, counts[:2])
    with pytest.raises(ValueError):
        O.LossPlan(("nonsense",))
    with pytest.raises(ValueError):
        O.LossPlan(("fraction",), (1.0, 2.0))
