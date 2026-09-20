"""The model and the training loop."""

import numpy as np
import pytest
import torch

from MLCondensateDistributions import CondensateMLP, objective as O, training as T

KINDS = ("fraction", "spread", "correlation")


def synthetic(n=2048, seed=3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((4, n)).astype(np.float32)
    counts = rng.integers(50, 2000, n).astype(np.float32)
    Y = np.vstack(
        [
            np.round(rng.random(n) * counts) / counts,     # a fraction: k out of n
            0.5 + rng.random(n),                           # a positive spread
            2 * rng.random(n) - 1,                         # a correlation in [-1, 1]
        ]
    ).astype(np.float32)
    return X, Y, np.ones_like(Y, dtype=bool), counts


def test_the_output_of_each_target_stays_inside_its_range():
    # one activation for every output -- a softplus on all of them, as an earlier version had --
    # makes a negative correlation unreachable
    model = CondensateMLP(4, KINDS, hidden=(8,))
    x = torch.randn(4, 256) * 10          # large inputs, to push the raw outputs far out
    y = model(x)
    assert y.shape == (3, 256)
    assert (y[0] >= 0).all() and (y[0] <= 1).all()
    assert (y[1] >= 0).all()
    assert (y[2] >= -1).all() and (y[2] <= 1).all()
    with pytest.raises(ValueError):
        CondensateMLP(4, ("nonsense",))


def test_the_specs_size_the_layers():
    assert CondensateMLP(7, KINDS, hidden=(5,))(torch.randn(7, 3)).shape == (3, 3)
    assert CondensateMLP(2, ("spread",), hidden=(5,))(torch.randn(2, 3)).shape == (1, 3)


def test_training_reduces_the_loss():
    X, Y, valid, counts = synthetic()
    fit = T.fit(X, Y, valid, KINDS, counts, hidden=(32, 32), epochs=25, batchsize=512, lr=3e-3)
    assert len(fit["history"]) == 25
    assert all(np.isfinite(fit["history"]))
    assert fit["history"][-1] < fit["history"][0]


def test_a_diverged_run_stops_instead_of_reporting_a_fitted_model():
    X, Y, valid, counts = synthetic()
    X = X.copy()
    X[0, 0] = np.nan                       # a prediction that is not a number at all
    with pytest.raises(RuntimeError):
        T.fit(X, Y, valid, KINDS, counts, hidden=(8,), epochs=1, batchsize=128)
    with pytest.raises(ValueError):
        T.fit(X, Y, valid, KINDS, counts, epochs=0)
    with pytest.raises(ValueError):
        T.fit(X, Y, valid, KINDS, counts, batchsize=0)


def test_an_invalid_target_contributes_no_gradient():
    X, Y, valid, counts = synthetic(n=256)
    valid = valid.copy()
    valid[1, :64] = False
    model = CondensateMLP(4, KINDS, hidden=(8,))
    plan = O.LossPlan(KINDS)
    t = lambda a, d=torch.float32: torch.as_tensor(a, dtype=d)

    def grad(Yv):
        model.zero_grad(set_to_none=True)
        O.batch_loss(plan, model(t(X)), t(Yv), t(valid, torch.bool), t(counts)).backward()
        return torch.cat([p.grad.reshape(-1).clone() for p in model.parameters()])

    base = grad(Y)
    wild = Y.copy()
    wild[1, :64] = 1e6                     # nonsense where nothing is observed
    assert torch.allclose(grad(wild), base, atol=1e-10)


def test_the_case_key_joins_the_identifying_columns():
    table = {
        "source": np.array(["swirl_lm", "swirl_lm", "other"]),
        "case": np.array(["site10_m1_amip", "site11_m1_amip", "site10_m1_amip"]),
    }
    keys = T.case_keys(table)
    assert keys[0] == "swirl_lm\x1fsite10_m1_amip"
    # the separator cannot occur inside a name, so two sources sharing a case name stay distinct
    assert keys[0] != keys[2]
    assert len(set(keys)) == 3

    with pytest.raises(ValueError, match="case"):
        T.case_keys({"source": np.array(["swirl_lm"])})


def test_a_case_goes_to_one_part_entire():
    cases = [f"c{i}" for i in range(40) for _ in range(12)]
    labels = T.split_by_case(cases)
    by_case = {}
    for c, l in zip(cases, labels):
        by_case.setdefault(c, set()).add(l)
    assert all(len(v) == 1 for v in by_case.values())
    assert set(labels) == {"train", "test"}

    # a case stays where it was when more cases arrive
    more = [f"c{i}" for i in range(80) for _ in range(12)]
    big = dict(zip(more, T.split_by_case(more)))
    for c, l in zip(cases, labels):
        assert big[c] == l

    with pytest.raises(ValueError):
        T.split_by_case(cases, fractions=(("train", 0.7), ("test", 0.2)))


def test_score_reports_per_target_skill():
    X, Y, valid, counts = synthetic(n=512)
    fit = T.fit(X, Y, valid, KINDS, counts, hidden=(8,), epochs=2, batchsize=256)
    out = T.evaluate(fit["model"], fit["plan"], X, Y, valid, counts)
    assert len(out["per_target"]) == 3
    assert len(out["metrics"]) == 3
    assert all(m["n"] == 512 for m in out["metrics"])
    assert np.isfinite(out["loss"])
