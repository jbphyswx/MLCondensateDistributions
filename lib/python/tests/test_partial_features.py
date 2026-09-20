"""Training on rows that do not all observe the same features."""

import numpy as np
import pytest
import torch

from MLCondensateDistributions import MaskedCondensateMLP, training as T

KINDS = ("fraction", "spread", "correlation")


def synthetic(n=300, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((4, n)).astype(np.float32)
    counts = rng.integers(50, 2000, n).astype(np.float32)
    Y = np.vstack(
        [
            np.round(rng.random(n) * counts) / counts,
            0.5 + rng.random(n),
            2 * rng.random(n) - 1,
        ]
    ).astype(np.float32)
    return X, Y, np.ones_like(Y, dtype=bool), counts


def test_the_masked_model_bounds_its_outputs_like_the_plain_one():
    model = MaskedCondensateMLP(4, KINDS, hidden=(8,))
    x = torch.randn(4, 64) * 10
    observed = torch.ones(4, 64, dtype=torch.bool)
    y = model(x, observed)
    assert y.shape == (3, 64)
    assert (y[0] >= 0).all() and (y[0] <= 1).all()
    assert (y[1] >= 0).all()
    assert (y[2] >= -1).all() and (y[2] <= 1).all()


def test_an_absent_feature_contributes_its_placeholder_not_its_value():
    model = MaskedCondensateMLP(4, KINDS, hidden=(8,))
    x = torch.randn(4, 16)
    observed = torch.ones(4, 16, dtype=torch.bool)
    observed[1] = False

    wild = x.clone()
    wild[1] = 1e6
    # whatever sits in an unobserved slot cannot change the answer, which is what makes a row with a
    # feature missing usable rather than one that has to be dropped or filled in
    assert torch.allclose(model(x, observed), model(wild, observed), atol=1e-5)

    full = torch.ones(4, 16, dtype=torch.bool)
    assert not torch.allclose(model(x, full), model(wild, full), atol=1e-5)


def test_the_placeholder_is_learned_not_a_statistic_of_the_data():
    model = MaskedCondensateMLP(4, KINDS, hidden=(8,))
    assert model.absent.shape == (4,)
    assert torch.count_nonzero(model.absent) == 0

    x = torch.randn(4, 32)
    observed = torch.ones(4, 32, dtype=torch.bool)
    observed[2] = False
    model(x, observed).sum().backward()

    # a gradient reaches the placeholder of the feature that was masked, so training can move it
    assert model.absent.grad[2] != 0
    # and not the placeholders of features that were present, which were never used
    assert model.absent.grad[0] == 0


def test_a_masked_model_trains_through_the_fitting_loop():
    X, Y, valid, counts = synthetic()
    observed = np.ones_like(X, dtype=bool)
    observed[1, :150] = False              # half the rows are missing one feature

    result = T.fit(X, Y, valid, KINDS, counts, hidden=(16, 16), epochs=20, batchsize=128,
                   lr=3e-3, observed=observed)
    assert isinstance(result["model"], MaskedCondensateMLP)
    assert len(result["history"]) == 20
    assert all(np.isfinite(result["history"]))
    assert result["history"][-1] < result["history"][0]


def test_a_mask_that_disagrees_with_the_features_is_refused():
    X, Y, valid, counts = synthetic(n=64)
    with pytest.raises(ValueError, match="mask"):
        T.fit(X, Y, valid, KINDS, counts, epochs=1, observed=np.ones((4, 10), dtype=bool))
