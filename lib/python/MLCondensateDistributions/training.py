"""Fit a pointwise condensate closure.

Reads a table of features, targets, sample counts and a validity mask, and trains against
:func:`MLCondensateDistributions.objective.batch_loss`. The table is whatever was written out from the reduction;
this side does no physics and computes no feature groups.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from .architectures import CondensateMLP, MaskedCondensateMLP
from .objective import LossPlan, batch_loss, breakdown


#: Columns that identify a case, and the separator joining them into a split key. The separator is a
#: unit separator so that it cannot occur inside a source or case name and make two different cases
#: collide on one key.
CASE_KEY_COLUMNS = ("source", "case")
CASE_KEY_SEPARATOR = "\x1f"


def case_keys(table) -> np.ndarray:
    """The split key of every row: the case-identifying columns joined.

    The key is the whole of what decides a case's part, so it has to be formed the same way wherever
    it is formed. A key built differently puts the same case on different sides in two places, and a
    model carried between them is then scored on air it trained on.
    """
    missing = [c for c in CASE_KEY_COLUMNS if c not in table]
    if missing:
        raise ValueError(
            f"rows carry no {', '.join(missing)}, so they cannot be split by case; "
            "request the geometry block"
        )
    columns = [np.asarray(table[c]).astype(str) for c in CASE_KEY_COLUMNS]
    return np.array([CASE_KEY_SEPARATOR.join(parts) for parts in zip(*columns)])


def split_by_case(cases: Sequence, fractions=(("train", 0.8), ("test", 0.2))):
    """Assign whole cases to parts, from a digest of each case's own name.

    Rows from one case are not independent -- a wide averaging window contains the narrow ones over
    the same air -- so splitting rows individually would score a model on air it trained on. A case's
    part depends on its own name and nothing else, so it does not move when other cases are added.

    """
    import hashlib

    total = sum(f for _, f in fractions)
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to one, got {total}")
    edges, acc = [], 0.0
    for name, f in fractions:
        acc += f
        edges.append((name, acc))

    def part(case) -> str:
        digest = hashlib.sha256(str(case).encode()).digest()
        u = int.from_bytes(digest[:8], "big")
        frac = (u >> 11) * 2.0**-53
        for name, edge in edges:
            if frac < edge:
                return name
        return edges[-1][0]

    cache: dict = {}
    return np.array([cache.setdefault(c, part(c)) for c in cases])


def fit(
    X,
    Y,
    valid,
    kinds: Sequence[str],
    counts,
    *,
    hidden: Sequence[int] = (64, 64),
    epochs: int = 200,
    batchsize: int = 4096,
    lr: float = 1e-3,
    weights=None,
    seed: int = 1,
    dtype: torch.dtype = torch.float32,
    device: str = "cpu",
    verbose: bool = False,
    observed=None,
) -> dict:
    """Fit a network on ``X`` (``features x rows``) against ``Y`` (``targets x rows``).

    ``valid[i, j]`` is false where row ``j`` says nothing about target ``i``; those entries are
    skipped rather than imputed. ``counts[j]`` is row ``j``'s sample count, which fixes how much each
    row's truth is worth.

    ``observed`` is the feature mask from :func:`build_features`. Supplying it fits a
    :class:`MaskedCondensateMLP`, so a row missing a feature trains the rest of the network instead of
    being dropped or filled in.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    if batchsize < 1:
        raise ValueError(f"batchsize must be at least 1, got {batchsize}")

    torch.manual_seed(seed)
    dev = torch.device(device)
    Xt = torch.as_tensor(np.asarray(X), dtype=dtype, device=dev)
    Yt = torch.as_tensor(np.asarray(Y), dtype=dtype, device=dev)
    Vt = torch.as_tensor(np.asarray(valid), dtype=torch.bool, device=dev)
    Ct = torch.as_tensor(np.asarray(counts), dtype=dtype, device=dev)
    if Xt.shape[1] != Yt.shape[1]:
        raise ValueError(f"{Yt.shape[1]} target rows against {Xt.shape[1]} feature rows")

    Ot = None
    if observed is not None:
        Ot = torch.as_tensor(np.asarray(observed), dtype=torch.bool, device=dev)
        if Ot.shape != Xt.shape:
            raise ValueError(
                f"the feature mask is {tuple(Ot.shape)} but the features are {tuple(Xt.shape)}"
            )

    plan = LossPlan(tuple(kinds), None if weights is None else tuple(weights))
    architecture = CondensateMLP if Ot is None else MaskedCondensateMLP
    model = architecture(Xt.shape[0], tuple(kinds), hidden).to(dev).to(dtype)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    n = Xt.shape[1]
    history: list[float] = []
    for epoch in range(epochs):
        order = torch.randperm(n, device=dev)
        total, nbatch = 0.0, 0
        for start in range(0, n, batchsize):
            idx = order[start : start + batchsize]
            opt.zero_grad(set_to_none=True)
            pred = model(Xt[:, idx]) if Ot is None else model(Xt[:, idx], Ot[:, idx])
            value = batch_loss(plan, pred, Yt[:, idx], Vt[:, idx], Ct[idx])
            if not torch.isfinite(value):
                raise RuntimeError(
                    f"loss became {float(value.detach())} at epoch {epoch + 1}; stopping rather "
                    "than continuing on a model that has already diverged"
                )
            value.backward()
            opt.step()
            total += float(value.detach())
            nbatch += 1
        history.append(total / nbatch)
        if verbose:
            print(f"epoch {epoch + 1}/{epochs}  loss={history[-1]:.6g}")

    return {"model": model, "history": history, "plan": plan}


def evaluate(model, plan, X, Y, valid, counts, dtype=torch.float32, device: str = "cpu") -> dict:
    """Per-target loss and skill on held-out rows."""
    dev = torch.device(device)
    Xt = torch.as_tensor(np.asarray(X), dtype=dtype, device=dev)
    Yt = torch.as_tensor(np.asarray(Y), dtype=dtype, device=dev)
    Vt = torch.as_tensor(np.asarray(valid), dtype=torch.bool, device=dev)
    Ct = torch.as_tensor(np.asarray(counts), dtype=dtype, device=dev)
    with torch.no_grad():
        Yhat = model(Xt)
    out = breakdown(plan, Yhat, Yt, Vt, Ct)

    yh, yy, vv = Yhat.cpu().numpy(), Yt.cpu().numpy(), Vt.cpu().numpy()
    metrics = []
    for i in range(yy.shape[0]):
        keep = vv[i]
        if not keep.any():
            metrics.append({"r2": float("nan"), "rmse": float("nan"), "n": 0})
            continue
        a, b = yy[i, keep], yh[i, keep]
        denom = float(((a - a.mean()) ** 2).sum())
        mse = float(((b - a) ** 2).mean())
        metrics.append(
            {
                "r2": float("nan") if denom == 0 else 1 - float(((b - a) ** 2).sum()) / denom,
                "rmse": mse**0.5,
                "n": int(keep.sum()),
            }
        )
    out["metrics"] = metrics
    return out
