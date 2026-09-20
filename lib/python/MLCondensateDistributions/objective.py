"""Loss for a learned condensate closure.

Each target is a statistic of a finite sample -- a window holds ``n`` points -- so how well the truth
is known follows from ``n`` and from what kind of statistic it is:

===============  ==========================  ===============================================
kind             truth                       sampling error of the estimate
===============  ==========================  ===============================================
``fraction``     ``k`` of ``n`` samples      binomial, exact
``spread``       a standard deviation        variance ``sigma**2 / (2n)``
``correlation``  a Pearson correlation `r`   variance ``(1 - r**2)**2 / n``
===============  ==========================  ===============================================

A 100 m window holding four points and a 6 km window holding fifteen thousand are then weighted by
what they actually say, with no per-target weight to tune.

The error is read off the observation, not the prediction: a prediction-derived error lets a head that
initialises near zero claim near-infinite certainty, which blows up the loss and the gradient.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

KINDS = ("fraction", "spread", "correlation")


def prob_floor(dtype: torch.dtype) -> float:
    """How far a probability is held from 0 and 1, in the precision being used.

    Has to scale with the type: a fixed 1e-12 is below ``eps(float32)``, so ``1 - 1e-12`` rounds to
    exactly one in single precision and ``log1p(-q)`` becomes ``-inf``.
    """
    return float(torch.finfo(dtype).eps)


def binomial_nll(p: torch.Tensor, k: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood of ``k`` successes in ``n`` trials at probability ``p``.

    Deliberately not divided by ``n`` -- a window of fifteen thousand samples says more about a cloud
    fraction than one of four, and dividing would throw that away. :func:`batch_loss` divides the batch by
    ``n.sum()`` instead, which keeps the relative weighting and a sane magnitude.
    """
    f = prob_floor(p.dtype)
    q = p.clamp(f, 1.0 - f)
    return -(k * torch.log(q) + (n - k) * torch.log1p(-q))


def sampling_variance(
    kind: str, y: torch.Tensor, n: torch.Tensor, variance_floor: float = 1e-6
) -> torch.Tensor:
    """Variance of a ``kind`` statistic estimated from ``n`` samples at observed value ``y``.

    ``variance_floor`` stops a target observed at exactly zero claiming infinite certainty and owning
    the batch. Targets here are dimensionless and order one, so 1e-6 means a spread measured below
    1e-3 is treated as 1e-3.
    """
    m = n.clamp(min=1.0)
    if kind == "spread":
        return (y * y).clamp(min=variance_floor) / (2.0 * m)
    if kind == "correlation":
        return ((1.0 - y * y) ** 2).clamp(min=variance_floor) / m
    raise ValueError(f"no sampling law for kind {kind!r}; 'fraction' uses binomial_nll")


def gaussian_chisq(yhat: torch.Tensor, y: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Half the squared miss in units of the observation's variance.

    The part of a Gaussian negative log-likelihood that depends on the prediction. ``log(v)/2`` is
    dropped: ``v`` comes from the observation, so that term is identical for every model scored on the
    same data -- it shifts the loss by a constant, adds nothing to a gradient, and would dominate the
    number reported.
    """
    return (y - yhat) ** 2 / v / 2.0


@dataclass(frozen=True)
class LossPlan:
    """What does not change from batch to batch, worked out once.

    Targets are grouped by kind so each group is whole-tensor arithmetic with no per-element branch.
    Nothing here depends on a prediction, so no gradient flows through it.
    """

    kinds: tuple[str, ...]
    weights: tuple[float, ...] | None = None
    variance_floor: float = 1e-6
    groups: dict[str, list[int]] = field(init=False, repr=False, default_factory=dict)

    def __post_init__(self) -> None:
        for k in self.kinds:
            if k not in KINDS:
                raise ValueError(f"unknown target kind {k!r}; expected one of {KINDS}")
        if self.variance_floor <= 0:
            raise ValueError(f"variance_floor must be positive, got {self.variance_floor}")
        if self.weights is not None and len(self.weights) != len(self.kinds):
            raise ValueError(f"{len(self.weights)} weights for {len(self.kinds)} targets")
        object.__setattr__(
            self, "groups", {k: [i for i, kk in enumerate(self.kinds) if kk == k] for k in KINDS}
        )

    def __len__(self) -> int:
        return len(self.kinds)

    def weight_of(self, i: int) -> float:
        return 1.0 if self.weights is None else float(self.weights[i])


def _block(plan, rows, kind, yhat, y, valid, cnt):
    """Per-target sums for one kind, and the weight the batch gave each of its targets."""
    yh, yy, vv = yhat[rows], y[rows], valid[rows]
    if kind == "fraction":
        terms = binomial_nll(yh, yy * cnt, cnt.expand_as(yy))
        denom = (vv * cnt).sum(dim=1)
    else:
        v = sampling_variance(kind, yy, cnt.expand_as(yy), plan.variance_floor)
        terms = gaussian_chisq(yh, yy, v)
        denom = vv.sum(dim=1)
    # multiplied by the mask rather than selected: every term above is finite for finite inputs, so
    # there is no NaN in an invalid slot to guard against, and a multiply has no branch
    return (terms * vv).sum(dim=1), denom


def batch_loss(plan: LossPlan, yhat, y, valid, counts) -> torch.Tensor:
    """The scalar a training step minimises.

    ``yhat`` and ``y`` are ``targets x rows``. ``valid[i, j]`` is false where row ``j`` says nothing
    about target ``i``, and that entry is skipped -- not imputed, not counted, not penalised.
    ``counts[j]`` is row ``j``'s sample count.

    Two normalisations, because the families carry their weight differently. A ``fraction`` sums its
    per-row likelihoods and divides by the samples those rows held, so a window's influence is its
    sample count. The others hold ``n`` inside their variance already, so they divide by the number of
    valid rows. Both land at order one.

    A target no row speaks to contributes zero. A target whose value is NaN because the model produced
    NaN contributes NaN, and must: zeroing it would let a diverged run look like a perfect fit.
    """
    _check(plan, yhat, y, valid, counts)
    vf = valid.to(y.dtype)
    cnt = counts.to(y.dtype).reshape(1, -1)
    total = yhat.new_zeros(())
    for kind, rows in plan.groups.items():
        if not rows:
            continue
        sums, denom = _block(plan, rows, kind, yhat, y, vf, cnt)
        w = torch.tensor([plan.weight_of(i) for i in rows], dtype=y.dtype, device=y.device)
        total = total + (w * sums / denom.clamp(min=1.0) * (denom > 0)).sum()
    return total


def breakdown(plan: LossPlan, yhat, y, valid, counts) -> dict:
    """:func:`batch_loss` plus the per-target detail worth reporting.

    ``per_target`` is NaN for a target no row in the batch speaks to, rather than zero, which would
    read as a target that fitted perfectly.
    """
    _check(plan, yhat, y, valid, counts)
    vf = valid.to(y.dtype)
    cnt = counts.to(y.dtype).reshape(1, -1)
    per = [float("nan")] * len(plan)
    contrib = [0.0] * len(plan)
    for kind, rows in plan.groups.items():
        if not rows:
            continue
        sums, denom = _block(plan, rows, kind, yhat, y, vf, cnt)
        for a, i in enumerate(rows):
            if float(denom[a]) > 0:
                per[i] = float(sums[a]) / float(denom[a])
                contrib[i] = plan.weight_of(i) * per[i]
    return {"loss": sum(contrib), "per_target": per, "contributions": contrib}


def _check(plan, yhat, y, valid, counts) -> None:
    if yhat.shape != y.shape:
        raise ValueError(f"predictions are {tuple(yhat.shape)} but truth is {tuple(y.shape)}")
    if valid.shape != y.shape:
        raise ValueError(f"the mask is {tuple(valid.shape)} but truth is {tuple(y.shape)}")
    if len(plan) != y.shape[0]:
        raise ValueError(f"{len(plan)} kinds for {y.shape[0]} targets")
    if counts.reshape(-1).shape[0] != y.shape[1]:
        raise ValueError(f"{counts.reshape(-1).shape[0]} counts for {y.shape[1]} rows")
