"""Networks for a pointwise condensate closure."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class CondensateMLP(nn.Module):
    """Feed-forward network with ReLU hidden layers and a bounded output per target.

    ``kinds`` gives each output the activation its target's range allows, so a prediction cannot leave
    it: a fraction through a sigmoid into ``[0, 1]``, a spread through a softplus into ``[0, inf)``, a
    correlation through a tanh into ``[-1, 1]``. Applying one activation to every output -- as an
    earlier version did, a softplus on all of them -- makes negative correlations unreachable.

    ``n_features`` comes from the feature set and ``kinds`` from the target set, so no layer width or
    output bound is written down twice.
    """

    ACTIVATIONS = {
        "fraction": torch.sigmoid,
        "spread": nn.functional.softplus,
        "correlation": torch.tanh,
    }

    def __init__(
        self, n_features: int, kinds: Sequence[str], hidden: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__()
        unknown = [k for k in kinds if k not in self.ACTIVATIONS]
        if unknown:
            raise ValueError(f"no output activation for kind(s) {unknown}")
        self.kinds = tuple(kinds)
        dims = [int(n_features), *(int(h) for h in hidden)]
        layers: list[nn.Module] = []
        for a, b in zip(dims[:-1], dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU()]
        layers.append(nn.Linear(dims[-1], len(self.kinds)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``features x rows``; the result is ``targets x rows``.

        Features down the columns is how the tables are laid out, so the transposes live here rather
        than at every call site.
        """
        raw = self.net(x.T).T
        return torch.stack([self.ACTIVATIONS[k](raw[i]) for i, k in enumerate(self.kinds)])


class MaskedCondensateMLP(CondensateMLP):
    """:class:`CondensateMLP` for rows that do not all observe the same features.

    Sources observe different subsets of the inputs, and a source that cannot supply a feature must
    still constrain the rest. An unobserved feature is replaced by a *learned* placeholder and the mask
    is concatenated, so the first layer is twice the feature width.

    Two things this is not. It substitutes no value taken from the data, so an incomplete row is not
    placed on a measure-zero slice that the fit then bends around. And it does not drop the feature, so
    a complete row still gets the benefit of it.
    """

    def __init__(
        self, n_features: int, kinds: Sequence[str], hidden: Sequence[int] = (64, 64)
    ) -> None:
        super().__init__(2 * int(n_features), kinds, hidden)
        self.n_features = int(n_features)
        self.absent = nn.Parameter(torch.zeros(self.n_features))

    def forward(self, x: torch.Tensor, observed: torch.Tensor | None = None) -> torch.Tensor:
        """``x`` and ``observed`` are both ``features x rows``."""
        if observed is None:
            observed = torch.ones_like(x, dtype=torch.bool)
        mask = observed.to(x.dtype)
        filled = x * mask + self.absent.unsqueeze(1) * (1 - mask)
        return super().forward(torch.cat([filled, mask], dim=0))
