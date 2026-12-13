"""Forecast expert ownership and both directions of each routed exchange without target activations."""

from __future__ import annotations

import numpy as np

from ..route_prior import RoutePrior


class Routing:
    """Compute expected token counts using the frozen calibration prior at each router."""

    def __init__(self, data):
        self.ranks = data["ranks"]
        self.prior = RoutePrior(data)
        self.owners = []
        for r, rank in enumerate(self.ranks):
            group = rank["mesh"]["ep"]
            if r == group[0]:
                for layer in rank["layers"]:
                    if "experts" in layer:
                        i = layer["index"]
                        self.owners.append((group, i, [self.ranks[p]["layers"][i]["experts"] for p in group]))

    def forecast(self, layout, index):
        average = self.prior.predict(layout.ranks, index, mean_only=True)
        use_inputs = all(m.get("token_histogram") for m in layout.column(index))
        expected = self.prior.predict(layout.ranks, index) if use_inputs else average
        costs = {}
        exchanges = {}
        for group, layer, owners in self.owners:

            def received(rows):
                samples = np.array([rows[src][str(layer)] for src in group])
                return np.stack([samples[:, indices].sum(axis=1) for indices in owners], axis=1)

            before, now = received(average), received(expected)
            if np.any(now < 0) or not np.isfinite(now).all() or not np.allclose(before.sum(axis=1), now.sum(axis=1)):
                raise ValueError("Expert dispatch does not conserve the source token counts.")
            for i, r in enumerate(group):
                old = before[:, i].sum()
                costs[r, layer] = now[:, i].sum() / old if old else 1.0
            exchanges[group[0], layer] = now
        return costs, exchanges, "histogram" if use_inputs else "prior"

    @staticmethod
    def adjust(prices, targets, multipliers):
        if not targets:
            return prices
        adjusted = prices.copy()
        for key, indices in targets.items():
            adjusted[:, indices] *= multipliers[key]
        return adjusted
