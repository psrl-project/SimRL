"""Estimate expert counts from the prospective collator and independent training steps."""

from collections import defaultdict

import numpy as np


def _features(batch):
    rows = batch["token_rows"]
    counts = {k: v / rows for k, v in batch["token_histogram"].items()}
    counts["padding"] = max(0.0, 1.0 - sum(counts.values()))
    return counts


def _dot(left, right):
    return sum(v * right.get(k, 0.0) for k, v in left.items())


class RoutePrior:
    """Share token statistics across equivalent expert routers at the same TP coordinate."""

    def __init__(self, table):
        groups = defaultdict(list)
        self.keys = []
        saved = table.get("route_prior")
        for r, rank in enumerate(table["ranks"]):
            key = (
                rank["mesh"]["tp"].index(r),
                tuple(
                    (i, layer["total_experts"], layer["top_k"])
                    for i, layer in enumerate(rank["layers"])
                    if "experts" in layer
                ),
            )
            if not key[1]:
                raise ValueError("Routed policy pricing requires at least one routed decoder layer.")
            self.keys.append(key)
            if saved is not None:
                continue
            for step, records in enumerate(table["steps"]):
                local = records[r]
                for batch, route in zip(local["layout"]["microbatches"], local["routes"], strict=True):
                    vector = np.concatenate([route[str(i)] for i, _, _ in key[1]]) / batch["token_rows"]
                    groups[key].append((step, _features(batch), vector))
        if saved is None:
            self.fits = {key: self._fit(rows) for key, rows in groups.items()}
        else:
            self.fits = {
                key: (
                    row["features"],
                    np.asarray(row["mean"]),
                    None if row["weights"] is None else np.asarray(row["weights"]),
                    row["penalty"],
                )
                for key, row in zip(dict.fromkeys(self.keys), saved, strict=True)
            }

    def freeze(self):
        return [
            {
                "features": features,
                "mean": mean.tolist(),
                "weights": None if weights is None else weights.tolist(),
                "penalty": penalty,
            }
            for features, mean, weights, penalty in self.fits.values()
        ]

    @staticmethod
    def _fit(rows):
        steps, features, counts = zip(*rows, strict=True)
        y = np.stack(counts)
        gram = np.array([[_dot(a, b) for b in features] for a in features])
        blocks = np.asarray(steps)
        # Select shrinkage on whole calibration steps so repeated ranks in a step stay together.
        penalties = [None, 0.001, 0.01, 0.1, 1.0]

        def solve(indices, penalty):
            mean = y[indices].mean(axis=0)
            if penalty is None:
                return mean, None
            k = gram[np.ix_(indices, indices)]
            return mean, np.linalg.solve(k + penalty * np.eye(len(k)), y[indices] - mean)

        scores = []
        for penalty in penalties:
            error = 0.0
            for step in np.unique(blocks):
                train = np.flatnonzero(blocks != step)
                val = np.flatnonzero(blocks == step)
                if not len(train):
                    continue
                mean, weights = solve(train, penalty)
                fit = mean if weights is None else mean + gram[np.ix_(val, train)] @ weights
                error += np.abs(fit - y[val]).sum()
            scores.append(error)
        penalty = penalties[int(np.argmin(scores))]
        mean, weights = solve(np.arange(len(y)), penalty)
        return features, mean, weights, penalty

    def predict(self, target, micro, *, mean_only=False):
        result = []
        for rank, key in zip(target, self.keys, strict=True):
            batch = rank["microbatches"][micro]
            features, mean, weights, _ = self.fits[key]
            fit = mean
            if weights is not None and not mean_only:
                values = _features(batch)
                fit = mean + np.array([_dot(values, f) for f in features]) @ weights
            result.append({})
            offset = 0
            for i, n, _ in key[1]:
                end = offset + n
                values = np.maximum(fit[offset:end], 0)
                mass = mean[offset:end].sum() * batch["token_rows"]
                normalized = values / max(values.sum(), 1.0e-12)
                result[-1][str(i)] = (normalized * mass).tolist()
                offset = end
        return result
