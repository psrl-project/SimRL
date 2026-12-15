"""Fit the expert load prior and forecast Megatron routing from the input layout."""

from __future__ import annotations

from collections import defaultdict
from itertools import groupby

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
                (rank["mesh"].get("stage", 0), rank["mesh"]["tp"].index(r)),
                tuple(
                    (i, layer["total_experts"], layer["top_k"])
                    for i, layer in enumerate(rank["layers"])
                    if "experts" in layer
                ),
            )
            self.keys.append(key)
            if not key[1]:
                continue
            if saved is not None:
                continue
            for step, records in enumerate(table["steps"]):
                local = records[r]
                for batch, route in zip(local["layout"]["microbatches"], local["routes"], strict=True):
                    vector = np.concatenate([route[str(i)] for i, _, _ in key[1]]) / batch["token_rows"]
                    groups[key].append((step, _features(batch), vector))
        routed = [key for key in dict.fromkeys(self.keys) if key[1]]
        if not routed:
            raise ValueError("Routed policy pricing requires at least one routed decoder layer.")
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
                for key, row in zip(routed, saved, strict=True)
            }

        self.rules = {key: self._rules(key, *value[:3]) for key, value in self.fits.items()}

    @staticmethod
    def _rules(key, features, mean, weights):
        slices, mass = [], []
        offset = 0
        for width, rows in groupby(key[1], key=lambda row: row[1]):
            layers = tuple(row[0] for row in rows)
            end = offset + len(layers) * width
            slices.append((layers, offset, end))
            mass.append(mean[offset:end].reshape(len(layers), width).sum(axis=1, keepdims=True))
            offset = end
        if offset != len(mean):
            raise ValueError("Router prices must cover every expert of every local layer.")
        columns = None
        if weights is not None:
            # Invert small sparse panels. Preserve the token order and the same
            # floating-point summation as _dot when scoring their intersections.
            if sum(map(len, features)) <= 1 << 18:
                columns = defaultdict(list)
                for i, row in enumerate(features):
                    for token, value in row.items():
                        if value:
                            columns[token].append((i, value))
        return slices, mass, columns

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

    def vectors(self, rank, batch, *, mean_only=False):
        """Normalize each layer independently and keep arrays for the EP ownership reduction."""
        key = self.keys[rank]
        if not key[1]:
            return {}
        features, mean, weights, _ = self.fits[key]
        slices, mass, columns = self.rules[key]
        fit = mean
        if weights is not None and not mean_only:
            values = _features(batch)
            if columns is None:
                vector = np.array([_dot(values, f) for f in features])
            else:
                products = [[] for _ in features]
                for token, value in values.items():
                    for i, factor in columns.get(token, ()):
                        products[i].append(value * factor)
                vector = np.array([sum(row, 0.0) for row in products])
            fit = mean + vector @ weights
        values = np.maximum(fit, 0)
        result = {}
        for (layers, start, end), sums in zip(slices, mass, strict=True):
            rows = values[start:end].reshape(len(layers), -1)
            factor = np.maximum(rows.sum(axis=1, keepdims=True), 1e-12)
            scaled = rows / factor * (sums * batch["token_rows"])
            result.update(zip(layers, scaled, strict=True))
        return result

    def predict(self, target, micro, *, mean_only=False):
        result = []
        for r, (rank, key) in enumerate(zip(target, self.keys, strict=True)):
            if not key[1]:
                result.append({})
                continue
            rows = self.vectors(r, rank["microbatches"][micro], mean_only=mean_only)
            result.append({str(i): v.tolist() for i, v in rows.items()})
        return result


class Routing:
    """Compute expected token counts using the frozen calibration prior at each router."""

    def __init__(self, data):
        self.ranks = data["ranks"]
        self.prior = RoutePrior(data)
        # Layers can differ in expert count and ownership. Batch only identical partitions.
        owners = defaultdict(list)
        for r, rank in enumerate(self.ranks):
            group = tuple(rank["mesh"]["ep"])
            if r == group[0]:
                for layer in rank["layers"]:
                    if "experts" in layer:
                        i = layer["index"]
                        partition = tuple(tuple(self.ranks[p]["layers"][i]["experts"]) for p in group)
                        owners[group, partition].append(i)
        self.owners = tuple((group, layers, partition) for (group, partition), layers in owners.items())

    def forecast(self, layout, index):
        column = layout.column(index)
        use_inputs = all(m.get("token_histogram") for m in column)
        average = [self.prior.vectors(r, m, mean_only=True) for r, m in enumerate(column)]
        expected = [self.prior.vectors(r, m) for r, m in enumerate(column)] if use_inputs else average
        costs = {}
        exchanges = {}
        for group, layers, owners in self.owners:

            def received(rows):
                samples = np.array([[rows[src][layer] for src in group] for layer in layers])
                # Retain the original per-source reduction order for single-rank groups.
                if len(group) == 1:
                    return np.take(samples, owners[0], axis=2).sum(axis=2, keepdims=True)
                return np.stack([samples[:, :, indices].sum(axis=2) for indices in owners], axis=2)

            before = received(average)
            now = received(expected) if use_inputs else before
            if np.any(now < 0) or not np.isfinite(now).all() or not np.allclose(before.sum(axis=2), now.sum(axis=2)):
                raise ValueError("Expert dispatch does not conserve the source token counts.")
            # Keep the source axis contiguous for the same pairwise sum as
            # the single-layer implementation, even when batching many layers.
            old = np.ascontiguousarray(before.swapaxes(1, 2)).sum(axis=2)
            current = np.ascontiguousarray(now.swapaxes(1, 2)).sum(axis=2)
            ratios = np.divide(current, old, out=np.ones_like(old), where=old != 0)
            for j, layer in enumerate(layers):
                exchanges[group[0], layer] = now[j]
                for i, r in enumerate(group):
                    costs[r, layer] = ratios[j, i]
        return costs, exchanges, "histogram" if use_inputs else "prior"

    @staticmethod
    def targets(columns):
        """Freeze indices into the physical price panel once per local fragment."""
        if not columns:
            return None
        return (
            tuple(columns),
            np.asarray([i for group in columns.values() for i in group]),
            np.repeat(np.arange(len(columns)), list(map(len, columns.values()))),
        )

    @staticmethod
    def adjust(prices, targets, multipliers):
        if targets is None:
            return prices
        names, columns, owners = targets
        factors = np.asarray([multipliers[key] for key in names])
        if np.all(factors == 1):
            return prices
        adjusted = prices.copy()
        adjusted[:, columns] *= factors[owners]
        return adjusted
