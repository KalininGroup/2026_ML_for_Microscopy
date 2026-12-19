"""Evaluates the trained gradient-boosted trees with NumPy only: no pickle and no scikit-learn version to match."""
import numpy as np


class Trees:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as d:
            self.columns = [str(c) for c in d["columns"]]
            self.base, self.start = float(d["base"]), d["start"].astype(int)
            self.value, self.feature, self.threshold = d["value"], d["feature_idx"].astype(int), d["num_threshold"]
            self.missing_left, self.leaf = d["missing_go_to_left"].astype(bool), d["is_leaf"].astype(bool)
            self.left, self.right = d["left"].astype(int), d["right"].astype(int)

    def probability(self, x):
        """x: (N, len(columns)). Each atom walks down every tree; the leaves add up to a log-odds."""
        x, rows = np.asarray(x, float), np.arange(len(x))
        total = np.full(len(x), self.base)
        for s in self.start:
            node = np.full(len(x), s)
            while not self.leaf[node].all():
                v = x[rows, self.feature[node]]
                go_left = np.where(np.isnan(v), self.missing_left[node], v <= self.threshold[node])
                node = np.where(self.leaf[node], node, s + np.where(go_left, self.left[node], self.right[node]))
            total += self.value[node]
        return 1 / (1 + np.exp(-total))
