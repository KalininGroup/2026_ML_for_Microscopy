"""A3 physics-based feature matcher: worker entry point.

build(config, seed, files) receives the config params (families, fallbacks, training-derived feature biases and
scales, distance settings). It renders the 86 public IPT references once and returns predict(sample), which maps
one read-only sample independently to grid values of theta, eps and w0w1. The method is deterministic; the seed
is accepted for protocol compatibility and not used. No files, logs, network or subprocesses.
"""
from extract import ALL_FEATURES, extract
from matcher import Matcher
from refs import PHASES, reference_table


def build(config, seed, files):
    params = dict(config)
    rows, mu, _ = reference_table(tuple(params.get("phases", PHASES)), ALL_FEATURES)
    matcher = Matcher(rows, mu, ALL_FEATURES, params)

    def predict(sample):
        f = extract(sample["bias"], sample["gate"], sample["didv"])
        (theta, eps, w0w1), _, _, _ = matcher.select(f)
        return {"theta": float(theta), "eps": float(eps), "w0w1": float(w0w1)}

    return predict
