"""Entry point for A2 weighted multi-template inference."""
import numpy as np
from cascade_hunters.baseline import Baseline

try:
    from inference import GridSpec, infer_from_scores
except ImportError:
    from approaches.a2.inference import GridSpec, infer_from_scores


def build(config, seed, files):
    """Build deterministic per-sample predictor holding Baseline.scores fixed."""
    _ = (seed, files)  # Deterministic inference; no random draws or external files needed.
    decision = str(config["decision"])
    weighting = str(config["weighting"])
    k = int(config["k"])
    beta = float(config.get("beta", 0.0))
    family = str(config.get("family", "linear"))
    prior_mode = str(config.get("prior_mode", "uniform"))
    emit_sigma = bool(config.get("emit_sigma", False))

    model = Baseline()
    grid = GridSpec.from_index(model.index)
    names = grid.names

    def predict(sample):
        sc = model.scores(sample["didv"], sample["gate"])
        r = np.array([float(sc[name]) for name in names], dtype=np.float64)
        return infer_from_scores(
            r,
            grid=grid,
            decision=decision,
            weighting=weighting,
            k=k,
            beta=beta,
            family=family,
            prior_mode=prior_mode,
            emit_sigma=emit_sigma,
        )

    return predict
