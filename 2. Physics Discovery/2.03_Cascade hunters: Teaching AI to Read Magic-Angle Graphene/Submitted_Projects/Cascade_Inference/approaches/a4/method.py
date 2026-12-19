"""Canonical isolated inference entry point for approach a4."""
import math
import numpy as np

try:
    from features import extract_features, load_vocabulary
    from models import load_artifact, predict_batch
except ImportError:
    from approaches.a4.features import extract_features, load_vocabulary
    from approaches.a4.models import load_artifact, predict_batch


def build(config, seed, files):
    """Build one frozen single-map predictor from a hash-pinned pickle-free artifact."""
    del seed  # Frozen inference is strictly deterministic
    artifact_name = config["artifact"]
    if artifact_name not in files:
        raise ValueError(f"Declared artifact {artifact_name!r} missing from files mapping")
    model = load_artifact(files[artifact_name])
    vocab, _ = load_vocabulary()
    if model["vocab"].shape != vocab.shape or not np.allclose(model["vocab"], vocab, atol=1e-9):
        raise ValueError("Artifact vocabulary mismatch against public theory_index")

    def predict(sample):
        feat = extract_features(
            sample["bias"],
            sample["gate"],
            sample["didv"],
            b=0.0,
            a=0.0,
            d=0.0,
            verify_support=False,
        )
        row = predict_batch(model, feat[None, :], project_grid=False)[0]
        # Guarantee plain Python built-in finite float scalars
        out = {
            "theta": float(row["theta"]),
            "eps": float(row["eps"]),
            "w0w1": float(row["w0w1"]),
        }
        for key, val in out.items():
            if type(val) is not float or not math.isfinite(val):
                raise ValueError(f"Non-finite or invalid prediction for {key}: {val!r}")
        return out

    return predict
