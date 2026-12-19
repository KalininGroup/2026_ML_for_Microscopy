"""Load frozen inner-fold sklearn checkpoints by recorded digest."""

import hashlib
import json
import pickle
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load(group: str, arm: str = "plain") -> dict:
    key = f"{group}/model-{arm}.pkl"
    expected = json.loads((ROOT / "model-hashes.json").read_bytes())[key]
    payload = (ROOT / "models" / key).read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError(f"Frozen development checkpoint mismatch: {key}")
    return pickle.loads(payload)
