"""Tie the deployed modules to the source and model fingerprints of the archived release."""
import hashlib
import json
from pathlib import Path


def verify_source(task, archived):
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / "checksums.json").read_text())
    for name, expected in manifest["original"][task].items():
        if archived.get(name) != expected:
            raise ValueError(
                f"Model was calibrated with another implementation of {name}"
            )
    for name, expected in manifest["deployed"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Released SEM implementation differs in {name}")
