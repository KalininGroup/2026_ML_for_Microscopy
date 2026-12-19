"""Hash-based freeze guard for evaluation on held-out data."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # no starter import: usable on a bare clone

ARTEFACTS = {
    "finder_params": "configs/finder_tuned.json",
    "trust_models": "models/trust.joblib",
    "unet_heatmap": "checkpoints/unet_heatmap_s0.pt",
    "unet_heatmap_s1": "checkpoints/unet_heatmap_s1.pt",
    "unet_heatmap_s2": "checkpoints/unet_heatmap_s2.pt",
    "unet_denoise": "checkpoints/unet_denoise_s0.pt",
}


def sha256(path):
    """SHA-256 of a file. Text artefacts (.json) are hashed with CRLF line endings, whatever the
    checkout uses, so the hash recorded at freezing time (on Windows, CRLF) is reproducible on
    Linux/macOS/Colab clones (LF). Binary artefacts are hashed byte for byte."""
    data = Path(path).read_bytes()
    if str(path).endswith(".json"):
        data = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    return hashlib.sha256(data).hexdigest()


def check_frozen():
    path = ROOT / "configs" / "frozen.json"
    if not path.exists():
        raise RuntimeError("Method not frozen: run scripts/freeze.py before held-out evaluation")
    frozen = json.loads(path.read_text())
    for k, rel in ARTEFACTS.items():
        if sha256(ROOT / rel) != frozen["artefacts"][k]:
            raise RuntimeError(f"Artefact {rel} changed after freezing; re-freeze and log a post-hoc change")
    return frozen
