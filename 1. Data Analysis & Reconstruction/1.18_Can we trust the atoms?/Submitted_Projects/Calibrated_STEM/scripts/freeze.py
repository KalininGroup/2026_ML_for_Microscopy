"""Freeze the method before any test / experimental evaluation.

Writes configs/frozen.json with SHA-256 hashes of the finder parameters, trust models and
U-Net checkpoints, the git commit, the primary method and the pre-registered list of
secondary methods. Evaluation scripts refuse to run on test/experimental data if the hashes
of the current artefacts do not match this file (see trustatoms.freeze.check_frozen).
"""

import datetime
import json
import subprocess

from trustatoms.data import ROOT
from trustatoms.freeze import ARTEFACTS, sha256

PRIMARY = "fused"
SECONDARY = ["fstar", "heatmap", "starter-gaussian", "starter-raw",
             "enh-gaussian", "enh-median", "enh-nlm", "enh-tv", "enh-wavelet", "enh-bm3d", "enh-unet_denoise"]


def main():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    frozen = {
        "frozen_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit,
        "primary_method": PRIMARY,
        "secondary_methods": SECONDARY,
        "artefacts": {k: sha256(ROOT / v) for k, v in ARTEFACTS.items()},
        "decision_rule": "keep candidate if calibrated P(true column) > 0.5 (fused); image_confidence = isotonic(expected F1)",
        "tuning_data": "ladder-all validation split only (96 scenes x 12 noise levels); U-Net heatmap: training archive only; U-Net denoiser: 80 validation scenes (+16 for early stopping)",
        "matching_tolerance_px": 2.0,
        "failure_threshold_f1": 0.8,
    }
    (ROOT / "configs" / "frozen.json").write_text(json.dumps(frozen, indent=2))
    print(json.dumps(frozen, indent=2))


if __name__ == "__main__":
    main()
