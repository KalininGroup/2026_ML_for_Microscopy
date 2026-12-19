"""Verify the generated synthetic blocks: (1) regenerate every sample from its manifest parameters and compare array hashes,
(2) stored npz arrays hash to the manifest, (3) seed blocks match evaluation_splits.yaml. Reads arrays only to hash them; computes no method score."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.synthetic import benchmark as B  # noqa: E402

root = Path(sys.argv[1]); bad = 0; total = 0
expected = {"development": set(B.block_seeds("development")), "held_out": set(B.block_seeds("held_out")),
            "robustness": set(B.block_seeds("robustness")), "scale_20nm": set(B.block_seeds("scale")), "scale_48nm": set(B.block_seeds("scale")),
            "stress_shared_noise_dev": set(B.block_seeds("development")), "stress_row_streak_dev": set(B.block_seeds("development"))}
for blk in sorted(expected):
    man = json.loads((root / blk / "manifest.json").read_text())
    seeds = {e["seed"] for e in man["entries"]}
    assert seeds == expected[blk], (blk, "seed set mismatch")
    for e in man["entries"]:
        total += 1
        spec = dict(seed=e["seed"], diameter_nm=e["diameter_nm"], level=e["level"], robustness=e["robustness"],
                    shared_noise=e["shared_noise_fraction"], stress_streak=e["streak_sigma_nm"] == 0.02)
        regen = B.array_digest(B.generate(**spec))
        z = np.load(root / blk / e["file"])
        stored = B.array_digest({k: z[k] for k in ("labels", "height", "reference", "forward", "backward")})
        ok = regen == stored == e["array_sha256"]
        bad += not ok
        if not ok: print("MISMATCH", blk, e["file"])
print(f"checked {total} samples, mismatches {bad}")
sys.exit(1 if bad else 0)
