"""Generate all synthetic benchmark blocks into a NEW folder (refuses to overwrite). Nothing here scores any method.
Usage: python scripts/generate_synthetic_benchmark.py results/phase4_synthetic
Held-out blocks are written but must not be opened for tuning; parameters are selected on development seeds only (see configs/label_free/evaluation_splits.yaml).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.synthetic import benchmark as B  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=False)
L = B.LEVELS
blocks = {
    "development": [dict(seed=s, diameter_nm=32, level=l) for s in B.block_seeds("development") for l in L],
    "held_out": [dict(seed=s, diameter_nm=32, level=l) for s in B.block_seeds("held_out") for l in L],
    "robustness": [dict(seed=s, diameter_nm=32, level="mid", robustness=True) for s in B.block_seeds("robustness")],
    "scale_20nm": [dict(seed=s, diameter_nm=20, level=l) for s in B.block_seeds("scale") for l in L],
    "scale_48nm": [dict(seed=s, diameter_nm=48, level=l) for s in B.block_seeds("scale") for l in L],
    "stress_shared_noise_dev": [dict(seed=s, diameter_nm=32, level="mid", shared_noise=0.3) for s in B.block_seeds("development")],
    "stress_row_streak_dev": [dict(seed=s, diameter_nm=32, level="mid", stress_streak=True) for s in B.block_seeds("development")],
}
index = {}
for name, specs in blocks.items():
    entries = B.write_block(out / name, name, specs)
    index[name] = dict(n_files=len(entries), seeds=sorted({e["seed"] for e in entries}))
    print(name, len(entries))
(out / "index.json").write_text(json.dumps(index, indent=1))
