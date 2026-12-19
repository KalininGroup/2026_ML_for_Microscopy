import json
from pathlib import Path
import numpy as np

# --- settings ---
OUT = Path(__file__).resolve().parent.parent / "work" / "masks"
SIZE = 1024
SEED = 125
BLOCK_COUNTS = [1, 3, 6, 13]
LINE_STRIDES = [21, 11, 5]

# --- random-in-block masks (same geometry and seed as the earlier study) ---
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(SEED)
block_order = np.argsort(rng.random((128, 128, 64)), axis=2)
block_rank = np.argsort(block_order, axis=2)
records = []
for count in BLOCK_COUNTS:
    blocks = (block_rank < count).reshape(128, 128, 8, 8)
    mask = blocks.transpose(0, 2, 1, 3).reshape(SIZE, SIZE)
    name = "block_k%d" % count
    np.save(OUT / (name + ".npy"), mask)
    records.append(dict(name=name, kind="random-in-8x8-block", fraction=float(mask.mean())))

# --- line-skip masks: full rows every STRIDE rows, like a fast sparse raster scan ---
for stride in LINE_STRIDES:
    mask = np.zeros((SIZE, SIZE), bool)
    mask[stride // 2::stride] = True
    name = "rows_s%d" % stride
    np.save(OUT / (name + ".npy"), mask)
    records.append(dict(name=name, kind="row-skip raster", fraction=float(mask.mean())))

(OUT / "masks.json").write_text(json.dumps(records, indent=1))
for r in records:
    print(r["name"], r["kind"], "%.4f" % r["fraction"])
