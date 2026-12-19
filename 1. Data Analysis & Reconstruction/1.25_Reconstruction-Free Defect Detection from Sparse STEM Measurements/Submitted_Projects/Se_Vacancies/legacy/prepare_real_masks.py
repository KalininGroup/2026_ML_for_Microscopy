"""Freeze provisional masks before reading real images or annotations."""
import hashlib
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
out = root / "masks" / "provisional_block8_seed125"
out.mkdir(parents=True, exist_ok=True)
seed = 125
shape = (1024, 1024)
rng = np.random.default_rng(seed)
block_order = np.argsort(rng.random((128, 128, 64)), axis=2)
block_rank = np.argsort(block_order, axis=2)
records = []
for count in [1, 3, 6, 13]:
    blocks = (block_rank < count).reshape(128, 128, 8, 8)
    mask = blocks.transpose(0, 2, 1, 3).reshape(shape)
    indices = np.flatnonzero(mask).astype("<i8")
    assert mask.sum() == 128 * 128 * count
    digest = hashlib.sha256(indices.tobytes()).hexdigest()
    np.savez_compressed(out / f"k{count}.npz", indices=indices, shape=shape)
    records.append(dict(file=f"k{count}.npz", pixels_per_block=count,
                        budget=len(indices), fraction=len(indices)/mask.size, sha256_indices=digest))
manifest = dict(status="PROVISIONAL_NOT_OFFICIAL_CHALLENGE_MASKS", seed=seed,
    geometry="k distinct uniform random locations per 8x8 block; nested budgets; one mask per budget shared across frames",
    reference="https://github.com/icthrm/Sparse-Sampling-Reconstruction/blob/main/Util.py#L224",
    differences="Independent implementation. Single observation, fixed PCG64 seed; no upsampling, standardization, four-frame stacking or added Poisson noise. Only mask geometry follows the reference.",
    masks=records)
(out / "manifest.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
