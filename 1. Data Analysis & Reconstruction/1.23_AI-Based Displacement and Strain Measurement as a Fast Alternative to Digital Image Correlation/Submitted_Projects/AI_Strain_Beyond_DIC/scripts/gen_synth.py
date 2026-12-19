"""Generate synthetic image pairs with ground truth and store them as npz shards.

train: procedural (gamma'/speckle) + crops of the BMP reference image.
test : procedural (other seeds) + crops of the TIF reference image (never seen in training).
"""
import argparse, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aidic import synth
from aidic.data import load_pair, feature_mask

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="train")
ap.add_argument("--n", type=int, default=16000)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--shard", type=int, default=2000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

out = Path(__file__).resolve().parents[1] / "data" / "synth" / (a.split + ("" if not a.split.startswith("train") else f"/s{a.seed}"))
out.mkdir(parents=True, exist_ok=True)
name = "bmp_x2500" if a.split == "train" else "tif_x1000"   # train_tif: specimen-specific set
ref, _ = load_pair(name)
m = feature_mask(ref)
bank = synth.RealTextureBank([ref], [m])
off = {"train": 0, "train_tif": 50_000}.get(a.split, 10_000)
rng = np.random.default_rng(a.seed + off)
g = torch.Generator("cuda").manual_seed(a.seed + off)
kinds = synth.FIELD_KINDS
t0 = time.time()
buf = {k: [] for k in ["ref", "def", "flow", "valid", "disc", "kind", "tex"]}
for i in range(a.n):
    if a.split.startswith("train"):
        p = synth.sample_pair(rng, g, a.size, a.size, bank, tex_probs=(0.45, 0.15, 0.40) if a.split == "train" else (0.1, 0.05, 0.85))
        tex = "mix"
        kind = p.kind
    elif a.split == "fem":  # physically based (FEM) fields, held-out textures
        from aidic.fem import FEM_KINDS, fem_field
        kind = FEM_KINDS[i % len(FEM_KINDS)]
        tex = ["gamma", "real"][(i // len(FEM_KINDS)) % 2]
        f = float(rng.uniform(1.5, 3.0)); period = float(rng.uniform(6, 22))
        src = synth.make_source(tex, a.size, a.size, f, period, g, bank)
        fld = fem_field(a.size, a.size, kind, rng)
        p = synth.render_pair(src, fld, a.size, a.size, synth.random_degradation(rng), g)
        kind = "fem_" + kind
    else:  # balanced test set: every kind x every texture
        kind = kinds[i % len(kinds)]
        tex = ["gamma", "speckle", "real"][(i // len(kinds)) % 3]
        f = float(rng.uniform(1.5, 3.0)); period = float(rng.uniform(6, 22))
        src = synth.make_source(tex, a.size, a.size, f, period, g, bank)
        fld = synth.random_field(kind, a.size, a.size, rng)
        p = synth.render_pair(src, fld, a.size, a.size, synth.random_degradation(rng), g)
    buf["ref"].append((p.ref.cpu().numpy() * 255).round().astype(np.uint8))
    buf["def"].append((p.deff.cpu().numpy() * 255).round().astype(np.uint8))
    buf["flow"].append(p.flow.cpu().numpy().astype(np.float32 if not a.split.startswith("train") else np.float16))
    buf["valid"].append(p.valid.cpu().numpy()); buf["disc"].append(p.disc.cpu().numpy())
    buf["kind"].append(kind); buf["tex"].append(tex)
    if len(buf["ref"]) == a.shard or i == a.n - 1:
        k = i // a.shard
        np.savez_compressed(out / f"shard_{k:03d}.npz", **{kk: np.stack(v) for kk, v in buf.items()})
        buf = {kk: [] for kk in buf}
        print(f"{a.split}: {i+1}/{a.n}  {time.time()-t0:.0f}s", flush=True)
