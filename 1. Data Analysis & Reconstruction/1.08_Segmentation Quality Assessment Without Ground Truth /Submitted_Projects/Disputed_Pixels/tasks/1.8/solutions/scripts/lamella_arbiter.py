"""1.8 lamella: run the label-free consensus arbiter on every image, write per-candidate features and save
per-image flag maps (prob of each candidate's label being wrong on disputed pixels). key.csv is NOT read here.
Usage: python -I lamella_arbiter.py <dir with data.csv data/> [workers] [--dino]"""
import sys, os, time, numpy as np, pandas as pd, tifffile
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seg_arbiter import filter_stack, arbitrate

R = sys.argv[1].rstrip("/") + "/"
S = list("ABCD")
OUT = R + "../lamella_flags/"
DINO = "--dino" in sys.argv


def dino_feats(img):
    """DINOv2-small patch features (PCA to 16 dims), bilinearly upsampled to pixel grid."""
    import torch
    from transformers import AutoModel
    global _M
    if "_M" not in globals():
        _M = AutoModel.from_pretrained("facebook/dinov2-small").eval()
    h, w = img.shape
    H, W = 518, 784  # multiples of 14, keeps aspect 2:3
    x = torch.from_numpy(img)[None, None]
    x = torch.nn.functional.interpolate(x, (H, W), mode="bilinear").repeat(1, 3, 1, 1)
    x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        t = _M(pixel_values=x).last_hidden_state[0, 1:]  # (N, 384)
    t = t.reshape(H // 14, W // 14, -1).numpy()
    flat = t.reshape(-1, t.shape[-1]); flat = flat - flat.mean(0)
    u, s, vt = np.linalg.svd(flat, full_matrices=False)
    pc = (flat @ vt[:16].T).reshape(H // 14, W // 14, 16)
    pc = torch.from_numpy(pc).permute(2, 0, 1)[None]
    return torch.nn.functional.interpolate(pc, (h, w), mode="bilinear")[0].permute(1, 2, 0).numpy().astype(np.float32)


def per_image(row):
    import torch; torch.set_num_threads(1)
    img = tifffile.imread(R + row["image"]).astype(np.float32)
    lo, hi = np.percentile(img, [0.5, 99.5]); img = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    labs = [tifffile.imread(R + row["label_" + s]).astype(np.int64) for s in S]
    feat = filter_stack(img)
    if DINO:
        feat = np.concatenate([feat, dino_feats(img)], -1)
    res, pm, disputed = arbitrate(feat, labs, 5, np.random.default_rng(0))
    if pm is not None:
        di, p = pm
        np.savez_compressed(OUT + row["image_id"] + ".npz", di=di.astype(np.int32), p=p.astype(np.float16), shape=img.shape)
    tag = "dino_" if DINO else ""
    return [{"image_id": row["image_id"], "slot": s, f"{tag}arb_logp": r["arb_logp"], f"{tag}arb_acc": r["arb_acc"],
             "n_disputed": r["n_disputed"]} for s, r in zip(S, res)]


if __name__ == "__main__":
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    d = pd.read_csv(R + "data.csv")
    nw = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
    with Pool(nw) as p:
        rows = [r for res in p.map(per_image, [r for _, r in d.iterrows()]) for r in res]
    fn = R + ("../lamella_arbiter_dino.csv" if DINO else "../lamella_arbiter.csv")
    pd.DataFrame(rows).to_csv(fn, index=False)
    print(f"rows {len(rows)} -> {fn} wall_s {time.time() - t0:.1f}")
