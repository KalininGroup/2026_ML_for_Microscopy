"""3.19 Know When to Stop: carbide segmenters, specimen held out. One private Kaggle script kernel, both T4s.
Every subset of specimens that the protocol needs is trained: pairs (outer folds) and singles (the cross-fitting used to fit the
reliability gate without ever touching the held-out specimen). Nothing is selected on held-out data: fixed iterations, last weights."""
import itertools, json, os, subprocess, sys, time
OUT, W = "/kaggle/working", "/kaggle/tmp/rs"
ITERS, BS, CROP = 1200, 12, 384
ARCH = [("resnet34", 0), ("efficientnet-b3", 1), ("resnet34", 2), ("efficientnet-b3", 3)]
if len(sys.argv) < 2 or not sys.argv[1].isdigit():
    T0 = time.time(); sh = lambda c: subprocess.run(c, shell=True, check=True)
    sh("pip install -q segmentation-models-pytorch 'openpyxl>=3.1' 2>&1 | tail -2; nvidia-smi -L")
    sh(f"git clone -q https://github.com/DL4EM/michack3-reliable-sem {W}")
    for k in range(8):                                     # Zenodo sometimes answers 504
        if subprocess.run(f"cd {W} && PYTHONPATH=src python scripts/download_data.py | tail -2", shell=True).returncode == 0 and os.path.exists(f"{W}/data/processed/index.json"): break
        time.sleep(30)
    print("data", round(time.time() - T0), "s", flush=True)
    import torch; n = max(torch.cuda.device_count(), 1)
    P = [subprocess.Popen(f"CUDA_VISIBLE_DEVICES={g} python -u {os.path.abspath(__file__)} {g} {n} 2>&1 | tee {OUT}/gpu{g}.log", shell=True) for g in range(n)]
    [p.wait() for p in P]; print("ALL DONE", round(time.time() - T0), "s"); sys.exit()

import numpy as np, torch, torch.nn.functional as F, segmentation_models_pytorch as smp
from PIL import Image
sys.path.insert(0, W + "/src"); from reliable_sem.core import Dataset
G, N = int(sys.argv[1]), int(sys.argv[2]); D = Dataset(W + "/data/processed"); VIEWS = ("bse_low", "bse_high", "se_low", "se_high"); dev = "cuda"
def norm(a):
    a = a.astype(np.float32); lo, hi = np.percentile(a, [1, 99]); return np.clip((a - lo) / max(hi - lo, 1e-6), -0.2, 1.2).astype(np.float32)
FULL = {}
for r in D.regions:                                        # training specimens are used at full frame, test is the standard crop
    v = {k: torch.tensor(norm(np.asarray(Image.open(f"{W}/data/raw/Images/{r['views'][k]['file_id']}.png").convert("L"))), device=dev) for k in VIEWS}
    m = np.asarray(Image.open(f"{W}/data/raw/Masks/{r['views']['bse_high']['file_id']}_Mask.png").convert("RGB"))
    FULL[r["roi"]] = (v, torch.tensor(np.all(m == (255, 0, 255), -1).astype(np.float32), device=dev))
SPEC = sorted({r["specimen"] for r in D.regions})

def batch(rng, rois):
    X, Y = [], []
    for _ in range(BS):
        v, m = FULL[rois[rng.integers(len(rois))]]; im = v[VIEWS[rng.choice(4, p=[.35, .35, .15, .15])]]
        s = float(np.exp(rng.uniform(np.log(.3), np.log(.85)))); th = rng.uniform(0, 2 * np.pi) if rng.random() < .5 else rng.integers(4) * np.pi / 2
        h, w = im.shape; half = CROP / s / 2; lo = min(half, h / 2, w / 2); cy, cx = float(rng.uniform(lo, h - lo)), float(rng.uniform(lo, w - lo)); fl = int(rng.choice([-1, 1])); ct, st = float(np.cos(th)), float(np.sin(th))
        t = torch.linspace(-half, half, CROP, device=dev); yy, xx = torch.meshgrid(t, t * fl, indexing="ij")
        gx = xx * ct - yy * st + cx; gy = xx * st + yy * ct + cy
        g = torch.stack([gx / (w - 1) * 2 - 1, gy / (h - 1) * 2 - 1], -1)[None].float()
        k = max(1, int(round(1 / s))); src = im[None, None]
        if k > 1: src = F.avg_pool2d(src, k, 1, k // 2, count_include_pad=False)
        a = F.grid_sample(src, g, padding_mode="reflection", align_corners=True)[0, 0]; y = (F.grid_sample(m[None, None], g, padding_mode="reflection", align_corners=True)[0, 0] > .5).float()
        a = (a.clamp(0, 1) + 1e-4) ** float(np.exp(rng.normal(0, .35))); a = (a - .5) * float(np.exp(rng.normal(0, .25))) + .5 + rng.normal(0, .12)
        gr = torch.linspace(-1, 1, CROP, device=dev); a = a + rng.normal(0, .06) * gr[None] + rng.normal(0, .06) * gr[:, None]
        if rng.random() < .5: a = a + torch.randn_like(a) * rng.uniform(0, .18)
        if rng.random() < .25: a = F.avg_pool2d(a[None, None], 3, 1, 1)[0, 0]
        X.append(a); Y.append(y)
    return torch.stack(X)[:, None], torch.stack(Y)[:, None]
pre = lambda x: ((x - .45) / .25).repeat(1, 3, 1, 1)

def train(rois, arch, seed):
    torch.manual_seed(seed); rng = np.random.default_rng(1000 + seed); net = smp.Unet(arch, encoder_weights="imagenet").to(dev)
    o = torch.optim.AdamW([{"params": net.encoder.parameters(), "lr": 2e-4}, {"params": [p for n, p in net.named_parameters() if not n.startswith("encoder")], "lr": 1e-3}], weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(o, [3e-4, 1.5e-3], total_steps=ITERS); sc = torch.amp.GradScaler()
    for i in range(ITERS):
        x, y = batch(rng, rois)
        with torch.autocast("cuda"): p = net(pre(x))
        p = p.float(); q = p.sigmoid(); dice = 1 - (2 * (q * y).sum((1, 2, 3)) + 1) / (q.sum((1, 2, 3)) + y.sum((1, 2, 3)) + 1)
        loss = F.binary_cross_entropy_with_logits(p, y) + dice.mean(); o.zero_grad(); sc.scale(loss).backward(); sc.step(o); sc.update(); sch.step()
        if i % 300 == 299: print("   ", i + 1, round(loss.item(), 3), flush=True)
    return net.eval()

@torch.no_grad()
def predict(net, a):
    x = torch.tensor(norm(a), device=dev)[None, None].clamp(0, 1); P = []
    for s in (.375, .5, .6875):
        n = int(round(a.shape[0] * s / 32)) * 32; y = F.interpolate(x, (n, n), mode="bilinear", antialias=True); p = 0
        for k in range(4):
            for f in (0, 1):
                z = torch.rot90(y, k, (2, 3)); z = z.flip(3) if f else z
                with torch.autocast("cuda"): q = net(pre(z)).float().sigmoid()
                q = q.flip(3) if f else q; p = p + torch.rot90(q, -k, (2, 3)) / 8
        P.append(F.interpolate(p, (512, 512), mode="bilinear", antialias=True)[0, 0])
    return torch.stack(P)

jobs = [(t, a, s) for a, s in ARCH for t in [c for k in (2, 1) for c in itertools.combinations(SPEC, k)]]; res = []
for t, arch, seed in jobs[G::N]:
    t0 = time.time(); net = train([r["roi"] for r in D.regions if r["specimen"] in t], arch, seed); keep = {}
    for r in D.regions:
        if r["specimen"] in t: continue
        y = D.label(r["roi"]); y2 = y.reshape(512, 2, 512, 2).mean((1, 3)) >= .5
        for v in VIEWS:
            p = predict(net, D.image(r["roi"], v)); m = p.mean(0); h = (m > .5).cpu().numpy()
            keep[f"{r['roi']}__{v}"] = (m * 255).round().byte().cpu().numpy()
            res.append(dict(train=list(t), arch=arch, seed=seed, roi=r["roi"], specimen=r["specimen"], view=v, true=float(y.mean()), hard=float(h.mean()), soft=float(m.mean()), hard_scales=[float((q > .5).float().mean()) for q in p], iou=float((h & y2).sum() / max((h | y2).sum(), 1))))
    np.savez_compressed(f"{OUT}/prob_{'+'.join(t)}_{arch}_{seed}.npz", **keep); json.dump(res, open(f"{OUT}/res_gpu{G}.json", "w"))
    e = {v: round(float(np.mean([100 * abs(q["hard"] - q["true"]) for q in res if q["train"] == list(t) and q["seed"] == seed and q["view"] == v])), 2) for v in VIEWS}
    print(t, arch, seed, round(time.time() - t0), "s  MAE pp", e, flush=True)
