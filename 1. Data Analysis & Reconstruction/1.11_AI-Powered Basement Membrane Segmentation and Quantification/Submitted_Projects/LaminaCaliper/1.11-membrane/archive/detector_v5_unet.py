import sklearn.ensemble  # must precede torch: fixes the libomp clash
"""Detector v5, method B: small 4-level U-Net (16/32/64/128) on the Apple GPU (MPS).

Trained on TRAIN images 11, 17, 26, 28; TRAIN image 38 is held out for checkpoint and
threshold selection (chosen before any result: its ceiling 0.76 is the TRAIN median).
Resumable from results/v5_unet_ckpt.pt. TEST opened once, after detector_v5_frozen.json['unet'].

  python detector_v5_unet.py            # full run
  python detector_v5_unet.py --smoke    # 5 iterations, writes only to results/v5_smoke/, never opens TEST
"""
import json
import sys
import time
import traceback

import numpy as np

import detector_v5_rf as C          # shared helpers (log, criteria, evaluate, finalize ...)
from separation import noise_px

log = C.log
TRAIN_FIT = ["TEM 11", "TEM 17", "TEM 26", "TEM 28"]
VAL = "TEM 38"
PATCH, BATCH, LR = 512, 4, 1e-3
ITERS = 5 if C.SMOKE else 3000
CAP_S = 90 * 60
CKPT_EVERY = 5 if C.SMOKE else 500
THRS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
T0 = time.time()

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
except Exception:
    log("torch unavailable, method B skipped\n" + traceback.format_exc())
    sys.exit(0)

if torch.backends.mps.is_available():
    DEV = torch.device("mps")
else:
    DEV = torch.device("cpu")
    log("WARNING: MPS unavailable, running on CPU with 1/5 of the iterations")
    ITERS = max(5, ITERS // 5)


class Block(nn.Sequential):
    def __init__(self, a, b):
        super().__init__(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, ch=(16, 32, 64, 128)):
        super().__init__()
        self.e = nn.ModuleList([Block(1 if i == 0 else ch[i - 1], c) for i, c in enumerate(ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, stride=2) for i in range(len(ch) - 1, 0, -1)])
        self.d = nn.ModuleList([Block(2 * ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.out = nn.Conv2d(ch[0], 1, 1)

    def forward(self, x):
        skips = []
        for i, b in enumerate(self.e):
            x = b(x)
            if i < len(self.e) - 1:
                skips.append(x); x = Fn.max_pool2d(x, 2)
        for up, b in zip(self.up, self.d):
            x = b(torch.cat([up(x), skips.pop()], 1))
        return self.out(x)


def prep(name):
    img, mask, px = C.load_native(name)
    img5, mask5, px5 = C.to5(img, mask, px)
    z = (img5 - np.median(img5)) / noise_px(img5)
    return z.astype(np.float32), mask5, px5


def make_batch(data, rng):
    X, Y = [], []
    for _ in range(BATCH):
        z, m = data[rng.integers(len(data))]
        H, W = z.shape
        if rng.random() < 0.5:
            pos = np.argwhere(m); r, c = pos[rng.integers(len(pos))]
            r0 = int(np.clip(r - PATCH // 2, 0, H - PATCH)); c0 = int(np.clip(c - PATCH // 2, 0, W - PATCH))
        else:
            r0, c0 = rng.integers(0, H - PATCH + 1), rng.integers(0, W - PATCH + 1)
        x = z[r0:r0 + PATCH, c0:c0 + PATCH].copy(); y = m[r0:r0 + PATCH, c0:c0 + PATCH].astype(np.float32)
        k = rng.integers(4); x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.2, 0.2) + rng.normal(0, rng.uniform(0, 0.3), x.shape)
        X.append(x.copy()); Y.append(y.copy())
    return (torch.from_numpy(np.stack(X)[:, None].astype(np.float32)).to(DEV),
            torch.from_numpy(np.stack(Y)[:, None]).to(DEV))


def gauss_w(n):
    g = np.exp(-((np.arange(n) - (n - 1) / 2) ** 2) / (2 * (n / 4) ** 2))
    return np.outer(g, g).astype(np.float32)


@torch.no_grad()
def infer(net, z):
    net.eval()
    H, W = z.shape
    ph, pw = max(0, PATCH - H), max(0, PATCH - W)
    zz = np.pad(z, ((0, ph), (0, pw)), mode="reflect")
    Hp, Wp = zz.shape
    st = PATCH // 2
    rs = list(range(0, Hp - PATCH + 1, st)); cs = list(range(0, Wp - PATCH + 1, st))
    if rs[-1] != Hp - PATCH: rs.append(Hp - PATCH)
    if cs[-1] != Wp - PATCH: cs.append(Wp - PATCH)
    acc = np.zeros((Hp, Wp), np.float32); wsum = np.zeros((Hp, Wp), np.float32); g = gauss_w(PATCH)
    for r in rs:
        for c in cs:
            x = torch.from_numpy(zz[None, None, r:r + PATCH, c:c + PATCH].copy()).to(DEV)
            p = torch.sigmoid(net(x))[0, 0].float().cpu().numpy()
            acc[r:r + PATCH, c:c + PATCH] += p * g; wsum[r:r + PATCH, c:c + PATCH] += g
    net.train()
    return (acc / np.maximum(wsum, 1e-6))[:H, :W]


def best_threshold(p, mask5, px5):
    sc = [(C.dice(C.clean(p >= t, px5), mask5), t) for t in THRS]
    d, t = max(sc, key=lambda s: (np.nan_to_num(s[0]), -s[1]))
    return d, t, sc


def main():
    log(f"start; device {DEV}; iterations {ITERS}; output dir {C.OUT}")
    C.write_criteria()
    C.d3.init_sep()
    rng = np.random.default_rng(1)
    torch.manual_seed(1)
    fit = TRAIN_FIT[:1] if C.SMOKE else TRAIN_FIT
    data = []
    for n in fit:
        z, m, _ = prep(n); data.append((z, m)); log(f"loaded {n} {z.shape}")
    zv, mv, pxv = prep(VAL)
    # imbalance measured on the training patches as they are sampled
    fr = np.mean([make_batch(data, np.random.default_rng(99))[1].mean().item() for _ in range(25)])
    pos_w = (1 - fr) / max(fr, 1e-6)
    log(f"positive share in sampled patches {fr:.4f} -> BCE pos_weight {pos_w:.1f}")
    net = UNet().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS)
    ck = C.OUT / "v5_unet_ckpt.pt"
    it0, best = 0, dict(dice=-1.0, it=0, thr=0.5)
    if ck.exists():
        s = torch.load(ck, map_location=DEV, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
        it0, best = s["it"], s["best"]
        log(f"resumed from iteration {it0}, best so far {best}")
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_w), dtype=torch.float32, device=DEV))
    t_loop = time.time(); it = it0
    for it in range(it0 + 1, ITERS + 1):
        x, y = make_batch(data, rng)
        lo = net(x)
        p = torch.sigmoid(lo)
        dl = 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        loss = bce(lo, y) + dl
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 50 == 0 or C.SMOKE:
            log(f"iter {it} loss {loss.item():.4f} ({(time.time()-t_loop)/max(it-it0,1):.2f} s/iter)")
        stop = time.time() - T0 > CAP_S
        if it % CKPT_EVERY == 0 or it == ITERS or stop:
            pv = infer(net, zv)
            d, t, sc = best_threshold(pv, mv, pxv)
            log(f"checkpoint {it}: held-out {VAL} Dice {d:.3f} at threshold {t}")
            if d > best["dice"]:
                best = dict(dice=float(d), it=it, thr=float(t))
                torch.save(net.state_dict(), C.OUT / "v5_unet_best.pt")
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it, best=best), ck)
        if stop:
            log("HIT TIME CAP"); break
    if C.SMOKE:
        log("smoke run finished OK (TEST not opened)"); return
    if best["dice"] < 0:
        log("no checkpoint evaluated; U-Net stops without TEST"); return
    net.load_state_dict(torch.load(C.OUT / "v5_unet_best.pt", map_location=DEV))
    pv = infer(net, zv)
    prv = C.clean(pv >= best["thr"], pxv)
    C.evaluate(VAL, prv, mv, pxv, "U-Net", "val_train", best["thr"])
    C.update_json("detector_v5_frozen.json", "unet", dict(
        frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), checkpoint_iteration=best["it"], threshold=best["thr"],
        val_image=VAL, val_dice=best["dice"], trained_on=fit, iterations_run=it, pos_weight=float(pos_w),
        device=str(DEV)))
    log(f"FROZEN unet: checkpoint {best['it']}, threshold {best['thr']}")
    rows = []
    for name in C.TEST:
        try:
            z, m, px5 = prep(name)
            pr = C.clean(infer(net, z) >= best["thr"], px5)
            np.save(C.OUT / f"v5_pred_unet_{name.replace(' ', '_')}.npy", pr)
            rows.append(C.evaluate(name, pr, m, px5, "U-Net", "test", best["thr"]))
        except Exception:
            log(f"ERROR on TEST {name}\n" + traceback.format_exc())
    if rows:
        j = C.judge(rows); j["test_images_run"] = len(rows)
        C.update_json("detector_v5_outcome.json", "unet", j)
        log("U-Net TEST verdict:", json.dumps(j))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FATAL in U-Net main\n" + traceback.format_exc())
    C.guarded(C.finalize)
    log("U-Net script done")
