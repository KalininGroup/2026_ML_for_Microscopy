"""Learned proposer: a small CNN that maps a pseudo-experiment to 86 cascade log-probabilities.

Role: propose, never decide. Its output only chooses which cascades get the exact fit; it is not multiplied into
the final probabilities (the fit already uses the same map, so that would count the evidence twice).

Input (3 channels on the fixed Wong 2020 low-resolution grid, 188 bias x 101 gate, pooled 2x along bias):
  0  current, each column divided by its norm (scale-free: set-point, jitter and glitches drop out)
  1  dI/dV, each column divided by its median absolute value, clipped to [-3, 10]
  2  mask: 1 where the gate column exists (columns outside the cascade's filling range are clipped by the generator)

Training data are drawn exactly like the official set: uniform cascade, profile and level uniform, params_for with
jitter (0.7, 1.3), generator with noise. Needs torch (CPU is enough: ~2e5 maps in a few hours on 8 cores).

    python -m cascade_hunters.hunt.cnn train --n 200000 --epochs 6 --out models/cnn.pt --workers 8
"""
import argparse, json, time
from pathlib import Path
import numpy as np

NB, NG = 188, 101
GATE0, DGATE = -50.0, 1.0


def featurise(current, didv, gate):
    """(3, 94, 101) float32 array from one map (any subset of the Wong low-res gate grid)."""
    x = np.zeros((3, NB, NG), np.float32)
    j = np.clip(np.round((np.asarray(gate) - GATE0) / DGATE).astype(int), 0, NG - 1)
    cur = np.asarray(current, float); dv = np.asarray(didv, float)
    cn = np.linalg.norm(cur, axis=0, keepdims=True); cn[cn < 1e-12] = 1
    dm = np.median(np.abs(dv), axis=0, keepdims=True); dm[dm < 1e-12] = 1
    x[0][:, j] = (cur / cn)[:NB] * np.sqrt(NB)
    x[1][:, j] = np.clip(dv / dm, -3, 10)[:NB]
    x[2][:, j] = 1
    return np.nan_to_num(x.reshape(3, NB // 2, 2, NG).mean(2))


def _net(n_classes):
    import torch.nn as nn

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(),
                             nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU(), nn.MaxPool2d(2))
    return nn.Sequential(block(3, 24), block(24, 48), block(48, 96), block(96, 128),
                         nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten(), nn.Dropout(0.2),
                         nn.Linear(128 * 8, 256), nn.GELU(), nn.Linear(256, n_classes))


def load_model(path):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = _net(len(ck["classes"])); m.load_state_dict(ck["state"]); m.eval()
    return m, ck["classes"]


def predict_logp(model, current, didv, gate):
    import torch
    with torch.no_grad():
        x = torch.from_numpy(featurise(current, didv, gate)[None])
        return torch.log_softmax(model(x), 1)[0].numpy()


# ---- data
def _draw(args):
    """One training map: (features, class index). args = (seed, names)."""
    seed, names = args
    from ..forward import params_for, PROFILES, LEVELS, Grid, make_pseudo
    from ..io import load_theory
    r = np.random.default_rng(seed)
    k = int(r.integers(len(names)))
    c = _CACHE.get(names[k]) or _CACHE.setdefault(names[k], load_theory(names[k]))
    prof = list(PROFILES)[int(r.integers(len(PROFILES)))]
    lev = list(LEVELS)[int(r.integers(len(LEVELS)))]
    for _ in range(20):
        p = params_for(PROFILES[prof], LEVELS[lev], r, jitter=(0.7, 1.3))
        try:
            pe = make_pseudo(c, p, Grid.like("wong2020-low"), r, max_nu_gap=0.31)
            break
        except ValueError:
            continue
    return featurise(pe["current"].astype(np.float32), pe["didv"].astype(np.float32), pe["gate"]), k


_CACHE = {}


def make_data(names, n, seed, workers=1):
    seeds = np.random.default_rng(seed).integers(2**31, size=n)
    jobs = [(int(s), names) for s in seeds]
    if workers > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            res = pool.map(_draw, jobs, chunksize=64)
    else:
        res = [_draw(j) for j in jobs]
    X = np.stack([r[0] for r in res]).astype(np.float16)
    y = np.array([r[1] for r in res], np.int64)
    return X, y


def train(names, n=200000, n_val=5000, epochs=6, batch=128, lr=2e-3, seed=0, workers=1, out="models/cnn.pt",
          threads=None):
    import torch, torch.nn as nn
    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(seed)
    t0 = time.time()
    X, y = make_data(names, n, seed, workers)
    Xv, yv = make_data(names, n_val, seed + 1, workers)
    print(f"data: {n} train + {n_val} val maps in {time.time() - t0:.0f}s", flush=True)
    m = _net(len(names))
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * int(np.ceil(n / batch))
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.05)
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    for ep in range(epochs):
        m.train(); perm = torch.randperm(n); tot = 0
        for i in range(0, n, batch):
            b = perm[i:i + batch]
            loss = lossf(m(Xt[b].float()), yt[b])
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += float(loss.detach()) * len(b)
        rec = evaluate(m, Xv, yv)
        print(f"epoch {ep + 1}/{epochs}: train loss {tot / n:.3f}  val top1 {rec[1]:.3f} top5 {rec[5]:.3f} "
              f"top10 {rec[10]:.3f}  [{time.time() - t0:.0f}s]", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), classes=list(names), recall=rec, n_train=n), out)
    return m, rec


def evaluate(m, Xv, yv, ks=(1, 5, 10, 20)):
    import torch
    m.eval(); ranks = []
    with torch.no_grad():
        for i in range(0, len(yv), 512):
            lo = m(torch.from_numpy(Xv[i:i + 512]).float()).numpy()
            order = np.argsort(-lo, 1)
            ranks.extend(int(np.where(order[j] == yv[i + j])[0][0]) for j in range(len(lo)))
    ranks = np.array(ranks)
    return {k: float(np.mean(ranks < k)) for k in ks}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--n_val", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="models/cnn.pt")
    a = ap.parse_args(argv)
    from ..io import theory_index
    names = [r["name"] for r in theory_index()]
    _, rec = train(names, a.n, a.n_val, a.epochs, a.batch, a.lr, a.seed, a.workers, a.out, a.threads)
    Path(a.out).with_suffix(".json").write_text(json.dumps(dict(recall=rec, n=a.n, epochs=a.epochs), indent=1))


if __name__ == "__main__":
    main()
