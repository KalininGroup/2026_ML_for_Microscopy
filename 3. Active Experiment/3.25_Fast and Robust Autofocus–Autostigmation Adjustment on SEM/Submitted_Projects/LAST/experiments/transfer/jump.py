"""Pair-jump CNN for the transfer experiment. Subcommands:
  pretrain                              DeepFocus parts 0/1 -> trunk weights (df-trunk.pt)
  finetune --group G1 --init scratch|df  SEM-FASTGym pairs of the other two date groups -> cnn-<G>-<init>.pt
  predict  --group G1 --init ...         offline MAE on held-out pairs + jump predictions for L's first move
Use a separate ROCm environment and an explicit scratch directory for mmap frames and outputs."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from last.observations import MOVES, NEIGHBOR_OFFSETS, Episode, load_table, observe

from ..checkpoints import ROOT
from ..checkpoints import load as load_checkpoint
from ..groups import GROUPS

CROP, BATCH, STEPS, LR, WD, SEED = (
    192,
    64,
    6000,
    1e-3,
    1e-4,
    0,
)  # STEPS: fixed budget of the amended schedule (originally four epochs)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Net(nn.Module):
    def __init__(self, w=32):
        super().__init__()

        def blk(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, 2, 1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
                nn.Conv2d(b, b, 3, 1, 1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(inplace=True),
            )

        self.trunk = nn.Sequential(
            blk(2, w),
            blk(w, 2 * w),
            blk(2 * w, 4 * w),
            blk(4 * w, 8 * w),
            blk(8 * w, 8 * w),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(8 * w + 3, 128), nn.ReLU(inplace=True), nn.Linear(128, 3)
        )

    def forward(self, x, m):
        return self.head(torch.cat([self.trunk(x), m], 1))


def pairnorm(
    x,
):  # x (B,2,h,w) float: joint standardization over the pair keeps relative contrast
    mu = x.mean((1, 2, 3), keepdim=True)
    sd = x.std((1, 2, 3), keepdim=True)
    return (x - mu) / (sd + 1e-3)


def crops(A, B, rng, n):
    h, w = A.shape[-2:]
    y = rng.integers(0, h - CROP + 1, n)
    x = rng.integers(0, w - CROP + 1, n)
    return np.stack(
        [
            np.stack(
                [
                    A[i, y[i] : y[i] + CROP, x[i] : x[i] + CROP],
                    B[i, y[i] : y[i] + CROP, x[i] : x[i] + CROP],
                ]
            )
            for i in range(n)
        ]
    )


def train(net, params, sample, n_steps, log, tag):
    opt = torch.optim.AdamW(params, LR, weight_decay=WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, n_steps)
    net.train()
    t0 = time.perf_counter()
    run = 0.0
    for s in range(n_steps):
        x, m, y = sample()
        x = pairnorm(torch.from_numpy(x).float().to(DEV))
        m = torch.from_numpy(m).float().to(DEV)
        y = torch.from_numpy(y).float().to(DEV)
        loss = F.smooth_l1_loss(net(x, m), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sch.step()
        run = 0.98 * run + 0.02 * loss.item() if s else loss.item()
        if s % 500 == 0 or s == n_steps - 1:
            log.append(
                dict(
                    tag=tag,
                    step=s,
                    loss=round(run, 4),
                    secs=round(time.perf_counter() - t0, 1),
                )
            )
            print(log[-1], flush=True)
    return time.perf_counter() - t0


def pretrain(a):
    z = np.load(H / "df-cache.npz")
    meta, imgs = z["meta"], z["imgs"]  # meta: part, series, def, astx, asty, k
    key = meta[:, 0] * 1000 + meta[:, 1]
    series = np.unique(key)
    rng = np.random.default_rng(SEED)
    val = set(rng.choice(series, len(series) // 10, replace=False).tolist())
    base = {k: i for i, (k, kk) in enumerate(zip(key, meta[:, 5])) if kk == 0}
    pairs = [
        (base[k], i)
        for i, (k, kk) in enumerate(zip(key, meta[:, 5]))
        if kk != 0 and k in base
    ]
    tr = [p for p in pairs if key[p[0]] not in val]
    va = [p for p in pairs if key[p[0]] in val]
    lab = meta[:, 2:5].astype(np.float32)
    sd = lab[[b for b, _ in tr]].std(0) + 1e-6

    def sample(P=tr, n=BATCH):
        idx = rng.integers(0, len(P), n)
        b = np.array([P[i][0] for i in idx])
        q = np.array([P[i][1] for i in idx])
        m = np.zeros((n, 3), np.float32)
        m[:, 0] = meta[q, 5] / 10000.0
        return crops(imgs[b], imgs[q], rng, n), m, lab[b] / sd

    torch.manual_seed(SEED)
    net = Net().to(DEV)
    log = []
    steps = a.epochs * len(tr) // BATCH
    secs = train(net, net.parameters(), sample, steps, log, "pretrain")
    net.eval()
    errs = []
    with torch.no_grad():
        for _ in range(20):
            x, m, y = sample(va)
            errs.append(
                np.abs(
                    net(
                        pairnorm(torch.from_numpy(x).float().to(DEV)),
                        torch.from_numpy(m).to(DEV),
                    )
                    .cpu()
                    .numpy()
                    - y
                ).mean(0)
            )
    torch.save(net.trunk.state_dict(), H / "df-trunk.pt")
    info = dict(
        train_pairs=len(tr),
        val_pairs=len(va),
        series=len(series),
        epochs=a.epochs,
        steps=steps,
        secs=round(secs, 1),
        val_mae_std_units=np.mean(errs, 0).round(3).tolist(),
        label_sd=sd.tolist(),
        log=log,
    )
    json.dump(info, open(H / "pretrain.json", "w"), indent=1)
    print(info["val_mae_std_units"], info["secs"])


def frames(vid):  # memory-mapped (frames-npy/ is a byte copy of frames/*.npz imgs/pos)
    return (
        np.load(H / "frames-npy" / f"{vid}.npy", mmap_mode="r"),
        {
            tuple(int(v) for v in p): i
            for i, p in enumerate(np.load(H / "frames-npy" / f"{vid}.pos.npy"))
        },
    )


class Gather:
    """Index rows across several memory-mapped volumes without materializing them."""

    def __init__(self, mms):
        self.mms = mms
        self.off = np.cumsum([0] + [len(m) for m in mms])

    def __getitem__(self, idx):
        idx = np.asarray(idx)
        v = np.searchsorted(self.off, idx, "right") - 1
        return np.stack([self.mms[a][i - self.off[a]] for a, i in zip(v, idx)])


def sem_pairs(vols, tables):
    """All recorded starts p x 12 single-axis moves d with p+d rendered; label expert - p = -p (centred coords)."""
    mms = []
    P = []
    off = 0
    for v in vols:
        imgs, ix = frames(v)
        _, half, z = load_table(tables / f"{v}.npz")
        n = len(imgs)
        mms.append(imgs)
        rec = sorted(
            {tuple(int(c) for c in p) for p, r in zip(z["pos"], z["recorded"]) if r}
        )
        for p in rec:
            for d in NEIGHBOR_OFFSETS:
                q = tuple(a + b for a, b in zip(p, d))
                if q in ix:
                    P.append((off + ix[p], off + ix[q], *d, *[-c for c in p]))
        off += n
    return Gather(mms), np.array(P, np.int32)


def finetune(a):
    train_vols = sum((GROUPS[g] for g in GROUPS if g != a.group), [])
    imgs, P = sem_pairs(train_vols, a.tables)
    rng = np.random.default_rng(SEED)

    def sample(n=BATCH):
        r = P[rng.integers(0, len(P), n)]
        return (
            crops(imgs[r[:, 0]], imgs[r[:, 1]], rng, n),
            r[:, 2:5].astype(np.float32) / 2.0,
            r[:, 5:8].astype(np.float32),
        )

    torch.manual_seed(SEED)
    net = Net().to(DEV)
    if a.init == "df":
        net.trunk.load_state_dict(torch.load(H / "df-trunk.pt"))
    log = []
    steps = STEPS
    secs = train(net, net.parameters(), sample, steps, log, f"{a.group}-{a.init}")
    torch.save(net.state_dict(), H / f"cnn-{a.group}-{a.init}.pt")
    json.dump(
        dict(
            group=a.group,
            init=a.init,
            train_vols=train_vols,
            pairs=len(P),
            steps=steps,
            secs=round(secs, 1),
            log=log,
        ),
        open(H / f"finetune-{a.group}-{a.init}.json", "w"),
        indent=1,
    )


FIVE = [
    (0, 0),
    (0, 388 - CROP),
    (388 - CROP, 0),
    (388 - CROP, 388 - CROP),
    ((388 - CROP) // 2, (388 - CROP) // 2),
]


def predict_pairs(net, A, B, M):
    out = []
    with torch.no_grad():
        for s in range(0, len(A), 128):
            acc = 0
            for y0, x0 in FIVE:
                x = np.stack(
                    [
                        A[s : s + 128, y0 : y0 + CROP, x0 : x0 + CROP],
                        B[s : s + 128, y0 : y0 + CROP, x0 : x0 + CROP],
                    ],
                    1,
                )
                acc = (
                    acc
                    + net(
                        pairnorm(torch.from_numpy(x).float().to(DEV)),
                        torch.from_numpy(M[s : s + 128] / 2.0).float().to(DEV),
                    )
                    .cpu()
                    .numpy()
                )
            out.append(acc / len(FIVE))
    return np.concatenate(out)


def predict(a):
    net = Net().to(DEV)
    net.load_state_dict(torch.load(H / f"cnn-{a.group}-{a.init}.pt"))
    net.eval()
    imgs, P = sem_pairs(GROUPS[a.group], a.tables)
    pr = np.concatenate(
        [
            predict_pairs(
                net,
                imgs[P[s : s + 512, 0]],
                imgs[P[s : s + 512, 1]],
                P[s : s + 512, 2:5].astype(np.float32),
            )
            for s in range(0, len(P), 512)
        ]
    )
    mae = np.abs(pr - P[:, 5:8]).mean(0)
    mae0 = np.abs(P[:, 5:8]).mean(0)  # vs predicting "already there"
    exact = float((np.round(pr).astype(int) == P[:, 5:8]).all(1).mean())
    # jump predictions for L's own first move from every recorded start of the held-out group
    pol = load_checkpoint(a.group)
    cls = list(pol["model"].classes_)
    jumps = {}
    for v in GROUPS[a.group]:
        table, half, z = load_table(a.tables / f"{v}.npz")
        fi, ix = frames(v)
        starts = [
            tuple(int(c) for c in p) for p, r in zip(z["pos"], z["recorded"]) if r
        ]
        X = np.stack(
            [
                observe(Episode(table[s], 25), pol["ch"], pol["mean"], pol["std"])
                for s in starts
            ]
        )
        acts = [cls[k] for k in pol["model"].predict_proba(X).argmax(1)]
        rows = [
            (s, a1)
            for s, a1 in zip(starts, acts)
            if a1 != 0 and tuple(c + d for c, d in zip(s, MOVES[a1])) in ix
        ]
        A = fi[[ix[s] for s, _ in rows]]
        B = fi[[ix[tuple(c + d for c, d in zip(s, MOVES[a1]))] for s, a1 in rows]]
        M = np.array([MOVES[a1] for _, a1 in rows], np.float32)
        pv = predict_pairs(net, A, B, M)
        for (s, a1), p in zip(rows, pv):
            jumps[f"{v}|{s[0]},{s[1]},{s[2]}"] = dict(
                a1=int(a1), pred=[round(float(c), 3) for c in p]
            )
    json.dump(
        dict(
            group=a.group,
            init=a.init,
            pairs=len(P),
            mae=mae.round(3).tolist(),
            mae_zero_baseline=mae0.round(3).tolist(),
            exact_rounded=round(exact, 4),
            jumps=jumps,
        ),
        open(H / f"pred-{a.group}-{a.init}.json", "w"),
    )
    print(
        a.group,
        a.init,
        "MAE",
        mae.round(3),
        "zero-baseline",
        mae0.round(3),
        "exact",
        round(exact, 4),
        "jumps",
        len(jumps),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmd", choices=("pretrain", "finetune", "predict"))
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--init", choices=("scratch", "df"), default="scratch")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument(
        "--work", type=Path, required=True, help="Existing experiment scratch directory"
    )
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    args = parser.parse_args()
    if not args.work.is_dir() or (args.cmd != "pretrain" and not args.group):
        parser.error(
            "Supply an existing --work directory and a group for finetune or predict"
        )
    H = args.work
    {"pretrain": pretrain, "finetune": finetune, "predict": predict}[args.cmd](args)
