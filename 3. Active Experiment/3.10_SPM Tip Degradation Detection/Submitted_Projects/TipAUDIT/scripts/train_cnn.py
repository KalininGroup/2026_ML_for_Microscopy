"""Train the causal CNN on simulated strips (data/sim/, see make_sim_data.py).

    .\\py.cmd scripts\\train_cnn.py --name cnn_v1
    .\\py.cmd scripts\\train_cnn.py --name cnn_v2 --train train,trainx --holdout holdout,holdoutx --epochs 30

Target for line t ("is damage visible by now?"): 1 if the tip has changed and at least
one of the last 33 lines (the network's field of view) differs from its healthy image
by more than 0.3 nm, the organizers' own observability criterion. Lines after the onset
where nothing is visible yet are labelled 0, so the network learns evidence, not luck.
Fixed seed; the real scans are never used here.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.model import MODEL_DIR, RECEPTIVE_LINES, TipNet, prepare

OBSERVABLE_NM = 0.3
SKIP_TOP, SKIP_BOTTOM = RECEPTIVE_LINES, 8   # lines without full context / near the strip edge


META_KEYS = ("pixel", "cls", "onset", "dmax", "radius")


class Strips:
    """Several strip files read as one array: strips[i] -> (2, lines, columns)."""

    def __init__(self, arrays):
        self.arrays = arrays
        self.offsets = np.cumsum([0] + [a.shape[0] for a in arrays])
        self.shape = (int(self.offsets[-1]), *arrays[0].shape[1:])

    def __getitem__(self, i):
        part = int(np.searchsorted(self.offsets, i, side="right")) - 1
        return self.arrays[part][i - self.offsets[part]]


def load(names):
    """Load one or more comma-separated strip sets (see make_sim_data.py)."""
    folder = paths.REPO / "data" / "sim"
    names = names.split(",")
    metas = [np.load(folder / f"{name}_meta.npz") for name in names]
    meta = {key: np.concatenate([m[key] for m in metas]) for key in META_KEYS}
    return Strips([np.load(folder / f"{name}_x.npy", mmap_mode="r") for name in names]), meta


def targets(meta):
    """Per-line targets and weights for every strip: arrays (N, lines)."""
    dmax, onset, cls = meta["dmax"], meta["onset"], meta["cls"]
    n, lines = dmax.shape
    visible = dmax > OBSERVABLE_NM
    deg = np.zeros((n, lines), dtype=np.float32)
    weight = np.ones((n, lines), dtype=np.float32)
    for i in range(n):
        if cls[i] == 0:
            continue
        seen = np.flatnonzero(visible[i])
        if seen.size == 0:
            continue
        # visible within the last RECEPTIVE_LINES lines
        recent = np.convolve(visible[i].astype(np.float32), np.ones(RECEPTIVE_LINES), mode="full")[:lines] > 0
        deg[i] = recent
        deg[i, :onset[i]] = 0
        first = int(seen[0])
        weight[i, first:first + 6] = 6.0          # reward speed: the first visible lines count most
    weight[:, :SKIP_TOP] = 0
    weight[:, lines - SKIP_BOTTOM:] = 0
    cls_t = np.where(deg > 0, cls[:, None], 0).astype(np.int64)
    radius_ok = np.isin(cls, (0, 1, 2))[:, None] & (weight > 0)
    return deg, weight, cls_t, np.log(meta["radius"]).astype(np.float32), radius_ok.astype(np.float32)


def batch_tensors(x, idx, device, flip):
    raw = torch.from_numpy(np.stack([x[i] for i in idx])).to(device)
    trace, retrace = raw[:, 0], raw[:, 1]
    if flip:  # mirror the fast axis: trace and retrace swap roles
        trace, retrace = retrace.flip(-1), trace.flip(-1)
    return trace, retrace


def loss_fn(out, deg, weight, cls_t, logr, radius_ok):
    bce = F.binary_cross_entropy_with_logits(out[:, 0], deg, reduction="none")
    l_deg = (bce * weight).sum() / weight.sum()
    ce = F.cross_entropy(out[:, 1:6], cls_t, reduction="none")
    mask = (weight > 0).float()
    l_cls = (ce * mask).sum() / mask.sum()
    l_rad = (((out[:, 6] - logr) ** 2) * radius_ok).sum() / radius_ok.sum().clamp(min=1)
    return l_deg + 0.3 * l_cls + 0.2 * l_rad, (l_deg.item(), l_cls.item(), l_rad.item())


@torch.no_grad()
def evaluate(net, x, meta, tgt, device, batch=16):
    """Loss on held-out strips, plus alarm statistics at a 5 % strip false-alarm rate."""
    net.eval()
    n = x.shape[0]
    losses, probs = [], []
    for start in range(0, n, batch):
        idx = np.arange(start, min(n, start + batch))
        trace, retrace = batch_tensors(x, idx, device, False)
        pixel = torch.as_tensor(meta["pixel"][idx], dtype=torch.float32, device=device)
        out = net(prepare(trace, retrace, pixel))
        parts = [torch.as_tensor(t[idx], device=device) for t in tgt]
        losses.append(loss_fn(out, *parts)[0].item())
        probs.append(torch.sigmoid(out[:, 0]).cpu().numpy())
    p = np.concatenate(probs)
    p[:, :SKIP_TOP] = 0
    cls, onset = meta["cls"], meta["onset"]
    peaks = np.sort(p[cls == 0].max(axis=1))[::-1]
    tau = peaks[int(0.05 * peaks.size)] + 1e-9
    seen = meta["dmax"] > OBSERVABLE_NM
    delays = {c: [] for c in range(1, 5)}
    premature = 0
    for i in np.flatnonzero(cls > 0):
        if p[i, :onset[i]].max() >= tau:
            premature += 1
            continue
        first = np.flatnonzero(seen[i])
        if first.size == 0:
            continue
        hits = np.flatnonzero(p[i, onset[i]:] >= tau)
        delays[cls[i]].append(hits[0] + onset[i] - first[0] if hits.size else 999)
    summary = {c: (float(np.mean(np.array(v) <= 3)), float(np.mean(np.array(v) <= 30))) for c, v in delays.items()}
    return float(np.mean(losses)), tau, premature / max((cls > 0).sum(), 1), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default="cnn_v1")
    parser.add_argument("--train", default="train", help="comma-separated strip sets")
    parser.add_argument("--holdout", default="holdout", help="comma-separated strip sets")
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, meta = load(args.train)
    xh, metah = load(args.holdout)
    tgt, tgth = targets(meta), targets(metah)
    print(f"train strips {x.shape[0]}, holdout {xh.shape[0]}, device {device}, "
          f"positive line share {tgt[0][tgt[1] > 0].mean():.3f}", flush=True)
    net = TipNet().to(device)
    print("parameters:", sum(p.numel() for p in net.parameters()), flush=True)
    steps = args.epochs * (x.shape[0] // args.batch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best = None
    for epoch in range(args.epochs):
        net.train()
        started, running = time.perf_counter(), []
        order = rng.permutation(x.shape[0])
        for start in range(0, order.size - args.batch + 1, args.batch):
            idx = np.sort(order[start:start + args.batch])
            flip = bool(rng.integers(2))
            trace, retrace = batch_tensors(x, idx, device, flip)
            pixel = torch.as_tensor(meta["pixel"][idx], dtype=torch.float32, device=device)
            out = net(prepare(trace, retrace, pixel))
            loss, parts = loss_fn(out, *[torch.as_tensor(t[idx], device=device) for t in tgt])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            running.append(parts)
        val_loss, tau, premature, summary = evaluate(net, xh, metah, tgth, device)
        mean = np.mean(running, axis=0)
        caught = "  ".join(f"c{c}: {100 * a:.0f}/{100 * b:.0f}" for c, (a, b) in summary.items())
        print(f"epoch {epoch + 1:2d}  train deg/cls/rad {mean[0]:.4f} {mean[1]:.4f} {mean[2]:.4f}  "
              f"holdout loss {val_loss:.4f}  tau {tau:.3f}  premature {100 * premature:.0f}%  "
              f"caught within 3/30 lines of first visible: {caught}  ({time.perf_counter() - started:.0f} s)",
              flush=True)
        if best is None or val_loss < best:
            best = val_loss
            MODEL_DIR.mkdir(exist_ok=True)
            torch.save(net.state_dict(), MODEL_DIR / f"{args.name}.pt")
    print("saved", MODEL_DIR / f"{args.name}.pt", "best holdout loss", best)


if __name__ == "__main__":
    main()
