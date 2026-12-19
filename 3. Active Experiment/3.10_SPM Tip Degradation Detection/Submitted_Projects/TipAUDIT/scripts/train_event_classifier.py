"""Train the damage-type classifier (EventNet) on simulated strips.

    .\\py.cmd scripts\\train_event_classifier.py --name event_v1

Each training sample is a window of lines around an alarm (see model.event_window). The
alarm line is drawn at random after the first line on which the damage is visible, with
delays that mimic our detector: usually 0-3 lines for abrupt changes, often 50-250 lines
for gradual blunting. Fixed seed; the real scans are never used here.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tipdet.model import MODEL_DIR, EventNet, event_window, prepare_event
from train_cnn import OBSERVABLE_NM, load


def usable(meta):
    """Indices of damaged strips whose damage becomes visible, and that first visible line."""
    visible = meta["dmax"] > OBSERVABLE_NM
    idx = np.flatnonzero((meta["cls"] > 0) & visible.any(axis=1))
    return idx, visible[idx].argmax(axis=1)


def draw_alarm(rng, cls, first_visible, n_lines):
    """Alarm line for one strip: first visible line plus a detector-like delay."""
    quick = rng.random() < (0.15 if cls == 1 else 0.6)
    delay = rng.integers(0, 4) if quick else rng.integers(0, 250 if cls == 1 else 150)
    return int(min(first_visible + delay, n_lines - 1))


def batch(x, meta, items, alarms, device, flip):
    traces, retraces, masks = [], [], []
    for i, alarm in zip(items, alarms):
        strip = x[i]
        t, r, m = event_window(strip[0], strip[1], alarm)
        traces.append(t); retraces.append(r); masks.append(m)
    trace = torch.from_numpy(np.stack(traces)).to(device)
    retrace = torch.from_numpy(np.stack(retraces)).to(device)
    exists = torch.from_numpy(np.stack(masks)).to(device)
    if flip:  # mirror the fast axis: trace and retrace swap roles
        trace, retrace = retrace.flip(-1), trace.flip(-1)
    pixel = torch.as_tensor(meta["pixel"][items], dtype=torch.float32, device=device)
    target = torch.as_tensor(meta["cls"][items] - 1, dtype=torch.long, device=device)
    return prepare_event(trace, retrace, exists, pixel), target


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--name", default="event_v1")
    parser.add_argument("--train", default="train,trainx")
    parser.add_argument("--holdout", default="holdout,holdoutx")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, meta = load(args.train)
    xh, metah = load(args.holdout)
    idx, first = usable(meta)
    idxh, firsth = usable(metah)
    n_lines = x.shape[2]
    hold_rng = np.random.default_rng(12345)          # fixed alarms for the hold-out strips
    alarmsh = [draw_alarm(hold_rng, metah["cls"][i], f, n_lines) for i, f in zip(idxh, firsth)]
    print(f"train strips {idx.size}, holdout {idxh.size}, device {device}", flush=True)
    net = EventNet().to(device)
    print("parameters:", sum(p.numel() for p in net.parameters()), flush=True)
    steps = args.epochs * (idx.size // args.batch)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    best = None
    for epoch in range(args.epochs):
        net.train()
        started, losses = time.perf_counter(), []
        order = rng.permutation(idx.size)
        for start in range(0, order.size - args.batch + 1, args.batch):
            chosen = np.sort(order[start:start + args.batch])
            items = idx[chosen]
            alarms = [draw_alarm(rng, meta["cls"][i], f, n_lines) for i, f in zip(items, first[chosen])]
            inputs, target = batch(x, meta, items, alarms, device, bool(rng.integers(2)))
            loss = F.cross_entropy(net(inputs), target, label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            optimizer.step()
            scheduler.step()
            losses.append(loss.item())
        net.eval()
        confusion = np.zeros((4, 4), dtype=int)
        with torch.no_grad():
            for start in range(0, idxh.size, 32):
                items = idxh[start:start + 32]
                inputs, target = batch(xh, metah, items, alarmsh[start:start + 32], device, False)
                for t, p in zip(target.cpu().numpy(), net(inputs).argmax(dim=1).cpu().numpy()):
                    confusion[t, p] += 1
        accuracy = np.trace(confusion) / confusion.sum()
        recall = " ".join(f"{confusion[c, c] / max(confusion[c].sum(), 1):.2f}" for c in range(4))
        print(f"epoch {epoch + 1:2d}  train loss {np.mean(losses):.4f}  holdout accuracy {accuracy:.3f}  "
              f"recall blunt/fracture/double/debris {recall}  ({time.perf_counter() - started:.0f} s)", flush=True)
        if best is None or accuracy >= best:
            best = accuracy
            MODEL_DIR.mkdir(exist_ok=True)
            torch.save(net.state_dict(), MODEL_DIR / f"{args.name}.pt")
    print("saved", MODEL_DIR / f"{args.name}.pt", "best holdout accuracy", best)
    print(confusion)


if __name__ == "__main__":
    main()
