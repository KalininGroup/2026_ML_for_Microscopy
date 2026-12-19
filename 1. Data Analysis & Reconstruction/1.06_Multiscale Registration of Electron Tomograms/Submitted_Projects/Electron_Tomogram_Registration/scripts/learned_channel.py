"""Learned evidence channel: leave-one-out evaluation and application to all tomograms.

1. Builds co-registered 2D pairs from the joint fit: low-mag slab projection and each high-mag
   projection resampled into the low-mag frame.
2. Leave-one-out over the reliable tomograms: train on the others, then measure how clearly
   the held-out tomogram's position stands out (margin_z, as in ablation_2d.py) for the
   learned channel, the classical channels, and their fusions.
3. Trains a final model on all reliable tomograms and scores every tomogram (uncertain ones
   against their joint-fit position; unreliable ones: top peaks and agreement across channels).

--synthetic-source medium_other.mrc: the model is trained only on medium-vs-medium pairs (the
aligned medium projection against another reconstruction of the same tilt series, plus degraded
copies of it), never on a high-mag tomogram. All 14 real tomograms are then test data: margins
at the joint-fit positions for the placed ones, top peaks for the rest.

Example:
    python scripts/learned_channel.py --low medium.mrc --high "high/*.mrc" \
        --joint results/joint_isonet/results.json --out results/learned --device cuda
"""

from __future__ import annotations

import argparse
import glob
import json
import time
from pathlib import Path

import numpy as np

from hackathon_alignment.align import coarse_search_2d, downsample, voxel_size_zyx
from hackathon_alignment.channels import evaluate_map, fuse, intensity, membrane, project
from hackathon_alignment.export import high_in_low_frame
from hackathon_alignment.learned import learned_score_map, prep, train
from hackathon_alignment.utils import get_mrc_stack


def top_peaks(m: np.ndarray, radius: int, n: int = 3, sep: int = 40) -> list[tuple[int, int, float]]:
    from hackathon_alignment.channels import zscore_map

    z = zscore_map(m)
    z = np.where(np.isfinite(z), z, -np.inf)
    out = []
    for _ in range(n):
        iy, ix = np.unravel_index(int(np.argmax(z)), z.shape)
        out.append((int(iy + radius), int(ix + radius), round(float(z[iy, ix]), 2)))
        z[max(0, iy - sep):iy + sep + 1, max(0, ix - sep):ix + sep + 1] = -np.inf
    return out


def synthetic_only(args, data, L, L_raw, angles, out, t_start) -> None:
    """Train on medium-vs-medium pairs only; every real tomogram is held out."""
    import pandas as pd
    from scipy.ndimage import gaussian_filter

    from hackathon_alignment.channels import evaluate_map

    other = project(get_mrc_stack(args.synthetic_source), tuple(args.slab))
    if args.train_x_range:
        lo, hi = args.train_x_range
        other = other.astype(np.float32).copy()
        other[:, :lo] = np.nan
        other[:, hi:] = np.nan
        print(f"training templates only from x in [{lo}, {hi})", flush=True)
    rng = np.random.default_rng(0)
    pairs = [(L, prep(other))]
    for sig, noise in ((0.7, 0.5), (1.5, 0.3), (0.0, 0.8)):  # blurred / noisier stand-ins for a high-mag projection
        o = gaussian_filter(other, sig) if sig else other
        o = o + noise * np.nanstd(o) * gaussian_filter(rng.standard_normal(o.shape), 0.6)
        pairs.append((L, prep(o)))
    print(f"training on {len(pairs)} medium-vs-medium pairs, no high-mag data", flush=True)
    model = train(pairs, steps=args.steps, device=args.device)
    import torch

    torch.save(model.state_dict(), out / "learned_synthetic.pt")
    if args.train_only:
        print(f"saved {out / 'learned_synthetic.pt'} ({time.time() - t_start:.0f} s)")
        return
    rows, peaks = [], {}
    for tid, d in data.items():
        lmap, radius = learned_score_map(model, L, d["tmpl"], angles, args.device)
        maps = {"intensity": d["int_map"], "membrane": d["mem_map"], "learned": lmap,
                "fused_classical": fuse([d["int_map"], d["mem_map"]]),
                "fused_all": fuse([d["int_map"], d["mem_map"], lmap])}
        placed = d["rel"] in ("reliable", "uncertain")
        for ch, m in maps.items():
            rows.append({"tomogram": tid, "label": d["rel"], "channel": ch,
                         **evaluate_map(m, radius, d["ref"] if placed else None)})
        peaks[tid] = {ch: top_peaks(m, radius) for ch, m in maps.items()}
        print(f"  ts_{tid} ({d['rel']}): " + ", ".join(
            f"{r['channel']} {r.get('margin_z', float('nan')):.1f}" for r in rows[-len(maps):]), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "learned_synthetic.csv", index=False)
    (out / "learned_synthetic_peaks.json").write_text(json.dumps(peaks, indent=2))
    t = df[df.margin_z.notna()]
    lines = ["# Learned channel trained on medium-vs-medium pairs only", "",
             f"pairs: {len(pairs)}, steps: {args.steps}, device: {args.device}, total {time.time() - t_start:.0f} s", "",
             "mean margin_z over the placed tomograms:", "",
             t.groupby("channel").margin_z.mean().round(2).to_string(), "",
             "hits (best peak within 4 px of the joint-fit position):", "",
             t.assign(hit=t.dist_px <= 4).groupby("channel").hit.sum().to_string(), "",
             "top peak per channel for the unreliable tomograms (y, x, z):", ""]
    for tid, d in data.items():
        if d["rel"] == "unreliable":
            lines.append(f"- ts_{tid}: " + "; ".join(f"{ch} {pk[0]}" for ch, pk in peaks[tid].items()))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--low", required=True)
    p.add_argument("--high", required=True, nargs="+")
    p.add_argument("--joint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--slab", type=int, nargs=2, default=(0, 50))
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--folds", type=int, default=0, help="only the first N leave-one-out folds (0 = all)")
    p.add_argument("--no-final", action="store_true")
    p.add_argument("--train-x-range", type=int, nargs=2, default=None,
                   help="with --synthetic-source: take training templates only with x in [lo, hi) (medium px), "
                        "so a benchmark case outside that range was never seen in training")
    p.add_argument("--train-only", action="store_true", help="with --synthetic-source: save the model and stop")
    p.add_argument("--synthetic-source", default=None,
                   help="train only on medium-vs-medium pairs from this other medium reconstruction (no high-mag data)")
    args = p.parse_args()
    t_start = time.time()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    joint = json.loads(Path(args.joint).read_text())
    sp = json.loads((Path(args.joint).parent / "shared_parameters.json").read_text())
    highs = sorted({f for pat in args.high for f in (glob.glob(pat) or [pat])})
    low = get_mrc_stack(args.low)
    v_low = voxel_size_zyx(args.low)
    L_raw = project(low, tuple(args.slab))
    L = prep(L_raw)
    L_int, L_mem = intensity(L_raw), membrane(L_raw)
    angles = sp["angle"] + np.arange(-1.0, 1.01, 0.5)

    data = {}
    for hp in highs:
        name = Path(hp).stem
        tid = name.split("_ts_")[1][:3]
        r = joint[name]
        high = np.asarray(get_mrc_stack(hp), np.float32)
        M = np.asarray(r["matrix"])
        crop, start = high_in_low_frame(high, M, low.shape)
        h2d = np.full(L.shape, np.nan, np.float32)
        with np.errstate(all="ignore"):
            proj = np.nanmean(crop, axis=0)
        h2d[start[1]:start[1] + proj.shape[0], start[2]:start[2] + proj.shape[1]] = proj
        t2d = project(downsample(high, voxel_size_zyx(hp) / v_low * sp["rel_scale"]))
        ref = (M @ np.r_[(np.asarray(high.shape) - 1) / 2, 1])[1:3]
        ci = coarse_search_2d(L_int, intensity(t2d), angles)
        cm = coarse_search_2d(L_mem, membrane(t2d), angles)
        data[tid] = dict(rel=r["reliability"], pair=(L, prep(h2d)), tmpl=prep(t2d), ref=ref,
                         int_map=ci["best_map"], mem_map=cm["best_map"], radius=ci["radius"])
        print(f"prepared ts_{tid} ({r['reliability']})", flush=True)
    anchors = [k for k, d in data.items() if d["rel"] == "reliable"]
    if args.synthetic_source:
        synthetic_only(args, data, L, L_raw, angles, out, t_start)
        return
    print(f"anchors: {anchors}  |  {time.time() - t_start:.0f}s", flush=True)

    def score_all(model, tid):
        d = data[tid]
        lmap, radius = learned_score_map(model, L, d["tmpl"], angles, args.device)
        assert lmap.shape == d["int_map"].shape, (lmap.shape, d["int_map"].shape)
        return {"intensity": d["int_map"], "membrane": d["mem_map"], "learned": lmap,
                "fused_classical": fuse([d["int_map"], d["mem_map"]]),
                "fused_all": fuse([d["int_map"], d["mem_map"], lmap])}, radius

    rows = []
    folds = anchors[: args.folds] if args.folds else anchors
    for held in folds:
        t0 = time.time()
        print(f"\n=== leave out ts_{held}: train on {[a for a in anchors if a != held]}", flush=True)
        model = train([data[a]["pair"] for a in anchors if a != held], steps=args.steps, device=args.device)
        maps, radius = score_all(model, held)
        for ch, m in maps.items():
            rows.append({"tomogram": held, "split": "leave-one-out", "channel": ch,
                         **evaluate_map(m, radius, data[held]["ref"])})
        print(f"  ts_{held}: " + ", ".join(f"{r['channel']} {r['margin_z']:.1f}" for r in rows[-len(maps):])
              + f"  ({time.time() - t0:.0f}s)", flush=True)
        import pandas as pd

        pd.DataFrame(rows).to_csv(out / "learned_channel.partial.csv", index=False)  # survive a timeout

    peaks = {}
    if not args.no_final:
        print(f"\n=== final model on all anchors {anchors}", flush=True)
        model = train([data[a]["pair"] for a in anchors], steps=args.steps, device=args.device)
        import torch

        torch.save(model.state_dict(), out / "learned_final.pt")
        for tid, d in data.items():
            if d["rel"] == "reliable":
                continue  # already evaluated leave-one-out
            maps, radius = score_all(model, tid)
            trusted = d["rel"] == "uncertain"
            for ch, m in maps.items():
                rows.append({"tomogram": tid, "split": f"final ({d['rel']})", "channel": ch,
                             **evaluate_map(m, radius, d["ref"] if trusted else None)})
            peaks[tid] = {ch: top_peaks(m, radius) for ch, m in maps.items()}
            print(f"  ts_{tid} ({d['rel']}): " + "; ".join(f"{ch} {pk[0]}" for ch, pk in peaks[tid].items()), flush=True)

    import pandas as pd

    df = pd.DataFrame(rows)
    df.to_csv(out / "learned_channel.csv", index=False)
    (out / "unreliable_peaks.json").write_text(json.dumps(peaks, indent=2))
    pd.set_option("display.width", 220)
    t = df[df.margin_z.notna()] if "margin_z" in df else df
    if len(t):
        print("\nmargin_z (reference peak minus best competitor):")
        print(t.pivot(index="tomogram", columns="channel", values="margin_z").round(2).to_string())
        print("\nmean margin_z:", t.groupby("channel").margin_z.mean().round(2).to_dict())
        print("hits (best peak within 4 px):", t.assign(hit=t.dist_px <= 4).groupby("channel").hit.sum().to_dict())
    print(f"\ntotal time {time.time() - t_start:.0f}s on {args.device}")


if __name__ == "__main__":
    main()
