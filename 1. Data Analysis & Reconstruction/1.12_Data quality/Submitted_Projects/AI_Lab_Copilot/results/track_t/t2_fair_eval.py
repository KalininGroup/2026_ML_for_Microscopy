"""Track T, T2: fair evaluation of the tip network on windows where the tip change is visible, against Villarrubia.

    conda run -n microhack --no-capture-output python results/track_t/t2_fair_eval.py <checkpoint.pt> [n_entries]
    conda run -n microhack python results/track_t/t2_fair_eval.py --plot      # redraw from t2_fair_eval.json

All entries of tune and tune_sparse are regenerated (sparse scenes in the current version) and cut into the same 12
windows per scan as the training data (`data.choose_windows`, `data.prepare`). Per window:
- visibility: max over the newest STRIPE lines and the window's columns of |contact image with the true tip -
  contact image with the nominal tip| (nm), as track A's `vis` (organisers: a line is observable above 0.3 nm);
- kernel error of four estimates of the newest line's tip: mean |estimate - truth| (nm), both clipped at the
  reachable relief, averaged over the pixels where EITHER tip reaches above that depth (`union_l1`; bounded by the
  relief; the training loss `tipnet.kernel_l1` divides by the true tip's pixels only and explodes for broad
  estimates such as an uninformed Villarrubia bound):
  the network; the nominal tip (do nothing); Villarrubia on the window's trace since the change (rows
  max(L - 127, onset)..L; told where the change is, which the network is not); Villarrubia on the whole scan since
  the change (all 1024 columns, rows onset..L, more data than the network sees). Villarrubia: `copilot.tip.villarrubia
  .estimate_tip`, partial mode, thresh 3 sigma of the trace noise (from column differences), tip 81 x 145 px.
Writes t2_fair_eval.png and t2_fair_eval.json next to this script.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from copilot.learned import data   # noqa: E402
from copilot.official import datasets   # noqa: E402

OUT = Path(__file__).resolve().parent
LISTS = ("tune", "tune_sparse")
VISIBLE_NM = 0.3


def union_l1(pred, target, relief):
    """Mean |pred - target| over the pixels where either kernel reaches above -relief (both clipped there)."""
    import torch
    floor = -relief.view(-1, 1, 1)
    a, b = torch.maximum(pred, floor), torch.maximum(target, floor)
    count = ((a > floor) | (b > floor)).flatten(1).sum(1).clamp(min=1)
    return (a - b).abs().flatten(1).sum(1) / count


def _vill(img, shape):
    from copilot.tip.villarrubia import estimate_tip
    sigma = float(np.median(np.abs(np.diff(img, axis=1)))) / 0.6745 / np.sqrt(2)
    tip, _ = estimate_tip(img, shape, thresh=3 * max(sigma, 0.01))
    return tip


VILLARRUBIA = os.environ.get("T2_NO_VILL") is None      # T2_NO_VILL=1 skips Villarrubia (model comparisons)


def entry(job):
    """Everything per window of one list entry except the network (no torch in the workers)."""
    name, i = job
    lab = datasets.label(name, i)
    scan = datasets.generate(lab)
    _, tips, twin = datasets._sim()
    px = lab["pixel_size_nm"]
    kind = tips.CLASSES[lab["degradation_class"]]
    sched = tips.tip_schedule(kind, lab["onset_line"], **({} if kind == "clean" else lab["tip_params"]))
    from copilot.contracts import TipParams
    from copilot.learned.tipnet import pack_tip
    offset = np.array([s.z_offset_nm for s in sched])[:, None]
    clean = twin.dilate_rows(scan["true_surface"], tips.tip_schedule("clean", -1), px)
    diff = np.abs(scan["ideal"].astype(np.float64) - offset - clean)
    hy, hx = (int(np.ceil(h / px)) for h in data.KERNEL_HALF)
    shape = (2 * data.KERNEL_HALF[0] + 1, 2 * data.KERNEL_HALF[1] + 1)
    onset = lab["onset_line"]
    trace = scan["height_trace"].astype(np.float64)
    whole = {}
    rows = []
    for line, c0 in data.choose_windows(lab):
        x = data.prepare(scan["height_trace"], scan["height_retrace"], line, c0)
        tip = TipParams.from_auburn(sched[line])
        r_rows = slice(max(0, line - data.STRIPE + 1 - hy), min(datasets.N, line + hy + 1))
        r_cols = slice(max(0, c0 - hx), min(datasets.N, c0 + data.WIDTH + hx))
        changed = 0 <= onset <= line
        rec = {"x": x, "tip": pack_tip(tip), "relief": float(np.ptp(scan["true_surface"][r_rows, r_cols])),
               "cls": lab["degradation_class"] if changed else 0, "pixel": px, "line": line, "onset": onset,
               "vis": float(diff[line - data.STRIPE + 1: line + 1, c0: c0 + data.WIDTH].max()),
               "radius": tip.effective_radius_nm, "entry": f"{name}_{i:05d}",
               "kind": lab["sample_category"], "vill_window": None, "vill_scan": None}
        if changed and VILLARRUBIA:
            seg0 = max(line - data.CONTEXT + 1, onset)
            rec["vill_window"] = _vill(x[0, seg0 - (line - data.CONTEXT + 1):].astype(np.float64), shape)
            seg = trace[onset: line + 1]
            if line not in whole:
                whole[line] = _vill(seg - np.median(seg, axis=1, keepdims=True), shape)
            rec["vill_scan"] = whole[line]
        rows.append(rec)
    return rows


def plot(summary: dict, tag: str = "") -> None:
    """Bar chart of the mean tip error per class on visible windows, four estimates, one axis per pixel size."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from copilot.contracts import CLASSES
    BLUE, ORANGE, AQUA, VIOLET, INK, MUTED = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#191919", "#666666"
    methods = (("network", "network (sees the window)", BLUE), ("nominal", "nominal tip (do nothing)", ORANGE),
               ("vill_window", "Villarrubia, window since the change*", AQUA),
               ("vill_scan", "Villarrubia, whole scan since the change*", VIOLET))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, p in zip(axes, (1.0, 5.0)):
        for m, (key, label, color) in enumerate(methods):
            vals = [summary["per_class"][f"{CLASSES[c]} {p:g} nm/px"][key] for c in range(1, 5)]
            pos = np.arange(4) + (m - 1.5) * 0.2
            ax.bar(pos, [v if v is not None else 0 for v in vals], width=0.18, color=color, label=label)
        ax.set_xticks(range(4), [f"{CLASSES[c].replace('_', ' ')}\n(n = {summary['per_class'][f'{CLASSES[c]} {p:g} nm/px']['n']})"
                                 for c in range(1, 5)], fontsize=8)
        ax.set_title(f"{p:g} nm/px", loc="left", fontsize=10, color=INK)
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("mean tip height error (nm), lower is better")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(f"Tip error on tune windows where the change is visible (> {VISIBLE_NM} nm), "
                 f"{Path(summary['checkpoint']).parent.name} step {summary['step']}\n*Villarrubia is told where the change happened; the network is not",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / f"t2_fair_eval{tag}.png", dpi=140)
    plt.close(fig)


def main(checkpoint: str, n_entries: int | None = None, tag: str = ""):
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from copilot.contracts import CLASSES, NOMINAL_TIP
    from copilot.learned.tipnet import build_model, pack_tip, packed_to_render, predicted_kernel, render
    os.environ.setdefault("NUMBA_NUM_THREADS", "2")
    jobs = [(n, i) for n in LISTS for i in range(datasets.LISTS[n]["n"] if n_entries is None else n_entries)]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(10) as pool:
        recs = [r for rows in pool.map(entry, jobs, chunksize=4) for r in rows]
    t_gen = time.perf_counter() - t0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(checkpoint, map_location=dev, weights_only=False)
    net = build_model(ck.get("config", {}).get("model", "lobes")).to(dev).eval()
    net.load_state_dict(ck["model"])
    nominal = torch.tensor(pack_tip(NOMINAL_TIP), dtype=torch.float32, device=dev)
    err = {k: np.full(len(recs), np.nan) for k in ("network", "nominal", "vill_window", "vill_scan")}
    with torch.no_grad():
        for a in range(0, len(recs), 64):
            b = recs[a: a + 64]
            x = torch.tensor(np.stack([r["x"] for r in b]), dtype=torch.float32, device=dev)
            pix = torch.tensor([r["pixel"] for r in b], dtype=torch.float32, device=dev)
            rel = torch.tensor([r["relief"] for r in b], dtype=torch.float32, device=dev)
            true = render(*packed_to_render(torch.tensor(np.stack([r["tip"] for r in b]), dtype=torch.float32,
                                                         device=dev)), pix)
            out = net(x, pix)
            err["network"][a: a + len(b)] = union_l1(predicted_kernel(out, pix), true, rel).cpu().numpy()
            err["nominal"][a: a + len(b)] = union_l1(render(*packed_to_render(nominal.repeat(len(b), 1)), pix),
                                                      true, rel).cpu().numpy()
            for key in ("vill_window", "vill_scan"):
                idx = [k for k, r in enumerate(b) if r[key] is not None]
                if idx:
                    v = torch.tensor(np.stack([b[k][key] for k in idx]), dtype=torch.float32, device=dev)
                    err[key][[a + k for k in idx]] = union_l1(v, true[idx], rel[idx]).cpu().numpy()
    cls = np.array([r["cls"] for r in recs])
    vis = np.array([r["vis"] for r in recs])
    px = np.array([r["pixel"] for r in recs])
    post = cls > 0
    groups = {"after a change, visible (> 0.3 nm)": post & (vis > VISIBLE_NM),
              "after a change, not visible": post & (vis <= VISIBLE_NM),
              "tip unchanged": ~post}
    summary = {"checkpoint": str(checkpoint), "step": ck.get("step"), "windows": len(recs),
               "entries": len(jobs), "seconds_generate_and_villarrubia": round(t_gen), "groups": {}, "per_class": {}}
    for g, sel in groups.items():
        summary["groups"][g] = {"n": int(sel.sum()), **{k: (float(np.nanmean(v[sel])) if sel.any() and np.isfinite(v[sel]).any() else None)
                                                       for k, v in err.items()}}
    for c in range(1, 5):
        for p in (1.0, 5.0):
            sel = (cls == c) & (vis > VISIBLE_NM) & (px == p)
            summary["per_class"][f"{CLASSES[c]} {p:g} nm/px"] = {
                "n": int(sel.sum()), **{k: (float(np.nanmean(v[sel])) if sel.any() and np.isfinite(v[sel]).any() else None) for k, v in err.items()}}
    (OUT / f"t2_fair_eval{tag}.json").write_text(json.dumps(summary, indent=1))
    plot(summary, tag)
    print(json.dumps(summary["groups"], indent=1))
    for k, v in summary["per_class"].items():
        print(f"{k:28s} n {v['n']:4d} | network {v['network']:.2f} nominal {v['nominal']:.2f} "
              f"vill_window {v['vill_window']} vill_scan {v['vill_scan']}")
    print(f"generation + Villarrubia {t_gen:.0f} s; written t2_fair_eval{tag}.png, t2_fair_eval{tag}.json")


if __name__ == "__main__":
    if sys.argv[1] == "--plot":                       # redraw: --plot [tag]
        tag = sys.argv[2] if len(sys.argv) > 2 else ""
        plot(json.loads((OUT / f"t2_fair_eval{tag}.json").read_text()), tag)
    else:                                             # <checkpoint> [n_entries or 0 = all] [tag]
        n = int(sys.argv[2]) if len(sys.argv) > 2 and int(sys.argv[2]) > 0 else None
        main(sys.argv[1], n, sys.argv[3] if len(sys.argv) > 3 else "")
