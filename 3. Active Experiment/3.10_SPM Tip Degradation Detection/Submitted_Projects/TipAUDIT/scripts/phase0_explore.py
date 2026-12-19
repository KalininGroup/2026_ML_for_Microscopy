"""Phase 0: dataset facts and one figure per degradation class.

Run from the repo root (see README, "Setup"):

    data\\challenge_3_10\\setup_env.cmd python scripts/phase0_explore.py

Writes results/phase0_stats.json and results/figures/phase0_*.png.
Offline exploration only: it reads whole images and labels, which a detector never may.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tipdet import paths
from tipdet.io import CLASS_NAMES, SPLITS, load_manifest, load_scan


def summary(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None
    return {"n": int(values.size), "min": float(values.min()),
            "median": float(np.median(values)), "max": float(values.max())}


def manifest_stats(entries):
    labels = [e["label"] for e in entries]
    out = {"n_scans": len(entries)}
    out["class_by_pixel_size"] = {
        CLASS_NAMES[c]: {str(p): sum(1 for l in labels
                                     if l["degradation_class"] == c and l["pixel_size_nm"] == p)
                         for p in (1.0, 5.0)} for c in range(5)}
    out["source_category"] = {f"{s}/{c}": n for (s, c), n in sorted(
        Counter((l["sample_source"], l["sample_category"]) for l in labels).items())}
    per_class = {}
    for c in range(1, 5):
        rows = [l for l in labels if l["degradation_class"] == c]
        seen = [l["first_observable_line"] - l["onset_line"] for l in rows
                if l["first_observable_line"] >= 0]
        info = {"onset_line": summary([l["onset_line"] for l in rows]),
                "never_observable": sum(1 for l in rows if l["first_observable_line"] < 0),
                "lines_from_onset_to_first_observable": summary(seen),
                "max_abs_D_nm": summary([l["max_abs_D_nm"] for l in rows])}
        params = [l["tip_params"] for l in rows]
        if c == 1:
            info["max_radius_nm"] = summary([p["max_radius_nm"] for p in params])
            info["rate_nm_per_line"] = summary([p["rate_nm_per_line"] for p in params])
        elif c == 2:
            info["radius_nm"] = summary([p["radius_nm"] for p in params])
            info["plateau_radius_nm"] = summary([p.get("plateau_radius_nm", 0.0) for p in params])
            info["with_plateau"] = sum(1 for p in params if p.get("plateau_radius_nm", 0.0) > 0)
        elif c == 3:
            offsets = np.array([p["offset_nm"] for p in params])
            info["offset_du_nm"] = summary(offsets[:, 0])
            info["offset_dv_nm"] = summary(offsets[:, 1])
            info["offset_dz_nm"] = summary(offsets[:, 2])
            info["second_radius_nm"] = summary([p["radius_nm"] for p in params])
        else:
            info["debris_shapes"] = dict(Counter(p["debris_shape_id"] for p in params))
        per_class[CLASS_NAMES[c]] = info
    out["per_class"] = per_class
    names = list(labels[0]["confounders"])
    out["confounders"] = {n: summary([l["confounders"][n] for l in labels]) for n in names}
    out["line_rate_hz"] = {str(p): summary([l["line_rate_hz"] for l in labels
                                            if l["pixel_size_nm"] == p]) for p in (1.0, 5.0)}
    return out


def level_rows(image):
    """Subtract each row's median. For display only."""
    return image - np.median(image, axis=1, keepdims=True)


def image_stats(entries):
    """Relief and trace-retrace mismatch per scan, grouped by sample category."""
    by_category = {}
    for entry in entries:
        trace, retrace = load_scan(entry)
        flat = level_rows(trace)
        relief = float(np.percentile(flat, 99.9) - np.percentile(flat, 0.1))
        diff = trace - retrace
        diff = diff - np.median(diff, axis=1, keepdims=True)
        mismatch = float(np.sqrt(np.mean(diff ** 2)))
        by_category.setdefault(entry["sample_category"], []).append((relief, mismatch))
    return {cat: {"relief_nm": summary([v[0] for v in vals]),
                  "trace_retrace_rms_nm": summary([v[1] for v in vals])}
            for cat, vals in sorted(by_category.items())}


def pick_example(entries, cls, pixel_size):
    """The scan of this class and pitch whose labelled change (max_abs_D_nm) is the
    median one among onsets in the middle of the image: typical, not the easiest."""
    pool = [e for e in entries if e["label"]["degradation_class"] == cls
            and e["pixel_size_nm"] == pixel_size and 250 <= e["label"]["onset_line"] <= 750]
    if not pool:
        pool = [e for e in entries if e["label"]["degradation_class"] == cls
                and e["pixel_size_nm"] == pixel_size]
    pool.sort(key=lambda e: e["label"]["max_abs_D_nm"])
    return pool[len(pool) // 2]


def class_figure(entries, cls):
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), gridspec_kw={"width_ratios": [1, 1, 1.25, 1.25]})
    for row, pixel_size in enumerate((1.0, 5.0)):
        entry = pick_example(entries, cls, pixel_size)
        label = entry["label"]
        trace, retrace = load_scan(entry)
        onset = label["onset_line"]
        flat = level_rows(trace)
        lo, hi = np.percentile(flat, [1, 99.7])
        ax = axes[row, 0]
        ax.imshow(flat, cmap="afmhot", vmin=lo, vmax=hi)
        ax.axhline(onset, color="cyan", ls="--", lw=1.2)
        ax.set_title(f"{entry['scan_id']}  {entry['sample_category']}  {pixel_size:g} nm/px\n"
                     f"trace (row-levelled), onset y0={onset}", fontsize=9)
        diff = trace - retrace
        diff = diff - np.median(diff, axis=1, keepdims=True)
        span = np.percentile(np.abs(diff), 99.5)
        ax = axes[row, 1]
        ax.imshow(diff, cmap="coolwarm", vmin=-span, vmax=span)
        ax.axhline(onset, color="k", ls="--", lw=1.2)
        ax.set_title(f"trace - retrace (nm), color range +/-{span:.2f}", fontsize=9)
        gap = 150 if cls == 1 else 10
        n = trace.shape[0]
        ranges = ((max(onset - 40, 0), max(onset - 2, 1), "before onset"),
                  (min(onset + gap, n - 2), min(onset + gap + 40, n), "after onset"))
        for col, (y_lo, y_hi, name) in enumerate(ranges):
            ax = axes[row, 2 + col]
            # The line with the most relief in the range, zoomed on its steepest edge.
            y = y_lo + int(np.argmax(np.ptp(flat[y_lo:y_hi], axis=1)))
            centre = int(np.argmax(np.abs(np.diff(flat[y]))))
            x0 = int(np.clip(centre - 60, 0, trace.shape[1] - 120))
            xs = np.arange(x0, x0 + 120)
            ax.plot(xs, trace[y, xs], label="trace", lw=1.3)
            ax.plot(xs, retrace[y, xs], label="retrace", lw=1.0, alpha=0.8)
            ax.set_title(f"line y={y} ({name}, y - y0 = {y - onset:+d})", fontsize=9)
            ax.set_xlabel("x (px)")
            ax.set_ylabel("height (nm)")
            ax.legend(fontsize=8)
        for ax in axes[row, :2]:
            ax.set_xticks([])
            ax.set_ylabel("scan line y")
    details = {1: "radius grows line by line after y0", 2: "radius jumps / apex flattens at y0",
               3: "second apex adds ghost copies from y0", 4: "debris lobe adds ghost shapes from y0"}
    fig.suptitle(f"Class {cls}: {CLASS_NAMES[cls]} - {details[cls]}  "
                 "(top: 1 nm/px, bottom: 5 nm/px; typical scans, not the easiest)", fontsize=12)
    fig.tight_layout()
    target = paths.FIGURES / f"phase0_class{cls}_{CLASS_NAMES[cls]}.png"
    fig.savefig(target, dpi=110)
    plt.close(fig)
    return target


def onset_figure(entries):
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for c in range(1, 5):
        rows = [e["label"] for e in entries if e["label"]["degradation_class"] == c]
        ax.scatter([l["onset_line"] for l in rows], [c] * len(rows), s=28, alpha=0.6)
        late = [l for l in rows if l["first_observable_line"] != l["onset_line"]]
        ax.scatter([l["onset_line"] for l in late], [c + 0.25] * len(late), s=20, marker="x",
                   color="k", label="first visible later than onset (or never)" if c == 1 else None)
    ax.set_yticks(range(1, 5), [CLASS_NAMES[c] for c in range(1, 5)])
    ax.set_xlim(0, 1024)
    ax.axvspan(103, 921, color="0.92", zorder=0)
    ax.set_xlabel("onset line y0 (grey band: allowed range 103-921)")
    ax.set_title("Onset positions, train + val (200 scans, 160 degraded)")
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    target = paths.FIGURES / "phase0_onsets.png"
    fig.savefig(target, dpi=110)
    plt.close(fig)
    return target


def main():
    paths.FIGURES.mkdir(parents=True, exist_ok=True)
    manifests = {split: load_manifest(split) for split in SPLITS}
    stats = {split: manifest_stats(entries) for split, entries in manifests.items()}
    everything = manifests["train"] + manifests["val"]
    stats["image_stats_by_category_train_val"] = image_stats(everything)
    (paths.RESULTS / "phase0_stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(json.dumps(stats, indent=1))
    # Figures use the training split only, so validation stays unseen by eye.
    for cls in range(1, 5):
        print("wrote", class_figure(manifests["train"], cls))
    print("wrote", onset_figure(everything))


if __name__ == "__main__":
    main()
