"""Everything the challenge asks for, from one prepared dataset: CSV files, official scores, tables and the figure."""
import csv
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from atoms_challenge.baseline import predict as official_finder
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates, pooled, selective_curve
from scipy.spatial import cKDTree

from .evidence import normalize
from .pipeline import predict

METHODS = ("raw", "gaussian", "ours")           # same official finder in the three
COLUMNS = ["image_id", "x", "y", "confidence", "image_confidence"]


def _rows(image_id, xy, conf, image_conf):
    rows = [[image_id, *p, c, image_conf] for p, c in zip(xy.tolist(), np.asarray(conf).tolist())]
    return rows or [[image_id, "", "", "", image_conf]]


def run(data, split, out):
    """Predict every image with the three methods, write the CSV files and score them with the official CLI."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(data, split)
    files = {m: (out / f"predictions_{m}.csv").open("w", newline="") for m in METHODS}
    writers = {m: csv.writer(f) for m, f in files.items()}
    for w in writers.values():
        w.writerow(COLUMNS)
    flags, change, seconds = [], [], []
    for k, r in enumerate(manifest):
        image, truth = read_sample(data, r)
        start = time.time()
        ours = predict(image)
        seconds.append(time.time() - start)
        found = {"raw": official_finder(image), "gaussian": official_finder(image, sigma=1)}
        xy = {m: f["xy"] for m, f in found.items()} | {"ours": ours.xy}
        for m, f in found.items():
            writers[m].writerows(_rows(r["image_id"], f["xy"], f["confidence"], f["image_confidence"]))
        writers["ours"].writerows(_rows(r["image_id"], ours.xy, ours.confidence, ours.image_confidence))
        error = {}
        for m in METHODS:                        # distance to each reference column, NaN if it was not found
            pairs, d = match_coordinates(xy[m], truth)
            error[m] = np.full(len(truth), np.nan)
            error[m][pairs[:, 1]] = d
            if m == "ours":
                correct = np.isin(np.arange(len(ours.xy)), pairs[:, 0])
        for (x, y), c, z, g, ok in zip(ours.xy, ours.confidence, ours.z, ours.green, correct):
            flags.append([r["image_id"], x, y, c, z, "green" if g else "red", int(ok), ours.checkable])
        for m in ("raw", "gaussian"):
            a, b = error[m], error["ours"]
            both = ~np.isnan(a) & ~np.isnan(b)
            change.append(dict(image_id=r["image_id"], before=m, columns=len(truth), kept=int(both.sum()),
                               gained=int((np.isnan(a) & ~np.isnan(b)).sum()), lost=int((~np.isnan(a) & np.isnan(b)).sum()),
                               invented_before=int(len(xy[m]) - (~np.isnan(a)).sum()), invented_after=int(len(ours.xy) - (~np.isnan(b)).sum()),
                               error_sum_before=float(a[both].sum()), error_sum_after=float(b[both].sum())))
        if k % 200 == 0:
            print(f"{k + 1}/{len(manifest)}", flush=True)
    for f in files.values():
        f.close()
    print(f"our method: median {np.median(seconds):.2f} s per image, slowest {max(seconds):.2f} s", flush=True)
    pd.DataFrame(flags, columns=["image_id", "x", "y", "confidence", "z", "flag", "correct", "checkable"]).to_csv(out / "atom_flags.csv", index=False)
    pd.DataFrame(change).to_csv(out / "change.csv", index=False)
    for m in METHODS:
        subprocess.run([sys.executable, "-m", "atoms_challenge.cli", "evaluate", "--data", str(data), "--split", split,
                        "--predictions", str(out / f"predictions_{m}.csv"), "--out", str(out / m)], check=True, stdout=subprocess.DEVNULL)
    return tables(out)


def bootstrap(scores, n=2000):
    """95 % intervals of pooled F1, resampling scenes (group_id), never single images. Same draws for every method."""
    counts = {m: s.groupby("group_id")[["tp", "fp", "fn"]].sum().to_numpy(float) for m, s in scores.items()}
    g = len(next(iter(counts.values())))
    draw = np.random.default_rng(0).integers(0, g, (n, g))
    f1 = {}
    for m, c in counts.items():
        tp, fp, fn = c[draw].sum(1).T
        f1[m] = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return f1, g


def tables(out):
    """Tables from the official per_image.csv files. Returns {name: DataFrame} and writes each one as CSV."""
    out = Path(out)
    scores = {m: pd.read_csv(out / m / "per_image.csv") for m in METHODS}
    boot, groups = bootstrap(scores)
    ci = lambda v: "{:.3f} to {:.3f}".format(*np.percentile(v, [2.5, 97.5]))
    total = {m: pooled(s.to_dict("records")) for m, s in scores.items()}
    t = {}
    t["scores"] = pd.DataFrame([dict(method=m, images=p["n_images"], scenes=groups, precision=p["precision"], recall=p["recall"], f1=p["f1"],
                                     f1_95ci=ci(boot[m]), error_px=p["mean_error_px"], invented=p["fp"], missed=p["fn"],
                                     images_f1_below_0_8=int((scores[m].f1 < 0.8).sum()),
                                     gain_vs_gaussian=p["f1"] - total["gaussian"]["f1"], gain_95ci=ci(boot[m] - boot["gaussian"])) for m, p in total.items()])
    ranked = {m: s.to_dict("records") for m, s in scores.items()}
    t["coverage"] = pd.DataFrame([dict(method=m, coverage=c["coverage"], accepted_images=c["accepted_images"], failure_rate=c["accepted_failure_rate"],
                                       reliable_yield=c["reliable_yield"], f1_accepted=c["f1"]) for m, r in ranked.items() for c in selective_curve(r)])
    t["by_noise"] = pd.DataFrame([dict(noise=n, method=m, images=len(g), f1=p["f1"], error_px=p["mean_error_px"], f1_sd_between_scenes=g.f1.std())
                                  for m, s in scores.items() for n, g in s.groupby("noise_level") for p in [pooled(g.to_dict("records"))]])
    c = pd.read_csv(out / "change.csv").groupby("before", sort=False).sum(numeric_only=True)
    t["change"] = c.assign(error_before=c.error_sum_before / c.kept, error_after=c.error_sum_after / c.kept).drop(columns=["error_sum_before", "error_sum_after"]).reset_index()
    f = pd.read_csv(out / "atom_flags.csv")
    t["flags"] = f.groupby(["checkable", "flag"]).agg(images=("image_id", "nunique"), atoms=("correct", "size"), correct=("correct", "sum"), fraction_correct=("correct", "mean")).reset_index()
    nm = pd.concat([s[s.mean_error_nm.notna()].assign(method=m) for m, s in scores.items()])
    if len(nm):                                  # pixel sizes differ: one value per image, never pooled
        t["error_nm"] = nm.groupby("method", sort=False).mean_error_nm.describe()[["count", "25%", "50%", "75%"]].reset_index()
    for k, v in t.items():
        v.to_csv(out / f"table_{k}.csv", index=False)
    return t


def strata(out, info):
    """Scores by every text column of `info` (one row per image_id) that splits the images in 2 to 20 groups, e.g. material."""
    out, rows = Path(out), []
    keys = [c for c in info if c != "image_id" and info[c].dtype == object and 2 <= info[c].nunique() <= 20]
    for m in METHODS:
        s = pd.read_csv(out / m / "per_image.csv").merge(info, on="image_id", suffixes=("", "_info"))
        for c in keys:
            for value, g in s.groupby(c):
                p = pooled(g.to_dict("records"))
                rows.append(dict(field=c, value=value, method=m, images=len(g), f1=p["f1"], error_px=p["mean_error_px"], median_image_error_nm=g.mean_error_nm.median()))
    table = pd.DataFrame(rows)
    table.to_csv(out / "table_strata.csv", index=False)
    return table


def figure(data, split, out, image_ids=None, name="figure.png"):
    """Original, enhanced, reference vs prediction, and what not to trust. Default: the median image and the worst one."""
    import matplotlib.pyplot as plt

    scores = pd.read_csv(Path(out) / "ours" / "per_image.csv").sort_values(["f1", "image_id"])
    image_ids = image_ids or [scores.image_id.iloc[len(scores) // 2], scores.image_id.iloc[0]]
    manifest = {r["image_id"]: r for r in read_manifest(data, split)}
    fig, axes = plt.subplots(len(image_ids), 4, figsize=(16, 4.5 * len(image_ids)), squeeze=False)
    for ax, i in zip(axes, image_ids):
        image, truth = read_sample(data, manifest[i])
        p = predict(image)
        pairs, _ = match_coordinates(p.xy, truth)
        ok, seen = np.isin(np.arange(len(p.xy)), pairs[:, 0]), np.isin(np.arange(len(truth)), pairs[:, 1])
        raw, clean = normalize(image), normalize(p.cleaned)
        for a, y in zip(ax, (raw, clean, raw, raw)):
            a.imshow(y, cmap="gray", vmin=0, vmax=1)
            a.axis("off")
        s = min(40, 40 * 128 / max(image.shape))
        ax[0].set_title(f"Original\n{i[-40:]}", fontsize=10)
        ax[1].set_title("Enhanced (AtomDuo)", fontsize=10)
        ax[2].scatter(*truth.T, s=3 * s, facecolors="none", edgecolors="#ffc400", linewidths=1, label="reference")
        ax[2].scatter(*p.xy[ok].T, s=s / 2, c="#35d0ff", marker="+", linewidths=1, label="prediction, correct")
        ax[2].scatter(*p.xy[~ok].T, s=s, c="#ff4040", marker="x", linewidths=1.5, label="prediction, invented")
        ax[2].scatter(*truth[~seen].T, s=5 * s, facecolors="none", edgecolors="#ff60ff", linewidths=1.5, label="missed")
        f1 = 2 * ok.sum() / max(len(p.xy) + len(truth), 1)
        ax[2].set_title(f"F1 {f1:.3f}: {ok.sum()} correct, {(~ok).sum()} invented, {(~seen).sum()} missed", fontsize=10)
        red = ~p.green
        if red.any():                            # unreliable regions: where the closest detected atom is a red one
            yy, xx = np.indices(image.shape)
            d, nearest = cKDTree(p.xy).query(np.stack([xx, yy], -1))
            zone = red[nearest] & (d < 6)
            ax[3].imshow(np.dstack([zone, 0 * zone, 0 * zone, 0.35 * zone]).astype(float))
        ax[3].scatter(*p.xy[p.green].T, s=s, facecolors="none", edgecolors="#35e06a", linewidths=1.2, label="green: supported by the raw image")
        ax[3].scatter(*p.xy[red].T, s=s, c="#ff4040", marker="x", linewidths=1.5, label="red: inspect")
        ax[3].set_title(f"{p.green.sum()} green, {red.sum()} red; {(red & ~ok).sum()} of {(~ok).sum()} invented are red" if p.checkable
                        else f"Noise not measurable: the {red.sum()} atoms are red by default", fontsize=10)
    for a in axes[-1, 2:]:
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(Path(out) / name, dpi=130, bbox_inches="tight")
    return fig
