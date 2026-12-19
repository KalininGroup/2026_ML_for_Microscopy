"""Turn hand labels into the confidence calibration used by segment_wavemode.py.

Usage:  python calibrate_confidence.py lamella_labels.json output_folder [scan1.nhf ...]

The scans may be left out when output_folder/cache already holds their maps.
Writes calibration.json and calibration.png into output_folder. To use a new calibration, copy
calibration.json over the one beside segment_wavemode.py.

Two calibrations are made from the same labels:
  - at the pixel size of the labelled scans (about 10 nm, 5 µm scans)
  - at the pixel size of 20 µm scans (about 41 nm), by resampling the labelled scans and the labels
Scores are leave-one-scan-out: each scan is predicted by a calibration that never saw it.
"""
import base64
import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

import segment_wavemode as S

N = S.N
SETTINGS = [dict(name="5 µm scans", fft_wavelength_um=0.07, sato_sigma_um=0.015),
            dict(name="20 µm scans", fft_wavelength_um=0.10, sato_sigma_um=0.033, resample_to_um=(0.0428, 0.0391))]
LAMELLA = 1                # label codes: 0 matrix, 1 lamella, 2 stiff domain, 3 unsure


def read_labels(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    n = d["size"]
    return [dict(id=p["id"], scan=p["scan"], box=np.s_[p["row"]:p["row"] + n, p["col"]:p["col"] + n],
                 lab=np.frombuffer(base64.b64decode(p["labels"]), np.uint8).reshape(n, n)[::-1])     # page shows the top row first
            for p in d["patches"] if p["done"]]


def samples(patches, scans, setting):
    """FFT response, Sato response, label and patch number for every scored pixel."""
    out = {k: [] for k in ("fft", "sato", "y", "patch")}
    for name, r in scans.items():
        dx, dy = r["width"] / N, r["height"] / N
        clean = S.inpaint(r["slope_clean"], r["mask"])
        mine = [(i, p) for i, p in enumerate(patches) if p["scan"] == name]
        if "resample_to_um" not in setting:
            fft, ridge = S.responses(clean, dx, dy, setting)
            for i, p in mine:
                ok = (p["lab"] < 2) & ~r["mask"][p["box"]]
                for k, v in (("fft", fft[p["box"]][ok]), ("sato", ridge[p["box"]][ok]), ("y", (p["lab"] == LAMELLA)[ok]), ("patch", np.full(ok.sum(), i))):
                    out[k].append(v)
            continue
        X, Y = setting["resample_to_um"]
        smooth = gaussian_filter(clean, 1.5)
        for oy, ox in ((0, 0), (.5, 0), (0, .5), (.5, .5)):                     # four sub-pixel positions of the coarse grid
            gy, gx = np.mgrid[0:int(r["height"] / Y) - 1, 0:int(r["width"] / X) - 1]
            at = [(gy + .5 + oy) * Y / dy - .5, (gx + .5 + ox) * X / dx - .5]
            fft, ridge = S.responses(map_coordinates(smooth, at, order=1), X, Y, setting)
            for i, p in mine:
                use, lam = np.zeros((N, N)), np.zeros((N, N))
                use[p["box"]] = (p["lab"] < 2) & ~r["mask"][p["box"]]
                lam[p["box"]] = (p["lab"] == LAMELLA) * use[p["box"]]
                ok = map_coordinates(gaussian_filter(use, 1.5), at, order=1) > .95
                y = map_coordinates(gaussian_filter(lam, 1.5), at, order=1)[ok] > .5
                for k, v in (("fft", fft[ok]), ("sato", ridge[ok]), ("y", y), ("patch", np.full(ok.sum(), i))):
                    out[k].append(v)
    return {k: np.concatenate(v) for k, v in out.items()}


def fit(d, use):
    m = LogisticRegression(max_iter=1000).fit(S.to_features(d["fft"], d["sato"])[use], d["y"][use])
    return dict(weights=m.coef_[0].tolist(), offset=float(m.intercept_[0]))


def main(label_file, out, paths=()):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    patches = read_labels(label_file)
    for p in paths:
        S.load_maps(p, "Forward", out / "cache")
    scans = {}
    for name in sorted({p["scan"] for p in patches}):
        f = out / "cache" / f"{name}_forward.npz"
        if not f.exists():
            raise SystemExit(f"Maps missing for a labelled scan. Add its .nhf file to the command:\n{name}")
        R = dict(np.load(f))
        stiff, u = S.segment_materials(R)
        w, h = float(R["width"]), float(R["height"])
        scans[name] = dict(slope_clean=u, mask=S.excluded(stiff, u, np.sqrt(w * h) / N), width=w, height=h)
    if len(scans) < 2:
        raise SystemExit("Label patches from at least two scans, so one can be held out for scoring.")

    warnings.filterwarnings("ignore", message="All-NaN slice")              # response ranges no patch reaches
    done = []
    fig, ax = plt.subplots(2, 3, figsize=(19, 11.5), layout="constrained")
    for row, setting in zip(ax, SETTINGS):
        d = samples(patches, scans, setting)
        scan_of = np.array([p["scan"] for p in patches])[d["patch"]]
        held = np.zeros(len(d["y"]))
        for name in scans:
            test = scan_of == name
            held[test] = S.confidence_from(d["fft"][test], d["sato"][test], fit(d, ~test))
        pixel = np.sqrt(np.prod(setting["resample_to_um"])) if "resample_to_um" in setting else np.mean([np.sqrt(s["width"] * s["height"]) / N for s in scans.values()])
        marked = [i for i in range(len(patches)) if d["y"][d["patch"] == i].any()]          # patches that contain lamellae
        inside = np.isin(d["patch"], marked)
        levels = np.linspace(.05, .95, 91)
        y = d["y"][inside]
        pr = np.array([[(y & f).sum() / max(f.sum(), 1), (y & f).sum() / y.sum()] for f in (held[inside] >= t for t in levels)])
        f1 = 2 * pr.prod(1) / np.maximum(pr.sum(1), 1e-9)
        at = np.argmin(np.abs(levels - S.LIKELY))
        low = np.argmin(np.abs(levels - S.POSSIBLE))
        s = {k: v for k, v in setting.items() if k != "resample_to_um"}
        s.update(pixel_um=float(pixel), **fit(d, np.ones(len(y := d["y"]), bool)),
                 held_out=dict(average_precision=float(average_precision_score(d["y"], held)), precision_at_likely=float(pr[at, 0]), recall_at_likely=float(pr[at, 1]), F1_at_likely=float(f1[at]),
                               precision_at_possible=float(pr[low, 0]), recall_at_possible=float(pr[low, 1]), best_level=float(levels[f1.argmax()]),
                               false_area_pct_in_patches_without_lamellae=float(100 * (held[~inside] >= S.LIKELY).mean()) if (~inside).any() else None,
                               lamella_area_pct_labelled_vs_mapped={patches[i]["id"]: [round(100 * float(d["y"][d["patch"] == i].mean()), 1), round(100 * float((held[d["patch"] == i] >= S.LIKELY).mean()), 1)] for i in range(len(patches))}))
        done.append(s)
        print(f"{s['name']}: " + json.dumps(s["held_out"], indent=1, ensure_ascii=False))

        # ---- how the FFT response alone maps to the share of pixels labelled lamella ----
        edges = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 45]) / 1000
        mid = (edges[1:] + edges[:-1]) / 2
        share = lambda use: np.array([d["y"][use & (d["fft"] >= a) & (d["fft"] < b)].mean() if (use & (d["fft"] >= a) & (d["fft"] < b)).sum() > 30 else np.nan for a, b in zip(edges[:-1], edges[1:])])
        each = np.array([share(d["patch"] == i) for i in marked])
        row[0].fill_between(1000 * mid, 100 * np.nanmin(each, 0), 100 * np.nanmax(each, 0), color="#1f5fa8", alpha=.15, lw=0, label="range over labelled patches")
        row[0].plot(1000 * mid, 100 * share(inside), "o-", color="#1f5fa8", lw=2, label="all patches with lamellae")
        row[0].set(xlabel="FFT response (slope / k × 1000)", ylabel="pixels hand-labelled as lamella (%)", ylim=(0, 100), title=f"{s['name']}: what an FFT response means")
        s["fft_response_vs_lamella_pct"] = [[float(a), float(b), None if np.isnan(v) else round(100 * float(v), 1)] for a, b, v in zip(edges[:-1], edges[1:], share(inside))]

        # ---- does a stated confidence come true on scans the calibration never saw? ----
        b = np.digitize(held, np.arange(.1, 1, .1))
        x, v = zip(*[(held[b == j].mean(), d["y"][b == j].mean()) for j in range(10) if (b == j).sum() > 60])
        row[1].plot([0, 100], [0, 100], color="0.6", lw=1, ls="--", label="perfect")
        row[1].plot(100 * np.array(x), 100 * np.array(v), "o-", color="#7a1f5c", lw=2, label="held-out scans")
        row[1].set(xlabel="stated confidence (%)", ylabel="actually labelled lamella (%)", xlim=(0, 100), ylim=(0, 100), title=f"{s['name']}: is the confidence honest?")

        row[2].plot(100 * levels, 100 * pr[:, 0], color="#1f5fa8", lw=2, label="correct, of what is mapped")
        row[2].plot(100 * levels, 100 * pr[:, 1], color="#b5560f", lw=2, label="found, of what was hand-labelled")
        row[2].plot(100 * levels, 100 * f1, color="0.25", lw=2, ls=":", label="F1 (balance of both)")
        for q, t in ((S.LIKELY, "likely"), (S.POSSIBLE, "possible")):
            row[2].axvline(100 * q, color="0.6", lw=1)
            row[2].text(100 * q + 1, 3, t, color="0.35", fontsize=11)
        row[2].set(xlabel="confidence cut-off (%)", ylabel="%", xlim=(5, 95), ylim=(0, 100), title=f"{s['name']}: choosing the cut-off")
        for a in row:
            a.grid(alpha=.25)
            a.legend(frameon=False, fontsize=11)
            a.title.set_fontsize(14)
    fig.savefig(out / "calibration.png", dpi=80)
    (out / "calibration.json").write_text(json.dumps(dict(labels=Path(label_file).name, patches=len(patches), settings=done), indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
