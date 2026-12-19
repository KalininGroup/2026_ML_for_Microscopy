"""Figure: the frozen models and rule on new metal (the E19 blind test), and the one bad reading as pictures.

    .venv/Scripts/python.exe -I -u scripts/fig_new_metal.py --predict --tta-batch 2   # GPU, once: maps -> cache/fig_new_metal/
    .venv/Scripts/python.exe -I -u scripts/fig_new_metal.py                           # CPU: the figure

Left: the 15 readings of the starter-only models (three readers = three outer folds, each the mean of three
trainings; five images), spread of the three trainings against the error of their mean, read from
results/e19_new_metal/score_readers.csv. Nothing is recomputed there.

Right: the refused reading (the only one more than 5 points off) and, below it, the accepted reading of the same
reader with the largest error, as pictures: the new-metal image with the hand label's outline, and what each of
the reader's three trainings called carbide, each with its reading in %. The per-pixel maps of E19 were not
stored, so --predict makes them again, and only for these two images and these three models:
  - the images and labels are read through scripts/e19_predict.py's guard (guarded_inputs, imported; the guard
    is not bypassed; --allow-partial as in the run, because three of the eight images have no labels);
  - each checkpoint is checked by e19_predict.check_set_checkpoint and must have the SHA-256 listed in
    results/e19_new_metal/predict_provenance.json;
  - each 1024 crop is read with e15_evaluate.predict16 (8 transforms, mean sigmoid, p > 0.5) and counted with
    e19_predict.count_rows, exactly as e19_predict.model_rows does;
  - every image fraction (mean over the four crops of predicted / valid pixels) must equal the one from the counts
    in results/e19_new_metal/predictions.csv within 0.01 points, or nothing is written.
Writes cache/fig_new_metal/ (float16 maps and check.json). Writes nothing in results/e19_new_metal/.

The figure (CPU) reads the maps only if check.json says every fraction matched, the images again through the
guard, and writes results/figures/new_metal.png and new_metal_numbers.csv (the 15 readings and the six shown
training readings). Images: Guitar and Nayak, Zenodo 17952701 and 17722651, CC BY 4.0.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import textwrap
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

E19 = ROOT / "results" / "e19_new_metal"
CACHE = ROOT / "cache" / "fig_new_metal"
OUT = ROOT / "results" / "figures"
SET = "starter"
TAU, TOL = 2.5, 5.0
MATCH_PP = 0.01  # largest allowed difference to predictions.csv, in points


def readers() -> pd.DataFrame:
    r = pd.read_csv(E19 / "score_readers.csv")
    r = r[r["set"] == SET].copy()
    if len(r) != 15:
        raise SystemExit(f"expected 15 starter-only readings, got {len(r)}")
    r["estimate_pct"] = 100 * r["estimate"]
    r["reference_pct"] = 100 * r["reference"]
    return r


def shown_readings(r: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """The refused reading more than 5 points off (there must be exactly one) and the accepted reading of the same
    reader with the largest error."""
    bad = r[r["error_pp"] > TOL]
    if len(bad) != 1 or bool(bad["accepted"].iloc[0]):
        raise SystemExit(f"expected exactly one reading more than {TOL} points off, and refused: {bad.to_dict('records')}")
    bad = bad.iloc[0]
    same = r[(r["fold"] == bad["fold"]) & r["accepted"]]
    if same.empty:
        raise SystemExit("the reader of the bad reading accepted no image")
    good = same.sort_values("error_pp", ascending=False).iloc[0]
    return bad, good


def fractions_from_counts(counts: pd.DataFrame) -> dict:
    """(seed, page_id) -> image fraction, as scripts/e19_score.py's image_table: mean over valid crops of
    n_pred_valid / n_valid."""
    c = counts[counts["n_valid"] > 0].copy()
    c["f"] = c["n_pred_valid"] / c["n_valid"]
    return {(int(s), str(p)): float(v) for (s, p), v in c.groupby(["seed", "page_id"])["f"].mean().items()}


# ------------------------------------------------------------------ the maps (GPU, once)


def predict(tta_batch: int, device: str, min_gpu_free_gb: float) -> int:
    import torch

    import e19_predict as P
    from ours.common import resolve_fold
    from ours.predict import load_model
    from reliable_sem.core import Dataset

    prov = json.loads((E19 / "predict_provenance.json").read_text(encoding="utf-8"))
    ref = prov["reference_labeller"]
    r = readers()
    bad, good = shown_readings(r)
    fold, pages = str(bad["fold"]), [str(bad["page_id"]), str(good["page_id"])]

    inputs = P.guarded_inputs(P.ROOT, ref, allow_partial=True)  # refuses before any image is read
    print(f"guard passed: {inputs['log_entries']} hashed label files, reference {inputs['reference']}", flush=True)
    keep = {im["page_id"]: im for im in inputs["images"] if im["page_id"] in pages}
    if set(keep) != set(pages):
        raise SystemExit(f"the guard did not give {pages}")
    sub = {**inputs, "images": [keep[p] for p in pages]}

    pred = pd.read_csv(E19 / "predictions.csv")
    pred = pred[(pred["set"] == SET) & (pred["fold"] == fold) & pred["page_id"].isin(pages) & (pred["labeller"] == ref)]
    want = fractions_from_counts(pred)
    sha_of = {(s, f, int(k)): h for s, f, k, h in prov["checkpoints"]}

    ev = P._load_script("e15_evaluate")
    dataset = Dataset(ROOT / "data/processed")
    specimen_of = {x["roi"]: x["specimen"] for x in dataset.regions}
    spec = resolve_fold(dataset, fold)
    use_cuda = torch.cuda.is_available() and device.startswith("cuda")
    dev = torch.device(device if use_cuda else "cpu")
    origins = P.crop_origins()
    maps, rows, check = {}, [], {}
    for seed in P.SEEDS:
        final = ROOT / P.SETS[SET] / fold / f"seed{seed}" / "final.pt"
        sha = P.sha256_file(final)
        if sha != sha_of[(SET, fold, seed)]:
            raise SystemExit(f"{final} is not the checkpoint of the E19 run")
        if use_cuda:
            ev.ose.wait_for_gpu(min_gpu_free_gb)
        model, ck = load_model(final, dev)
        P.check_set_checkpoint(ck, SET, fold, seed, spec, specimen_of, ev.check_model)
        key = {"set": SET, "fold": fold, "seed": seed, "checkpoint_sha256": sha}

        def model_fn(inp):
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_cuda):
                return model(inp)

        got = []

        def mask_fn(c):  # as e19_predict.model_rows, keeping the float16 map of each crop
            m16 = ev.predict16(model_fn, c, dev, tta_batch)[0]
            got.append(m16)
            return m16.astype(np.float32) > P.THRESHOLD

        t0 = time.perf_counter()
        with torch.inference_mode():
            rows += P.count_rows(sub, key, mask_fn)
        print(f"{SET} {fold} seed {seed}: {len(pages)} images in {time.perf_counter() - t0:.0f} s", flush=True)
        if len(got) != len(pages) * len(origins):
            raise SystemExit("unexpected number of crops")
        for i, p in enumerate(pages):
            full = np.zeros((P.SIDE, P.SIDE), np.float16)
            for j, (y, x) in enumerate(origins):
                full[y:y + P.CROP, x:x + P.CROP] = got[i * len(origins) + j]
            maps[(seed, p)] = full
        del model, ck, got
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()

    mine = pd.DataFrame(rows)
    mine = fractions_from_counts(mine[mine["labeller"] == ref])
    ok = True
    for (seed, p), f in sorted(mine.items()):
        d = 100 * abs(f - want[(seed, p)])
        ok &= d <= MATCH_PP
        check[f"{p} seed{seed}"] = {"fraction": f, "predictions_csv": want[(seed, p)], "difference_pp": d,
                                    "within": bool(d <= MATCH_PP)}
    print(json.dumps(check, indent=1))
    if not ok:
        raise SystemExit(f"a fraction differs from predictions.csv by more than {MATCH_PP} points: nothing written")
    CACHE.mkdir(parents=True, exist_ok=True)
    for (seed, p), m in maps.items():
        np.save(CACHE / f"{p}_seed{seed}.npy", m)
    (CACHE / "check.json").write_text(json.dumps({
        "all_within": ok, "match_pp": MATCH_PP, "set": SET, "fold": fold, "pages": pages,
        "refused": str(bad["page_id"]), "accepted": str(good["page_id"]), "tta_batch": tta_batch,
        "device": str(dev), "maps": check, "written": datetime.now().astimezone().isoformat(timespec="seconds")},
        indent=1) + "\n", encoding="utf-8")
    print(f"all fractions within {MATCH_PP} points of predictions.csv; maps in {CACHE.relative_to(ROOT)}")
    return 0


def load_maps() -> tuple[dict, dict]:
    """The checked maps: (seed, page_id) -> boolean mask (p > 0.5), and check.json."""
    p = CACHE / "check.json"
    if not p.exists():
        raise SystemExit("run --predict first (cache/fig_new_metal missing)")
    check = json.loads(p.read_text(encoding="utf-8"))
    if not check.get("all_within"):
        raise SystemExit("cache/fig_new_metal/check.json: not every fraction matched predictions.csv")
    masks = {}
    for page in check["pages"]:
        for seed in (0, 1, 2):
            masks[(seed, page)] = np.load(CACHE / f"{page}_seed{seed}.npy").astype(np.float32) > 0.5
    return masks, check


# ------------------------------------------------------------------ the figure (CPU)

TEXT, TEXT2, GRID = "#191919", "#666666", "#e3e3e3"  # as scripts/fig_headline_v2.py
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#555555"
ZONE = "#fbe4e4"
CALLED_RGB = np.array([0x25, 0x7D, 0xE0], np.float32)  # BLUE: what a training called carbide
LABEL_RGB = (0xF4, 0x72, 0x30)  # ORANGE: outline of the hand label
CREDIT = ("New-metal images: M. A. Guitar and U. P. Nayak, Zenodo 17952701 and 17722651, CC BY 4.0; "
          "2048 × 2048 pixel fields, 39 µm wide, shown downsampled.")


def wrap(text: str, width: int) -> str:
    """Lines of at most `width` characters, never breaking between a number and its % sign."""
    return "\n".join(textwrap.wrap(text.replace(" %", "\u00a0%"), width))


def condition_text(row: int) -> str:
    """'16 % Cr iron, 800 °C, 0 h, water-quenched' from results/e19_new_metal/manifest.csv."""
    m = pd.read_csv(E19 / "manifest.csv").set_index("row").loc[row]
    temp, _, hold, cool = [s.strip() for s in str(m["condition"]).split(",")]
    return f"{m['alloy']} iron, {temp.replace(' C', ' °C')}, {hold}, {cool}"


def composite(img: np.ndarray, ref: np.ndarray, called: np.ndarray | None, size: int) -> np.ndarray:
    """RGB uint8, size x size: the image, the called carbide tinted blue, the hand label's outline in orange."""
    import cv2

    g = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    rgb = np.repeat(g[..., None], 3, axis=2)
    if called is not None:
        c = cv2.resize(called.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)[..., None]
        rgb = rgb * (1 - 0.62 * c) + CALLED_RGB * 0.62 * c
    out = np.clip(rgb, 0, 255).astype(np.uint8)
    r = cv2.resize(ref.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA) > 0.5
    cs, _ = cv2.findContours(r.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    out = np.ascontiguousarray(out)
    cv2.drawContours(out, cs, -1, LABEL_RGB, 2 if size >= 300 else 1, lineType=cv2.LINE_AA)
    return out


def scatter(ax, r: pd.DataFrame, bad: pd.Series) -> None:
    ax.set_xscale("log")
    ax.set_yscale("log")
    xlo, xhi = 0.004, 90
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(0.1, 100)
    ax.fill_between([xlo, TAU], TOL, 100, color=ZONE, lw=0, zorder=0)
    ax.text(0.0047, 75, "accepted and > 5\npoints off: none", fontsize=8, color="#9b2c2c", va="top", ha="left", zorder=1)
    ax.axvline(TAU, color=TEXT, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.axhline(TOL, color=TEXT, lw=1.1, ls=(0, (4, 2)), zorder=2)
    ax.text(TAU * 1.12, 0.125, "2.5-point limit", fontsize=8, color=TEXT, va="bottom", ha="left")
    ax.text(0.0047, TOL * 0.93, "5 points off", fontsize=8, color=TEXT, va="top", ha="left")
    acc, ref = r[r["accepted"]], r[~r["accepted"]]
    ax.scatter(acc["range_pp"], acc["error_pp"], s=44, c=BLUE, marker="o", edgecolors="white", linewidths=0.8, zorder=3)
    ax.scatter(ref["range_pp"], ref["error_pp"], s=60, c=GREY, marker="X", edgecolors="white", linewidths=0.8, zorder=3)
    ax.annotate("the one bad reading:\nrefused, see (b)", xy=(bad["range_pp"], bad["error_pp"]),
                xytext=(TAU * 1.15, 88), fontsize=7.6, color=TEXT, ha="left", va="top",
                arrowprops={"arrowstyle": "-", "color": TEXT2, "lw": 0.8, "shrinkA": 1, "shrinkB": 5})
    ticks = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    yt = [0.1, 0.3, 1, 3, 10, 30, 100]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in yt])
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_xlabel("spread of the three models (points)", fontsize=8.5, color=TEXT)
    ax.set_ylabel("error of their mean (points)", fontsize=8.5, color=TEXT)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9c9c9c")
    ax.tick_params(colors=TEXT2, labelsize=8, length=3)


def bad_others(r: pd.DataFrame, bad: pd.Series) -> str:
    """'7.9 % and 8.3 %, both accepted': the other two readers on the image of the bad reading."""
    o = r[(r["page_id"] == bad["page_id"]) & (r["fold"] != bad["fold"])].sort_values("fold")
    dec = set(o["accepted"])
    tail = "both accepted" if dec == {True} else "both refused" if dec == {False} else "one accepted"
    return " and ".join(f"{v:.1f} %" for v in o["estimate_pct"]) + f", {tail}"


def picture(ax, rgb: np.ndarray, title: str) -> None:
    ax.imshow(rgb, interpolation="none")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#9c9c9c")
        sp.set_linewidth(0.6)
    ax.set_title(title, fontsize=8, color=TEXT, pad=2.5, loc="left")


def figure() -> int:
    import e19_predict as P

    r = readers()
    bad, good = shown_readings(r)
    masks, check = load_maps()
    if [check["refused"], check["accepted"]] != [bad["page_id"], good["page_id"]] or check["fold"] != bad["fold"]:
        raise SystemExit("cache/fig_new_metal holds other images or another reader")
    img = pd.read_csv(E19 / "score_images.csv")
    img = img[(img["set"] == SET) & (img["fold"] == bad["fold"])].set_index(["page_id", "seed"])
    for seed, page in masks:  # the maps give the scored training readings
        got = check["maps"][f"{page} seed{seed}"]["fraction"]
        if 100 * abs(float(img.loc[(page, seed), "fraction"]) - got) > MATCH_PP:
            raise SystemExit(f"{page} seed {seed}: map does not give score_images.csv")
    prov = json.loads((E19 / "predict_provenance.json").read_text(encoding="utf-8"))
    inputs = P.guarded_inputs(P.ROOT, prov["reference_labeller"], allow_partial=True)
    ims = {im["page_id"]: im for im in inputs["images"]}
    ref_of = {p: ((ims[p]["labels"][inputs["reference"]] == 1) | (ims[p]["labels"][inputs["reference"]] == 2))
              for p in (bad["page_id"], good["page_id"])}

    # numbers next to the figure: the 15 readings and the six training readings shown
    nums = []
    for x in r.sort_values(["row", "fold"]).itertuples():
        nums.append({"kind": "reading (mean of three trainings)", "image": x.page_id, "row": x.row,
                     "condition": condition_text(x.row), "reader": x.fold, "training": "",
                     "label_pct": round(100 * x.reference, 2),
                     "reading_pct": round(100 * x.estimate, 2), "spread_pp": round(x.range_pp, 2),
                     "error_pp": round(x.signed_error_pp, 2), "decision": "accepted" if x.accepted else "refused"})
    for p, rr in ((bad["page_id"], bad), (good["page_id"], good)):
        for seed in (0, 1, 2):
            f = float(img.loc[(p, seed), "fraction"])
            nums.append({"kind": "one training (shown in the figure)", "image": p, "row": int(rr["row"]),
                         "condition": condition_text(int(rr["row"])), "reader": rr["fold"], "training": seed + 1,
                         "label_pct": round(100 * rr["reference"], 2), "reading_pct": round(100 * f, 2), "spread_pp": "",
                         "error_pp": round(100 * (f - rr["reference"]), 2), "decision": ""})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(nums).to_csv(OUT / "new_metal_numbers.csv", index=False, lineterminator="\n")

    n_acc = int(r["accepted"].sum())
    largest = float(r[r["accepted"]]["error_pp"].max())
    refused_ok = r[~r["accepted"] & (r["error_pp"] <= TOL)]

    W, H, DPI = 7.6, 6.5, 200
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": TEXT})
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    fig.suptitle("New specimens, read blind: the one bad reading was refused",
                 fontsize=10.5, color=TEXT, x=0.012, ha="left", y=0.99, fontweight="bold")
    fig.text(0.012, 0.958, wrap(
        "5 slow BSE images from the same laboratory: three of a 26 % Cr iron like ours after other heat treatments, two of a "
        "16 % Cr iron, with an etch the models never saw. A team member drew the carbide by hand before any model had read "
        "these images. The models, the 2.5-point rule and the pass marks were frozen.", 128),
        fontsize=7.6, color=TEXT2, va="top", ha="left", linespacing=1.3)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=6.5, mfc=BLUE, mec="white", mew=0.8),
               plt.Line2D([], [], ls="", marker="X", ms=7.5, mfc=GREY, mec="white", mew=0.8),
               plt.Line2D([], [], ls="", marker="s", ms=7, mfc=(*(CALLED_RGB / 255), 0.62), mec="none"),
               plt.Line2D([], [], color=ORANGE, lw=1.6)]
    fig.legend(handles, ["accepted (spread ≤ 2.5)", "refused (spread > 2.5)", "carbide called by one training",
                         "hand label (outline)"], loc="upper left", bbox_to_anchor=(0.004, 0.902), ncol=4,
               frameon=False, fontsize=7.8, handletextpad=0.25, columnspacing=1.2)

    # (a) the 15 readings
    lx, lw = 0.083, 0.385
    ax = fig.add_axes([lx, 0.425, lw, 0.345])
    scatter(ax, r, bad)
    ax.set_title("(a) 15 readings: 5 images × 3 model sets", fontsize=9.5, color=TEXT, loc="left", pad=25)
    ax.text(0.0, 1.015, f"{n_acc} of 15 accepted, all within {largest:.1f} points of the label.\n"
            f"4 refused: the bad one, and {len(refused_ok)} within {refused_ok['error_pp'].max():.1f} points.",
            transform=ax.transAxes, fontsize=7.6, color=TEXT2, va="bottom", ha="left")
    fig.text(lx, 0.352, "A model set is one U-Net trained three times on two of the three\noriginal specimens; its "
             "reading is the mean of the three.", fontsize=7.2, color=TEXT2, va="top", ha="left")

    # (b) the refused reading, 2 x 2
    pb = bad["page_id"]
    x0, gap = 0.535, 0.012
    w = (0.988 - x0 - gap) / 2
    h = w * W / H
    big = int(round(w * W * DPI))
    fig.text(x0, 0.845, "(b) The refused reading", fontsize=9.5, color=TEXT, va="top", ha="left")
    fig.text(x0, 0.818, wrap(
        f"{condition_text(int(bad['row']))}. The three trainings of this set call the grey matrix carbide, each to a "
        f"different extent: mean {bad['estimate_pct']:.1f} %, label {bad['reference_pct']:.1f} %, spread "
        f"{bad['range_pp']:.1f} points. The other two sets read {bad_others(r, bad)}.", 64),
        fontsize=7.6, color=TEXT2, va="top", ha="left", linespacing=1.3)
    panels = [(composite(ims[pb]["image"], ref_of[pb], None, big), f"hand label: {bad['reference_pct']:.1f} %")]
    for seed in (0, 1, 2):
        panels.append((composite(ims[pb]["image"], ref_of[pb], masks[(seed, pb)], big),
                       f"training {seed + 1}: {100 * float(img.loc[(pb, seed), 'fraction']):.1f} %"))
    y_top = 0.715
    for k, (rgb, title) in enumerate(panels):
        col, row = k % 2, k // 2
        a = fig.add_axes([x0 + col * (w + gap), y_top - (row + 1) * h - row * 0.03, w, h])
        picture(a, rgb, title)
    y_low = y_top - 2 * h - 0.03
    fig.text(x0, y_low - 0.012, "Each image is read as four 1024-pixel crops: the straight\nedge across the middle "
             "is a crop border.", fontsize=7.2, color=TEXT2, va="top", ha="left")

    # (c) accepted by the same reader, its largest accepted error: a strip
    pg = good["page_id"]
    sgap = 0.008
    sw = (lw - 3 * sgap) / 4
    sh = sw * W / H
    sy = 0.06
    small = int(round(sw * W * DPI))
    fig.text(lx, 0.29, "(c) Accepted by the same set: its largest error", fontsize=9.5, color=TEXT, va="top", ha="left")
    fig.text(lx, 0.263, wrap(
        f"{condition_text(int(good['row']))}. Trainings 1 to 3 below; mean {good['estimate_pct']:.1f} %, label "
        f"{good['reference_pct']:.1f} %, spread {good['range_pp']:.1f}. The small black dots were not labelled, and "
        "mostly not called.", 62), fontsize=7.6, color=TEXT2, va="top", ha="left", linespacing=1.3)
    strip = [(composite(ims[pg]["image"], ref_of[pg], None, small), f"label {good['reference_pct']:.1f} %")]
    for seed in (0, 1, 2):
        strip.append((composite(ims[pg]["image"], ref_of[pg], masks[(seed, pg)], small),
                      f"{seed + 1}: {100 * float(img.loc[(pg, seed), 'fraction']):.1f} %"))
    for k, (rgb, title) in enumerate(strip):
        a = fig.add_axes([lx + k * (sw + sgap), sy, sw, sh])
        picture(a, rgb, title)

    fig.text(0.012, 0.012, CREDIT, fontsize=7.0, color=TEXT2, va="bottom", ha="left")

    png = OUT / "new_metal.png"
    fig.savefig(png, dpi=200, facecolor="white")
    plt.close(fig)
    size = png.stat().st_size
    if size > 900 * 1024:  # a palette PNG keeps it small; the figure has few colours besides the grey images
        from PIL import Image

        with Image.open(png) as im:
            im.convert("RGB").quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).save(
                png, optimize=True)
        size = png.stat().st_size
    print(f"wrote {png.relative_to(ROOT)} ({size / 1024:.0f} KB) and new_metal_numbers.csv")
    if size > 900 * 1024:
        raise SystemExit("figure over 900 KB")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--predict", action="store_true", help="GPU: make the maps of the two shown images again")
    ap.add_argument("--tta-batch", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--min-gpu-free-gb", type=float, default=2.5)
    a = ap.parse_args(argv)
    if a.predict:
        return predict(a.tta_batch, a.device, a.min_gpu_free_gb)
    return figure()


if __name__ == "__main__":
    sys.exit(main())
