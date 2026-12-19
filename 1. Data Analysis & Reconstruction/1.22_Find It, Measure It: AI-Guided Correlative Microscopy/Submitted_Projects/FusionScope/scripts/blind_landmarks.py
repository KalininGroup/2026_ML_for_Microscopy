"""Blind human landmark check for the brass AFM -> SEM registration.

The reviewer never sees the fitted transform: the SEM (BSD sum) and the AFM
height map are shown side by side in their own pixel grids.

    python scripts/blind_landmarks.py annotate   # click pairs: SEM point, then the same feature in AFM
    python scripts/blind_landmarks.py score      # error of each transform on the clicked pairs (µm)

Annotate: left-click a feature in the left (SEM) panel, then the same feature
in the right (AFM) panel; repeat (aim for 15-30 pairs spread over the field);
close the window to finish.  Clicks in the wrong panel are ignored, each pair
is numbered on screen, right-click undoes, and the file is saved after every
pair.  Pairs are saved to results/brass/blind_landmarks.csv.
Click precision is typically 1-2 px, i.e. 0.05-0.1 µm on the AFM grid, so
the score is an upper bound on registration error.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fsw import bsd, io, registration as R  # noqa: E402

CSV = ROOT / "results" / "brass" / "blind_landmarks.csv"


def load():
    d = io.load_brass()
    dec = bsd.decompose(d["bsd"])
    return d, dec


def _save(pairs):
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sem_col", "sem_row", "afm_col", "afm_row"])
        w.writerows(pairs)


def annotate():
    import matplotlib.pyplot as plt
    d, dec = load()
    fig, ax = plt.subplots(1, 2, figsize=(16, 8))
    S = np.where(dec["valid"], dec["S"], np.nanmedian(dec["S"]))
    for a, img, t in [(ax[0], R.highpass(S, 20), "1) SEM / BSD sum: click a feature"),
                      (ax[1], R.highpass(d["afm_trace"], 10), "2) AFM height: click the same feature")]:
        lo, hi = np.nanpercentile(img, [1, 99])
        a.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        a.set_title(t)
    status = fig.suptitle("")
    pairs, pending, marks = [], [], []

    def refresh():
        nxt = "SEM (left)" if not pending else "AFM (right)"
        status.set_text(f"{len(pairs)} pairs saved | next click: {nxt} | right-click = undo | "
                        "zoom/pan with toolbar, switch it off to click | close window = done")
        fig.canvas.draw_idle()

    def on_click(ev):
        if fig.canvas.toolbar is not None and fig.canvas.toolbar.mode:
            return  # zoom/pan active
        if ev.button == 3:  # undo the last click
            if pending:
                pending.clear()
            elif pairs:
                pairs.pop()
                _save(pairs)
            if marks:
                for m in marks.pop():
                    m.remove()
            refresh()
            return
        if ev.button != 1 or ev.xdata is None:
            return
        want = ax[0] if not pending else ax[1]
        if ev.inaxes is not want:
            return  # wrong panel: ignored, so pairs can never get out of order
        n = len(pairs) + 1
        col = "r" if not pending else "c"
        artists = [want.plot(ev.xdata, ev.ydata, "+", color=col, ms=12, mew=2)[0],
                   want.text(ev.xdata + 4, ev.ydata - 4, str(n), color=col, fontsize=10, weight="bold")]
        if not pending:
            pending.append((ev.xdata, ev.ydata))
            marks.append(artists)
        else:
            c1, r1 = pending.pop()
            pairs.append((c1, r1, ev.xdata, ev.ydata))
            marks[-1].extend(artists)
            _save(pairs)
        refresh()

    fig.canvas.mpl_connect("button_press_event", on_click)
    refresh()
    plt.show()
    _save(pairs)
    print(f"saved {len(pairs)} pairs to {CSV}")


def score():
    d, dec = load()
    sf, af = d["sem_frame"], d["afm_frame"]
    pairs = np.loadtxt(CSV, delimiter=",", skiprows=1).reshape(-1, 4)
    cp = np.c_[pairs, np.ones(len(pairs))]
    S = dec["S"]
    scale = (sf.px / af.px, sf.py / af.py)
    reg = R.register(R.highpass(S, 6), dec["valid"], R.highpass(d["afm_trace"], 3.5), scale, moving_px_um=(af.px, af.py))
    pr = d["provided_registration"]["afm_to_sem"]
    ratio = (pr["native_pixel_scale_ratio_sem_per_afm_x"], pr["native_pixel_scale_ratio_sem_per_afm_y"])
    t = pr["anchor_translation_sem_grid_pixels"]
    fns = {"ours (quadratic)": reg.model,
           "provided single-anchor": lambda c, r: ((np.asarray(c) - t[0]) / ratio[0], (np.asarray(r) - t[1]) / ratio[1]),
           "stage coordinates": lambda c, r: af.to_pix(*sf.to_world(c, r))}
    out = {"n_pairs": int(len(cp))}
    print(f"{len(cp)} blind landmark pairs")
    for k, fn in fns.items():
        e = R.eval_transform_on_cp(cp, fn, (af.px, af.py))
        out[k] = {"median_um": float(e["median_um"]), "p90_um": float(e["p90_um"])}
        print(f"  {k:24s} median {e['median_um']:.3f} µm   p90 {e['p90_um']:.3f} µm")
    # resolution of the check itself, using no transform: leave-one-out affine through the clicks only
    A = np.c_[pairs[:, 0], pairs[:, 1], np.ones(len(pairs))]
    loo = []
    for i in range(len(pairs)):
        m = np.arange(len(pairs)) != i
        cx = np.linalg.lstsq(A[m], pairs[m, 2], rcond=None)[0]
        cy = np.linalg.lstsq(A[m], pairs[m, 3], rcond=None)[0]
        loo.append(np.hypot((A[i] @ cx - pairs[i, 2]) * af.px, (A[i] @ cy - pairs[i, 3]) * af.py))
    out["click_self_consistency_affine_loo"] = {"median_um": float(np.median(loo)), "p90_um": float(np.percentile(loo, 90))}
    print(f"  {'clicks alone (affine LOO)':24s} median {np.median(loo):.3f} µm   p90 {np.percentile(loo, 90):.3f} µm"
          "   <- resolution of this check")
    # SEM clicks that the fitted map sends outside the AFM scan cannot have a true AFM partner
    u, v = reg.model(pairs[:, 0], pairs[:, 1])
    ny, nx = d["afm_trace"].shape
    outside = (np.asarray(u) < 0) | (np.asarray(v) < 0) | (np.asarray(u) > nx - 1) | (np.asarray(v) > ny - 1)
    out["sem_clicks_mapped_outside_afm_field"] = int(outside.sum())
    print(f"  SEM clicks mapped outside the AFM field by the fitted map: {int(outside.sum())}")
    import json
    (CSV.parent / "blind_landmarks_score.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    {"annotate": annotate, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "score"]()
