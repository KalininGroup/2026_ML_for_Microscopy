"""False-alarm audit of the frozen v3 detector on the TRAIN images (TEST stays closed).

The frozen model was fitted on all five TRAIN images, so this is in-sample: it shows
what the detector fires on, not how well it generalises.
Detected networks are cut at branch points; a piece = one unbranched segment.
A piece is 'false' if more than 80% of its centre-line length is > 100 nm from the mask.
Crops are drawn at native pixel size; the detection (found at 5.51 nm) is scaled to it.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.measure import find_contours

import detector_v3 as d3
from profile_all import CASES, load
from profile_check import OUT

CROP_NM, BAR_NM, N_SHOW = 2000, 500, 20


def main():
    d3.init_sep()
    fz, M = d3.frozen_model()
    pieces, nets = [], []
    for name in d3.TRAIN:
        img5, mask5, px5, pxn = d3.load_case(name)
        F, _, _ = d3.get_features(name, img5, px5)
        p = d3.prob_map(M, F)
        sk, _ = d3.postprocess(p, F[1], fz["threshold"], px5)
        sep_s = ndi.maximum_filter(np.where(p >= fz["threshold"], F[1], 0), size=5)
        d_mask = ndi.distance_transform_edt(~mask5) * px5
        n_pieces_net = ndi.label(sk, structure=np.ones((3, 3)))[1]
        nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode="constant") - 1
        seg = sk & ~ndi.binary_dilation(sk & (nb > 2))      # cut at branch points
        lab, n = ndi.label(seg, structure=np.ones((3, 3)))
        nets.append(n_pieces_net)
        for i, ix in ndi.value_indices(lab).items():
            if i == 0:
                continue
            far = d_mask[ix] > d3.FALSE_NM
            if far.mean() <= 0.8:
                continue
            r, c = ix
            k = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
            s = sep_s[ix]; s = s[s > 0]
            pieces.append(dict(image=name, piece=i, length_nm=len(r) * px5, far_share=far.mean(),
                               sep_median_nm=float(np.median(s)) if len(s) else np.nan,
                               row5=int(r[k]), col5=int(c[k]), px5=px5, px_native=pxn,
                               rows=r, cols=c))
    P = sorted(pieces, key=lambda q: -q["length_nm"])[:N_SHOW]
    cache = {}
    out = []
    for j, q in enumerate(P, 1):
        if q["image"] not in cache:
            case = [c for c in CASES if c[0] == q["image"]][0]
            mask, img, _, pxn = load(case[1], case[2])
            cache = {q["image"]: (mask, img)}
        mask, img = cache[q["image"]]
        f = q["px5"] / q["px_native"]
        h = int(round(CROP_NM / q["px_native"] / 2))
        r0, c0 = int(q["row5"] * f), int(q["col5"] * f)
        r0 = np.clip(r0, h, img.shape[0] - h); c0 = np.clip(c0, h, img.shape[1] - h)
        sl = (slice(r0 - h, r0 + h), slice(c0 - h, c0 + h))
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.imshow(img[sl], cmap="gray", vmin=0, vmax=255, interpolation="none")
        rr = q["rows"] * f - (r0 - h); cc = q["cols"] * f - (c0 - h)
        ins = (rr >= 0) & (rr < 2 * h) & (cc >= 0) & (cc < 2 * h)
        ax.plot(cc[ins], rr[ins], ".", ms=1.5, color="#f47230", label="detection (v3)")
        for ct in find_contours(mask[sl].astype(float), 0.5):
            ax.plot(ct[:, 1], ct[:, 0], color="#00b894", lw=1)
        ax.plot([], [], color="#00b894", lw=1, label="doctor's mask")
        L = BAR_NM / q["px_native"]
        ax.plot([2 * h - 20 - L, 2 * h - 20], [2 * h - 20] * 2, color="white", lw=3)
        ax.text(2 * h - 20 - L / 2, 2 * h - 30, "500 nm", color="white", ha="center", fontsize=9)
        ax.text(8, 20, f"{q['image']}  piece length {q['length_nm']:.0f} nm\n"
                       f"median separation {q['sep_median_nm']:.0f} nm",
                color="white", fontsize=9, va="top",
                bbox=dict(facecolor="black", alpha=0.5, lw=0))
        ax.legend(loc="lower left", fontsize=8, markerscale=6)
        ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(OUT / f"false_alarms_{j:02d}.png", dpi=110)
        plt.close(fig)
        out.append({k: v for k, v in q.items() if k not in ("rows", "cols")} | dict(crop=j))
    pd.DataFrame(out).to_csv(OUT / "false_alarms_index.csv", index=False)
    D = pd.DataFrame([{k: v for k, v in q.items() if k not in ("rows", "cols")} for q in pieces])
    print(f"kept networks on TRAIN: {sum(nets)}; false unbranched segments: {len(D)}, total {D.length_nm.sum()/1000:.1f} um; "
          f"20 longest: {P[-1]['length_nm']:.0f}-{P[0]['length_nm']:.0f} nm; per image "
          + ", ".join(f"{k[4:]} {v}" for k, v in pd.Series([q['image'] for q in P]).value_counts().items()))


if __name__ == "__main__":
    main()
