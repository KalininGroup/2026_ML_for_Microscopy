"""Detector on the synthetic image (truth known). Run BEFORE real images.

Found     = share of the true centre line (inside the frame, >150 nm from the
            border, outside gaps) with a detected centre-line pixel within 40 nm.
False     = detected centre-line length farther than 100 nm from the true line.
Gaps      = share of each gap's length where a detection is within 40 nm
            (a detector that 'bridges' gaps would score high here).
Also: Dice of the detected band vs a true band (between the two true lines).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import sys
from detector import detect, detect_v2, dice
V2 = len(sys.argv) > 1 and sys.argv[1] == 'v2'
from profile_check import OUT

FIELD = 6000.0


def main():
    tr = np.load(OUT / "synth_image_truth.npz")
    C, s, S, gaps = tr["centre_xy_nm"], tr["s_nm"], tr["separation_nm"], tr["gaps_s_nm"]
    for px in (3.38, 5.51):
        img = np.load(OUT / f"synth_image_{px}.npy").astype(float)
        d = detect_v2(img, px) if V2 else detect(img, px)
        rr, cc = np.nonzero(d["skel"])
        D = np.c_[(cc + 0.5) * px, (rr + 0.5) * px]
        inside = ((C[:, 0] > 150) & (C[:, 0] < FIELD - 150) &
                  (C[:, 1] > 150) & (C[:, 1] < FIELD - 150))
        in_gap = np.zeros(len(s), bool)
        for a, b in gaps:
            in_gap |= (s >= a) & (s <= b)
        tD = cKDTree(D) if len(D) else None
        dist_true = tD.query(C)[0] if tD else np.full(len(C), np.inf)
        found = np.mean(dist_true[inside & ~in_gap] <= 40)
        tC = cKDTree(C)
        dist_det, kk = tC.query(D)
        false_len = np.sum(dist_det > 100) * px
        total_len = len(D) * px
        # separation measured by the detector near the true line
        near = dist_det <= 40
        sep_err = d["sep"][rr[near], cc[near]] - S[kk[near]]
        sep_err = sep_err[d["sep"][rr[near], cc[near]] > 0]
        # true band between the two lines (pixels whose |d| <= S/2)
        n = img.shape[0]
        jj, ii = np.meshgrid(np.arange(n), np.arange(n))
        P = np.c_[(jj.ravel() + 0.5) * px, (ii.ravel() + 0.5) * px]
        _, k = tC.query(P)
        T = np.gradient(C, axis=0); T /= np.hypot(*T.T)[:, None]
        N = np.c_[-T[:, 1], T[:, 0]]
        dd = np.einsum("ij,ij->i", P - C[k], N[k])
        band_true = (np.abs(dd) <= S[k] / 2).reshape(n, n)
        gap_px = np.zeros(len(P), bool)
        for a, b in gaps:
            gap_px |= (s[k] >= a) & (s[k] <= b)
        band_true &= ~gap_px.reshape(n, n)
        print(f"\n=== synthetic image, {px} nm/px ===")
        print(f"sigma {d['sigma']:.2f}, candidates {d['n_cand']}, time coarse {d['t_coarse']:.0f} s, "
              f"total {d['t_total']:.0f} s, capped {d['capped']}")
        print(f"FOUND: {100*found:.1f}% of the true centre line (outside gaps) within 40 nm of a detection")
        print(f"FALSE: {false_len/1000:.2f} µm of {total_len/1000:.2f} µm detected centre line is "
              f">100 nm from the truth ({100*false_len/max(total_len,1):.1f}%); "
              f"pieces kept: {len(d['comp_len'])}")
        for (a, b), L in zip(gaps, b_len := gaps[:, 1] - gaps[:, 0]):
            m = (s >= a) & (s <= b) & inside
            if m.any():
                print(f"   gap {L:4.0f} nm: {100*np.mean(dist_true[m] <= 40):5.1f}% of its length "
                      f"has a detection within 40 nm (0% = gap left open)")
        if len(sep_err):
            print(f"separation from the detector score map near the true line: median error "
                  f"{np.median(sep_err):+.1f} nm, 10-90% {np.percentile(sep_err,10):+.1f} to "
                  f"{np.percentile(sep_err,90):+.1f}")
        print(f"Dice (detected band vs true band between the lines): {dice(d['band'], band_true):.3f}")
        import csv, os
        fn = OUT / "detector_synth_summary.csv"
        new_file = not os.path.exists(fn)
        with open(fn, "a", newline="") as fh:
            w = csv.writer(fh)
            if new_file:
                w.writerow(["version", "px", "sigma", "found_share", "false_len_um", "total_len_um",
                            "false_share", "dice_band", "gap_cover_150_500_50_350_100_250", "time_s"])
            cov = []
            for a, b in gaps:
                mm = (s >= a) & (s <= b) & inside
                cov.append(f"{100*np.mean(dist_true[mm] <= 40):.0f}")
            w.writerow(["v2" if V2 else "v1", px, f"{d['sigma']:.2f}", f"{found:.3f}",
                        f"{false_len/1000:.2f}", f"{total_len/1000:.2f}",
                        f"{false_len/max(total_len,1):.3f}", f"{dice(d['band'], band_true):.3f}",
                        "/".join(cov), f"{d['t_total']:.0f}"])
        if px == 3.38:
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none",
                      extent=[0, FIELD, FIELD, 0])
            ax.plot(C[inside, 0], C[inside, 1], ".", ms=0.5, color="yellow", alpha=0.6,
                    label="true centre line")
            far = dist_det > 100
            ax.plot(D[~far, 0], D[~far, 1], ".", ms=1.2, color="tab:blue",
                    label="detected, on the membrane")
            ax.plot(D[far, 0], D[far, 1], ".", ms=2.5, color="tab:red",
                    label="detected, >100 nm from the truth (false)")
            for a, b in gaps:
                m = (s >= a) & (s <= b)
                ax.plot(C[m, 0], C[m, 1] - 200, color="magenta", lw=2.5)
            ax.plot([], [], color="magenta", lw=2.5, label="true gaps (drawn 200 nm above)")
            ax.set_xlim(0, FIELD); ax.set_ylim(FIELD, 0)
            ax.legend(loc="upper right", fontsize=9, markerscale=6)
            ax.set_title(f"Detector {'v2 (200 nm along-line averaging)' if V2 else 'v1'} on the synthetic image (3.38 nm/px): found {100*found:.0f}% "
                         f"of the membrane, {false_len/1000:.2f} µm false")
            fig.tight_layout()
            fig.savefig(OUT / ("detector_synth_v2.png" if V2 else "detector_synth.png"), dpi=120)
            plt.close(fig)
    print("\nsaved: results/detector_synth.png")


if __name__ == "__main__":
    main()
