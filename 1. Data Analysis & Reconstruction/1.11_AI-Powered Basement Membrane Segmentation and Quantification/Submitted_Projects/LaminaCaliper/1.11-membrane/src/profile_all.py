"""Existing profile pipeline (profile_check.py) applied to all 9 masked TEM
images and the 1 masked SBF-SEM image. No new method, no width measurement.

Per image: 200 points, same directions, same discard rules, CLEAN image,
orientation rule = one side per centre-line piece (majority of higher background
on the left), see profile_views.piece_signs.
"""
import csv

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

from profile_check import ROOT, OUT, EV1, EV2, trace_segments, pick_points, run_profiles
from profile_views import oriented_stack, piece_signs, save_montage, save_summary

from profile_check import DATA_ROOT   # honours the LAMINA_DATA env var
TEM = DATA_ROOT / "NOMAD/TEM_nxs_files"
SEM = DATA_ROOT / "NOMAD/SEM_nxs_files"
CASES = [(f"TEM {n}", TEM / f"Os80_IIb_{n}_Basallamina.nxs", TEM / f"Os80_IIb_{n}.nxs")
         for n in ("05", "11", "17", "26")]
CASES += [("TEM 28", TEM / "Os80_IIb_28_Basallmina.nxs", TEM / "Os80_IIb_28.nxs")]
CASES += [(f"TEM {n}", TEM / f"Os80_IIb_{n}_Basallamina.nxs", TEM / f"Os80_IIb_{n}.nxs")
          for n in ("38", "39", "44", "46")]
SEM_CASE = ("SEM 0031", SEM / "03_Image_sequence_sorted_Hackathon0031_Basalamina.nxs",
            SEM / "03_Image_sequence_sorted_Hackathon0031.nxs")
XS = (-150, -70, 0, 70, 150)
UNIT = {"nm": 1.0, "um": 1000.0, "µm": 1000.0}


def load(annot, clean):
    with h5py.File(annot, "r") as f:
        mask = f[EV2 + "/real"][:] > 0
        ax = f[EV1 + "/axis_i"]
        px = float(np.median(np.diff(ax[:]))) * UNIT[ax.attrs["units"]]
        img_a = f[EV1 + "/real"][:].astype(float)
    with h5py.File(clean, "r") as f:
        img = f[EV1 + "/real"][:].astype(float)
    assert img.shape == mask.shape
    return mask, img, img_a, px


def ink_check(mask, img):
    """texture std inside / 4-px ring, and mean grey inside minus ring."""
    tex = img - ndi.gaussian_filter(img, 2)
    ring = ndi.binary_dilation(mask, iterations=4) & ~mask
    return tex[mask].std() / tex[ring].std(), img[mask].mean() - img[ring].mean()


def analyse(name, annot, clean):
    mask, img, img_a, px = load(annot, clean)
    skel = skeletonize(mask)
    segments, _ = trace_segments(skel)
    picks, _ = pick_points(segments, mask.shape)
    dist = ndi.distance_transform_edt(mask)
    rows, profs, t_nm = run_profiles(img, mask, px, segments, picks, dist)
    used = np.array([r["reason"] == "" for r in rows])
    mw = np.array([r["mask_width_nm"] for r in rows])
    stack, flipped = oriented_stack(rows, profs, picks, segments)
    sg, sg_old = piece_signs(rows, picks, segments)
    idx = [int(np.argmin(np.abs(t_nm - x))) for x in XS]
    s = stack[used]
    mean = s.mean(0)
    vals = mean[idx]
    # per-profile centre contrast (symmetric, so orientation does not matter)
    c = s[:, idx[2]] - (s[:, idx[0]] + s[:, idx[4]]) / 2
    tr, dm = ink_check(mask, img)
    tr_a, dm_a = ink_check(mask, img_a)
    return dict(name=name, px=px, n_used=int(used.sum()), n_flip=int(flipped[used].sum()),
                n_reoriented=int((sg != sg_old)[used].sum()),
                mw_med=float(np.median(mw)), vals=vals,
                contrast=vals[2] - (vals[0] + vals[4]) / 2,
                c_se=c.std(ddof=1) / np.sqrt(len(c)),
                ink=(tr, dm, tr_a, dm_a),
                t_nm=t_nm, stack=s, mw=mw[used])


def print_table(res):
    print(f"{'image':9s} {'px nm':>6s} {'used':>4s} {'flip':>4s} {'reor':>4s} {'maskW':>6s} | "
          + " ".join(f"{x:>6d}" for x in XS)
          + f" | {'0-mean(±150)':>13s} {'±SE':>5s} | ink: clean tex/dGrey  annot tex/dGrey")
    for r in res:
        tr, dm, tr_a, dm_a = r["ink"]
        print(f"{r['name']:9s} {r['px']:6.2f} {r['n_used']:4d} {r['n_flip']:4d} {r['n_reoriented']:4d} "
              f"{r['mw_med']:6.0f} | " + " ".join(f"{v:6.1f}" for v in r["vals"])
              + f" | {r['contrast']:+13.1f} {r['c_se']:5.1f} |"
              f"      {tr:4.2f} / {dm:+5.1f}      {tr_a:4.2f} / {dm_a:+5.1f}")


def main():
    res = [analyse(*c) for c in CASES]
    print("=== 9 TEM images, clean image, oriented mean of used profiles ===")
    print("columns -150..150: mean grey of oriented profile at that position (nm)")
    print("0-mean(±150) < 0 means centre darker than surroundings; ±SE over profiles")
    print_table(res)
    darker = [r["name"] for r in res if r["contrast"] < 0]
    sig = [r["name"] for r in res if r["contrast"] < -2 * r["c_se"]]
    print(f"centre darker than ±150 nm: {len(darker)} of {len(res)} {darker}")
    print(f"  of these, by more than 2 SE: {len(sig)} {sig}")

    # ---- narrow vs wide masks, pooled over 9 TEM images
    # pixel size differs between images (15.61 / 5.51 / 3.38 nm), so every
    # oriented profile is resampled (linear) onto one common 1-nm grid
    t_nm = np.arange(-300, 300.5, 1.0)
    S = np.vstack([np.array([np.interp(t_nm, r["t_nm"], p) for p in r["stack"]])
                   for r in res])
    W = np.concatenate([r["mw"] for r in res])
    q25, q75 = np.percentile(W, [25, 75])
    groups = {f"narrowest 25% (mask ≤ {q25:.0f} nm)": W <= q25,
              f"widest 25% (mask ≥ {q75:.0f} nm)": W >= q75,
              "all": np.ones_like(W, bool)}
    idx = [int(np.argmin(np.abs(t_nm - x))) for x in XS]
    print(f"\n=== pooled 9 TEM images: {len(W)} used profiles; "
          f"mask width quartiles {q25:.0f} / {np.median(W):.0f} / {q75:.0f} nm ===")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colors = {0: "tab:blue", 1: "tab:red", 2: "0.5"}
    for k, (lab, g) in enumerate(groups.items()):
        m = S[g].mean(0)
        se = S[g].std(0, ddof=1) / np.sqrt(g.sum())
        c = S[g][:, idx[2]] - (S[g][:, idx[0]] + S[g][:, idx[4]]) / 2
        print(f"{lab:32s} n={g.sum():4d} | " + " ".join(f"{m[i]:6.1f}" for i in idx)
              + f" | centre-mean(±150) {c.mean():+5.1f} ± {c.std(ddof=1)/np.sqrt(len(c)):.1f} (SE)")
        if lab == "all":
            ax.plot(t_nm, m, color=colors[k], lw=1, ls="--", label=f"{lab}, n={g.sum()}")
        else:
            ax.fill_between(t_nm, m - se, m + se, color=colors[k], alpha=0.2)
            ax.plot(t_nm, m, color=colors[k], lw=2, label=f"{lab}, n={g.sum()}")
    ax.axvline(0, color="0.3", ls=":", lw=1)
    ax.set_xlabel("position across membrane (nm); left = the piece's brighter side")
    ax.set_ylabel("grey level (mean ± SE)")
    ax.set_title("9 TEM images pooled: narrow vs wide mask")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "narrow_vs_wide.png", dpi=150)
    plt.close(fig)

    # ---- SBF-SEM
    sem = analyse(*SEM_CASE)
    print("\n=== SBF-SEM 0031 (clean image) ===")
    print_table([sem])
    print(f"samples per profile: {len(sem['t_nm'])} (TEM: {len(t_nm)})")
    save_montage(sem["stack"], sem["t_nm"], sem["mw"],
                 f"SBF-SEM 0031, {sem['n_used']} used profiles", OUT / "sem_straightened.png")
    save_summary(sem["stack"], sem["t_nm"], sem["mw"],
                 f"SBF-SEM 0031 oriented profiles, {sem['n_used']} used",
                 OUT / "sem_straightened_profile.png")

    with open(OUT / "profile_all.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "px_nm", "used", "flipped", "reoriented_vs_per_profile", "mask_width_median_nm"]
                   + [f"mean_at_{x}nm" for x in XS]
                   + ["centre_minus_pm150", "se", "clean_tex_ratio", "clean_dgrey",
                      "annot_tex_ratio", "annot_dgrey"])
        for r in res + [sem]:
            w.writerow([r["name"], f"{r['px']:.3f}", r["n_used"], r["n_flip"],
                        r["n_reoriented"], f"{r['mw_med']:.1f}"] + [f"{v:.2f}" for v in r["vals"]]
                       + [f"{r['contrast']:.2f}", f"{r['c_se']:.2f}"]
                       + [f"{v:.3f}" for v in r["ink"]])
    print("\nsaved: results/narrow_vs_wide.png, results/sem_straightened.png, "
          "results/sem_straightened_profile.png, results/profile_all.csv")


if __name__ == "__main__":
    main()
