"""2-D synthetic membrane image with known truth, and the frozen pipeline on it.

Truth (all in nm, field 6000 x 6000):
  centre line: x from -100 to 6100, y = 3000 + 900 sin(2 pi x / 7000) + 120 sin(2 pi x / 2300)
  SEPARATION along arc length s: S(s) = 60 + 140 (1 - cos(pi s / L)) / 2   (60 -> 200)
  two dark lines at +/- S/2 from the centre line, true FWHM 15 nm, depth 50,
  blur FWHM 7 nm (folded into the line width)
  background: 142 + 12 tanh(-d / 40)  (one side brighter, like two cells)
  6 GAPS where both lines vanish (10-nm smooth edges), lengths 50..500 nm
  DISTRACTORS: a dark line 130 nm beside the band over one stretch,
  3 dark rings (vesicle-like), 15 dark blobs at random places,
  correlated texture (white noise smoothed over 20 nm, SD 6 grey levels)
  per-pixel white noise = median measured on real images (5.45 at 3.38, 6.05 at 5.51)
  pixels: 2 x 2 supersampled box average, rounded to 8-bit
Mask for the pipeline: all pixels within 40 nm of the TRUE centre line (a brush).
"""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

import separation as sep
from profile_check import OUT

FIELD = 6000.0
A_LINE, FWHM_LINE, BLUR = 50.0, 15.0, 7.0
F = 2 * np.sqrt(2 * np.log(2))
SIG_L = np.hypot(FWHM_LINE, BLUR) / F
GAP_LEN = [150, 500, 50, 350, 100, 250]
GAP_FRAC = [0.12, 0.27, 0.42, 0.60, 0.74, 0.87]
D1_FRAC = (0.48, 0.55)       # dark line 130 nm beside the band over this stretch
D1_OFF = 130.0
NOISE = {3.38: 5.45, 5.51: 6.05}
TEXT_SD, TEXT_CORR = 6.0, 20.0
rng = np.random.default_rng(7)


def build_truth():
    x = np.arange(-100, 6100.5, 0.5)
    y = 3000 + 900 * np.sin(2 * np.pi * x / 7000) + 120 * np.sin(2 * np.pi * x / 2300)
    C = np.c_[x, y]
    seg = np.hypot(*np.diff(C, axis=0).T)
    s = np.r_[0, np.cumsum(seg)]
    T = np.gradient(C, axis=0)
    T /= np.hypot(*T.T)[:, None]
    N = np.c_[-T[:, 1], T[:, 0]]
    L = s[-1]
    gaps = [(f * L - g / 2, f * L + g / 2) for f, g in zip(GAP_FRAC, GAP_LEN)]
    rings = []
    blobs = []
    tree = cKDTree(C)
    while len(rings) < 3:
        c = rng.uniform(500, 5500, 2)
        if tree.query(c)[0] > 450:
            rings.append((c[0], c[1], rng.uniform(60, 100)))
    for _ in range(15):
        c = rng.uniform(0, FIELD, 2)
        blobs.append((c[0], c[1], rng.uniform(20, 60), rng.uniform(30, 60),
                      float(tree.query(c)[0])))
    return dict(C=C, s=s, N=N, L=L, gaps=gaps, rings=rings, blobs=blobs, tree=tree,
                d1=(D1_FRAC[0] * L, D1_FRAC[1] * L))


def S_of(s, L):
    return 60 + 140 * (1 - np.cos(np.pi * s / L)) / 2


def smoothstep_on(s, a, b, w=10.0):
    """1 inside [a, b], 0 outside, smooth edges of width w."""
    return np.clip((s - a) / w + 0.5, 0, 1) * np.clip((b - s) / w + 0.5, 0, 1)


def signed(t, P):
    _, k = t["tree"].query(P)
    d = np.einsum("ij,ij->i", P - t["C"][k], t["N"][k])
    return d, t["s"][k]


def model(t, P):
    d, s = signed(t, P)
    S = S_of(s, t["L"])
    amp = np.ones_like(s)
    for a, b in t["gaps"]:
        amp -= smoothstep_on(s, a, b)
    amp = np.clip(amp, 0, 1) * A_LINE
    G = lambda u, sg: np.exp(-u ** 2 / (2 * sg ** 2))
    v = 142 + 12 * np.tanh(-d / 40) - amp * (G(d + S / 2, SIG_L) + G(d - S / 2, SIG_L))
    v -= A_LINE * smoothstep_on(s, *t["d1"], w=40) * G(d - D1_OFF, SIG_L)
    for cx, cy, r in t["rings"]:
        v -= A_LINE * G(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r, SIG_L)
    for cx, cy, sg, a, _ in t["blobs"]:
        v -= a * G(np.hypot(P[:, 0] - cx, P[:, 1] - cy), sg)
    return v


def render(t, px):
    n = int(round(FIELD / px))
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    img = np.zeros(n * n)
    for oy, ox in ((-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)):
        P = np.c_[((jj.ravel() + 0.5 + ox) * px), ((ii.ravel() + 0.5 + oy) * px)]
        for k in range(0, len(P), 2_000_000):
            img[k:k + 2_000_000] += model(t, P[k:k + 2_000_000]) / 4
    img = img.reshape(n, n)
    tex = ndi.gaussian_filter(rng.normal(0, 1, (n, n)), TEXT_CORR / px)
    img += tex / tex.std() * TEXT_SD
    img += rng.normal(0, NOISE[px], (n, n))
    img = np.clip(np.round(img), 0, 255)
    Pc = np.c_[(jj.ravel() + 0.5) * px, (ii.ravel() + 0.5) * px]
    d, _ = signed(t, Pc)
    mask = (np.abs(d) <= 40).reshape(n, n)
    return img, mask


def evaluate(t, rows, px):
    P = np.array([[(r["col"] + 0.5) * px, (r["row"] + 0.5) * px] for r in rows])
    _, s = signed(t, P)
    ev = []
    for r, si in zip(rows, s):
        in_gap = any(a <= si <= b for a, b in t["gaps"])
        near_gap = any(a - 20 <= si <= b + 20 for a, b in t["gaps"])
        ev.append(dict(s=si, S_true=S_of(si, t["L"]), in_gap=in_gap, near_gap=near_gap,
                       in_d1=t["d1"][0] <= si <= t["d1"][1], readable=r["readable"],
                       sep=r["sep"], sep_err=r["sep_err"], reason=r["reason"]))
    return ev


def report(ev, t, label):
    print(f"\n--- {label} ---")
    ok = [e for e in ev if e["readable"] and not e["near_gap"]]
    err = np.array([e["sep"] - e["S_true"] for e in ok])
    serr = np.array([e["sep_err"] for e in ok])
    print(f"points {len(ev)}, readable {sum(e['readable'] for e in ev)}")
    print(f"SEPARATION error on readable points on continuous membrane (n={len(err)}): "
          f"median {np.median(err):+.1f} nm, 10-90% {np.percentile(err,10):+.1f} to "
          f"{np.percentile(err,90):+.1f}, within ±10 nm: {100*np.mean(np.abs(err)<=10):.0f}%, "
          f"within reported 1σ: {100*np.mean(np.abs(err)<=serr):.0f}%")
    for lo, hi in ((60, 100), (100, 150), (150, 200.1)):
        e = [x["sep"] - x["S_true"] for x in ok if lo <= x["S_true"] < hi]
        if e:
            print(f"   true S {lo:3.0f}-{hi:3.0f}: n={len(e):3d} median error {np.median(e):+6.1f}, "
                  f"within ±10 nm {100*np.mean(np.abs(np.array(e))<=10):3.0f}%")
    d1 = [x["sep"] - x["S_true"] for x in ok if x["in_d1"]]
    if d1:
        print(f"   on the distractor-line stretch: n={len(d1)}, median error {np.median(d1):+.1f}")
    print("gaps (true length, points inside, of which interrupted):")
    det = 0
    for (a, b), g in zip(t["gaps"], GAP_LEN):
        inside = [e for e in ev if a - 10 <= e["s"] <= b + 10]
        n_int = sum(not e["readable"] for e in inside)
        det += n_int > 0
        print(f"   {g:4d} nm at s={a:6.0f}-{b:6.0f}: {len(inside)} points, {n_int} interrupted"
              + ("  DETECTED" if n_int else ("  missed" if inside else "  no point fell inside")))
    cont = [e for e in ev if not e["near_gap"]]
    false_int = [e for e in cont if not e["readable"]]
    reasons = {}
    for e in false_int:
        for x in filter(None, e["reason"].split("+")):
            x = x.replace("_left", "").replace("_right", "")
            reasons[x] = reasons.get(x, 0) + 1
    print(f"gaps detected: {det} of {len(GAP_LEN)}")
    print(f"interruptions on CONTINUOUS membrane: {len(false_int)} of {len(cont)} points "
          f"({100*len(false_int)/len(cont):.1f}%), reasons {reasons}")
    gap_pts = [e for e in ev if e["in_gap"]]
    print(f"points truly inside gaps read as READABLE (false reading): "
          f"{sum(e['readable'] for e in gap_pts)} of {len(gap_pts)}")
    true_frac = sum(GAP_LEN) / t["L"]
    print(f"true gap fraction of length: {100*true_frac:.1f}%; reported interruption fraction: "
          f"{100*np.mean([not e['readable'] for e in ev]):.1f}%")


def main():
    t = build_truth()
    print(f"centre line length L = {t['L']:.0f} nm; gaps at s = "
          + ", ".join(f"{a:.0f}-{b:.0f}" for a, b in t["gaps"]))
    # truth files
    np.savez(OUT / "synth_image_truth.npz", centre_xy_nm=t["C"], s_nm=t["s"],
             separation_nm=S_of(t["s"], t["L"]), gaps_s_nm=np.array(t["gaps"]),
             d1_s_nm=np.array(t["d1"]), rings=np.array(t["rings"]), blobs=np.array(t["blobs"]))
    with open(OUT / "synth_image_gaps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["gap", "length_nm", "s_start_nm", "s_end_nm", "x_nm", "y_nm"])
        for i, ((a, b), g) in enumerate(zip(t["gaps"], GAP_LEN), 1):
            k = np.searchsorted(t["s"], (a + b) / 2)
            w.writerow([i, g, f"{a:.1f}", f"{b:.1f}", f"{t['C'][k,0]:.1f}", f"{t['C'][k,1]:.1f}"])

    results = {}
    for px in (3.38, 5.51):
        img, mask = render(t, px)
        np.save(OUT / f"synth_image_{px}.npy", img.astype(np.uint8))
        np.save(OUT / f"synth_mask_{px}.npy", mask)
        plt.imsave(OUT / ("synth_image.png" if px == 3.38 else f"synth_image_{px}.png"),
                   img, cmap="gray", vmin=0, vmax=255)
        print(f"\n=== {px} nm/px: image {img.shape}, noise (pixel estimator) "
              f"{sep.noise_px(img[200:600, 200:600]):.2f} ===")
        for rule in ("b", "a"):
            sep.RULE = rule
            rows, *_ = sep.analyse_arrays(f"synth {px}", img, mask, px)
            ev = evaluate(t, rows, px)
            report(ev, t, f"{px} nm/px, rule ({rule})")
            results[(px, rule)] = (ev, img, mask, rows)

    # truth overlay figure (3.38)
    ev, img, mask, rows = results[(3.38, "b")]
    px = 3.38
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="none",
              extent=[0, FIELD, FIELD, 0])
    sc = ax.scatter(t["C"][::40, 0], t["C"][::40, 1], c=S_of(t["s"][::40], t["L"]),
                    s=2, cmap="viridis")
    for (a, b), g in zip(t["gaps"], GAP_LEN):
        k = (t["s"] >= a) & (t["s"] <= b)
        ax.plot(t["C"][k, 0], t["C"][k, 1] - 250, color="red", lw=3)
        ax.text(t["C"][k, 0].mean(), t["C"][k, 1].mean() - 330, f"gap {g} nm", color="red",
                ha="center", fontsize=9)
    k = (t["s"] >= t["d1"][0]) & (t["s"] <= t["d1"][1])
    ax.plot(t["C"][k, 0], t["C"][k, 1] + 300, color="orange", lw=3)
    ax.text(t["C"][k, 0].mean(), t["C"][k, 1].mean() + 420, "distractor line 130 nm beside",
            color="orange", ha="center", fontsize=9)
    fig.colorbar(sc, ax=ax, shrink=0.6, label="true SEPARATION (nm)")
    ax.set_xlim(0, FIELD); ax.set_ylim(FIELD, 0)
    ax.set_xlabel("nm"); ax.set_ylabel("nm")
    ax.set_title("Synthetic image, 3.38 nm/px: truth overlay (centre line coloured by separation)")
    fig.tight_layout()
    fig.savefig(OUT / "synth_image_truth.png", dpi=110)
    plt.close(fig)

    # result figure: error along the membrane + interruptions vs gaps
    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for ax, px in zip(axs, (3.38, 5.51)):
        ev = results[(px, "b")][0]
        for a, b in t["gaps"]:
            ax.axvspan(a / 1000, b / 1000, color="red", alpha=0.15, lw=0)
        ax.axvspan(t["d1"][0] / 1000, t["d1"][1] / 1000, color="orange", alpha=0.15, lw=0)
        ok = [e for e in ev if e["readable"]]
        ax.errorbar([e["s"] / 1000 for e in ok], [e["sep"] - e["S_true"] for e in ok],
                    yerr=[e["sep_err"] for e in ok], fmt="o", ms=3, color="tab:blue", lw=0.7,
                    label="readable: measured − true SEPARATION (±1σ)")
        bad = [e for e in ev if not e["readable"]]
        ax.plot([e["s"] / 1000 for e in bad], [55] * len(bad), "x", color="tab:orange", ms=7,
                label="interruption reported")
        ax.axhspan(-10, 10, color="0.9", zorder=0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-80, 70)
        ax.set_ylabel("error (nm)")
        ax.set_title(f"{px} nm/px, rule (b): red = true gaps, orange = distractor line stretch",
                     fontsize=10)
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    axs[1].set_xlabel("position along the true centre line (µm); true separation rises 60 → 200 nm")
    fig.tight_layout()
    fig.savefig(OUT / "synth_image_result.png", dpi=150)
    plt.close(fig)
    print("\nsaved: results/synth_image.png, synth_image_5.51.png, synth_image_truth.png, "
          "synth_image_result.png, synth_image_truth.npz, synth_image_gaps.csv, "
          "synth_image_*.npy, synth_mask_*.npy")


if __name__ == "__main__":
    main()
