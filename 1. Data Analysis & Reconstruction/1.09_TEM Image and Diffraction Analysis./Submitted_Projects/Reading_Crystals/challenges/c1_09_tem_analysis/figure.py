"""Figure of the two parts, on our own cases with known answers. Run in this folder: python figure.py -> figure.png
Reads the 180 new CTF cases (outputs/1.09/fresh_all, fresh_small) with the fits that dev_ctf.py stored next to them, and outputs/1.09/test_diffraction.csv (240 patterns)."""
import csv, json, pathlib
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ctf import Fit

O = pathlib.Path("../../outputs/1.09"); SETS = ("fresh_all", "fresh_small"); PIX = 200 / 224


if __name__ == "__main__":
    T, R, IMG = [], [], []
    for d in SETS:
        t = list(csv.DictReader(open(O / d / "dev.csv"))); T += t; R += json.load(open(O / d / "fits.json")); IMG += [O / d / f"dev-{i:03d}.npz" for i in range(len(t))]
    t, r = np.array([float(q["defocus_nm"]) for q in T]), np.array([q["defocus_nm"] for q in R]); f = np.array([float(q["ref_df"]) for q in T]); s = np.array([float(q["astigmatism_nm"]) for q in T]); sa = np.array([q["astigmatism_nm"] for q in R])
    e, g = r - t, f - t; print("defocus error, median: ours %.2f, reference %.2f nm; cases beyond 5 nm: ours %d, reference %d" % (np.median(e), np.median(g), (abs(e) > 5).sum(), (abs(g) > 5).sum()))
    print("ours beyond 5 nm: (true defocus, true astigmatism, found defocus, found astigmatism)", [(round(a, 1), round(b, 1), round(x, 1), round(y, 1)) for a, b, x, y, z in zip(t, s, r, sa, e) if abs(z) > 5])
    k = s < 6; print("true astigmatism under 6 nm: %d cases, ours minus true, sorted:" % k.sum(), np.sort((sa - s)[k]).round(1).tolist())
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c8c8c8"}); fig, ax = plt.subplots(1, 3, figsize=(14.5, 4.9), dpi=125, gridspec_kw=dict(width_ratios=[1, 1.25, 1.25]))
    i = int(np.argmin(abs(t + 110) + abs(s - 20) + 20 * np.array([q["counts"] != "1000" for q in T]))); x = np.load(IMG[i])["image"]; n = len(x); x = x / x.mean() - 1; w = np.hanning(n)
    P = np.fft.fftshift(abs(np.fft.fft2(x * np.outer(w, w))) ** 2); q = np.fft.fftshift(np.fft.fftfreq(n, PIX)); kx, ky = np.meshgrid(q, q); K = np.hypot(kx, ky); F = Fit(np.load(IMG[i])["image"], PIX)
    from scipy.ndimage import gaussian_filter
    L = np.log(gaussian_filter(P, 1.2)); m = (K < .4) & (K > .05); ax[0].imshow(L, cmap="gray", extent=[q[0], q[-1], q[-1], q[0]], vmin=np.percentile(L[m], 3), vmax=np.percentile(L[m], 99.5))
    D = r[i] + sa[i] * np.cos(2 * (np.arctan2(ky, kx) - np.radians(R[i]["astigmatism_deg"]))); chi = np.pi * F.lam * D * 10 * K ** 2 + .5 * np.pi * F.Cs * F.lam ** 3 * K ** 4 + F.w; z = np.where((K < .54) & (kx > 0), np.sin(chi), np.nan)
    ax[0].contour(kx, ky, z, levels=[0], colors="#f47230", linewidths=1.1); ax[0].set_xlim(-.54, .54); ax[0].set_ylim(.54, -.54); ax[0].set_xlabel("spatial frequency, 1/Å"); ax[0].set_ylabel("spatial frequency, 1/Å"); ax[0].set_title(f"A  One image: dark rings we predict (orange)\nfound {r[i]:.1f} nm, astig. {sa[i]:.1f}; true {t[i]:.1f}, {s[i]:.1f}", loc="left", fontsize=10)
    for y, c_, m_, l in ((g, "#f47230", "D", "TEM-view's fitter"), (e, "#257de0", "o", "ours")): ax[1].scatter(s, np.clip(y, -8.6, 8.6), s=30, color=c_, marker=m_, ec="white", lw=.6, label=l)
    ax[1].axhline(0, color="#9c9c9c", lw=1); [ax[1].axhline(v, color="#9c9c9c", lw=.8, ls=":") for v in (-8, 8)]; ax[1].set_ylim(-9.3, 11.5); ax[1].set_xlabel("true astigmatism, nm"); ax[1].set_ylabel("found minus true defocus, nm\n(beyond the dotted lines: more than 8 nm off)"); ax[1].set_title("B  Defocus error, 180 new cases", loc="left", fontsize=10); ax[1].legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
    Q = [q for q in csv.DictReader(open(O / "test_diffraction.csv")) if q["set"] == "other"]; Ls = sorted({int(q["L"]) for q in Q}); rng = np.random.default_rng(0)
    for j, (sp, n_, c_, m_) in enumerate((("au", "gold", "#257de0", "o"), ("si", "silicon", "#f47230", "s"), ("sto", "SrTiO3", "#00b894", "^"))):
        u = [q for q in Q if q["true"] == sp]; ok = [q for q in u if q["found"] == sp]; bad = [q for q in u if q["found"] != sp]; px = lambda v: [Ls.index(int(q["L"])) + (j - 1) * .24 + rng.uniform(-.07, .07) for q in v]
        ax[2].scatter(px(ok), np.clip([100 * float(q["err"]) for q in ok], -9, 9), s=24, color=c_, marker=m_, ec="white", lw=.5, label=n_); ax[2].scatter(px(bad), [-10.5] * len(bad), s=34, color=c_, marker="X", ec="#191919", lw=.6)
        print(n_, "wrong crystal", len(bad), "of", len(u))
    ax[2].axhspan(-2, 2, color="#e6e6e6", zorder=0); ax[2].set_xticks(range(len(Ls)), Ls); ax[2].set_ylim(-11.6, 11); ax[2].set_xlabel("camera length, mm"); ax[2].set_ylabel("found minus true lattice parameter, pm"); ax[2].set_title("C  Diffraction, random thickness and tilt, 180 patterns\n(crosses at the bottom: wrong crystal)", loc="left", fontsize=10); ax[2].legend(frameon=False, fontsize=9, loc="upper left", ncol=3)
    for a in ax[1:]: [a.spines[v].set_visible(False) for v in ("top", "right")]
    fig.tight_layout(); fig.savefig("figure.png")
