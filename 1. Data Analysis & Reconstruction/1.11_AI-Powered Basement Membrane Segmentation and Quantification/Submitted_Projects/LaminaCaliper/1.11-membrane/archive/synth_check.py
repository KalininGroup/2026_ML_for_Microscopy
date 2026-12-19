"""PART 2: does the SEPARATION measurement recover a known truth?

Synthetic 1-D profiles, measured with exactly the same separation.measure()
and noise_px() as the real data.

Truth model (all in nm):
  level 145 everywhere, two dark Gaussian lines of depth A = 50 and FWHM w
  at c - S/2 and c + S/2; c = random centre offset, uniform in [-15, 15]
  (the mask centre is not on the structure).
  Optional DISTRACTOR: a deeper dark structure (depth 1.5 A, FWHM 40 nm)
  70 nm outside one of the two lines, random side.
  Blur: Gaussian, FWHM 7 nm (applied analytically: widths add in quadrature).
  Pixels: box-averaged over the pixel width, random sub-pixel phase.
  Noise: white Gaussian per pixel, sigma = median noise measured on the real
  images of that pixel size with the same pixel-centre estimator (noise_px).
  The measurement re-estimates sigma from the synthetic pixels itself.
"""
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from profile_check import OUT
from separation import measure, noise_px, real_noise_levels

PX = {3.38: None, 5.51: None, 7.0: None, 15.61: None}  # filled from real images
S_TRUE = np.arange(40, 251, 10)
WIDTHS = (8, 40)          # true dark-line FWHM: cell membrane / lamina densa
A, BASE = 50.0, 145.0
BLUR_FWHM = 7.0
N = 200
HALF_NM = 300
F = 2 * np.sqrt(2 * np.log(2))   # FWHM = F * sigma
rng = np.random.default_rng(1)


def truth(x, S, w, c, distractor_side):
    sw = np.hypot(w / F, BLUR_FWHM / F)
    y = BASE - A * (np.exp(-(x - c + S / 2) ** 2 / (2 * sw ** 2))
                    + np.exp(-(x - c - S / 2) ** 2 / (2 * sw ** 2)))
    if distractor_side:
        sd = np.hypot(40 / F, BLUR_FWHM / F)
        xd = c + distractor_side * (S / 2 + 70)
        y -= 1.5 * A * np.exp(-(x - xd) ** 2 / (2 * sd ** 2))
    return y


def make_profile(px, noise, S, w, distractor):
    c = rng.uniform(-15, 15)
    phase = rng.uniform(0, 1)
    n = int(np.ceil((HALF_NM + 40) / px))
    xp = (np.arange(-n, n + 1) + phase) * px
    sub = (np.arange(5) - 2) / 5 * px          # box average over the pixel
    side = rng.choice([-1, 1]) if distractor else 0
    vals = truth(xp[:, None] + sub[None, :], S, w, c, side).mean(1)
    vals = vals + rng.normal(0, noise, len(vals))
    raw = lambda x: np.interp(x, xp, vals)
    return raw, vals[np.abs(xp) <= HALF_NM]


def run():
    rows = []
    real = real_noise_levels()
    print("real noise (pixel-centre estimator), median per image:")
    for k, (p, n) in real.items():
        print(f"  {k:9s} px {p:5.2f}  sigma {n:5.2f}")
    for px in PX:
        PX[px] = float(np.median([n for p, n in real.values() if abs(p - px) < 0.01]))
    for px, noise in PX.items():
        print(f"synthetic px {px:5.2f}: per-pixel noise {noise:.2f}")
        for w in WIDTHS:
            for dist in (False, True):
                for S in S_TRUE:
                    res = {"a": [], "b": []}
                    for _ in range(N):
                        raw, pix = make_profile(px, noise, S, w, dist)
                        sig = noise_px(pix)
                        for rule in ("a", "b"):
                            res[rule].append(measure(raw, px, sig, rule=rule))
                    for rule, ms in res.items():
                        rd = [m for m in ms if m["reason"] == ""]
                        err = np.array([m["sep"] - S for m in rd])
                        fw = np.array([m[f"fwhm_{s}"] for m in rd for s in ("left", "right")])
                        rows.append(dict(
                            px=px, w=w, distractor=dist, rule=rule, S=S,
                            readable=len(rd) / N,
                            fit_fail=np.mean(["fit_fail" in m["reason"] for m in ms]),
                            coverage=np.mean([abs(m["sep"] - S) <= m["sep_err"] for m in rd])
                            if rd else np.nan,
                            bias=np.median(err) if len(err) else np.nan,
                            q10=np.percentile(err, 10) if len(err) else np.nan,
                            q90=np.percentile(err, 90) if len(err) else np.nan,
                            within10=np.mean(np.abs(err) <= 10) if len(err) else np.nan,
                            within10_all=np.sum(np.abs(err) <= 10) / N,
                            err_reported=np.median([m["sep_err"] for m in rd]) if rd else np.nan,
                            err_actual=(np.percentile(err, 84) - np.percentile(err, 16)) / 2
                            if len(err) > 5 else np.nan,
                            sigma_est=np.median([m["sigma"] for m in ms]),
                            fwhm=np.nanmedian(fw) if len(fw) else np.nan))
    return rows


def smallest_ok(sub, crit):
    """smallest S such that crit holds for it and every larger S."""
    ok = [crit(r) for r in sub]
    best = np.nan
    for r, o in zip(reversed(sub), reversed(ok)):
        if not o:
            break
        best = r["S"]
    return best


def main():
    rows = run()
    with open(OUT / "synth_check.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    def sel(px, w, dist, rule):
        return [r for r in rows if r["px"] == px and r["w"] == w
                and r["distractor"] == dist and r["rule"] == rule]

    crit_bias = lambda r: abs(r["bias"]) <= 10 and r["readable"] >= 0.5
    crit_80 = lambda r: r["within10_all"] >= 0.8

    SS = (60, 100, 150, 200)
    for w in WIDTHS:
        print(f"\n=== true line FWHM {w} nm ===")
        print("min S = smallest true S recovered within 10 nm (|median error| <= 10 and >= 50% readable,")
        print("        for it and every larger S).  bias / scatter in nm at S = 60/100/150/200;")
        print("scatter = real 1-sigma scatter of the error ((p84-p16)/2); err rep = median reported 1-sigma;")
        print("cover = share of readable profiles whose true error is within the reported 1-sigma (honest ~68%)")
        print(f"{'px':>6s} {'dist':>4s} {'rule':>4s} | {'minS':>4s} | {'bias':^27s} | {'scatter':^23s} | "
              f"{'read%':^19s} | {'fitfail%':>8s} | {'err rep':>7s} {'cover':>5s} | {'FWHM':>5s}")
        for px in PX:
            for dist in (False, True):
                for rule in ("a", "b"):
                    sub = sel(px, w, dist, rule)
                    at = {r["S"]: r for r in sub}
                    big = [r for r in sub if r["S"] >= 100]
                    print(f"{px:6.2f} {('yes' if dist else 'no'):>4s} {rule:>4s} | "
                          f"{smallest_ok(sub, crit_bias):4.0f} | "
                          + " ".join(f"{at[x]['bias']:+6.1f}" for x in SS) + " | "
                          + " ".join(f"{at[x]['err_actual']:5.1f}" for x in SS) + " | "
                          + " ".join(f"{100*at[x]['readable']:4.0f}" for x in SS)
                          + f" | {100*np.mean([r['fit_fail'] for r in sub]):8.1f}"
                          + f" | {np.nanmedian([r['err_reported'] for r in big]):7.1f}"
                          + f" {100*np.nanmedian([r['coverage'] for r in big]):5.0f}"
                          + f" | {np.nanmedian([r['fwhm'] for r in big]):5.1f}")

    # figures: bias +/- 10-90% vs true S, one file per line width
    colors = {3.38: "tab:blue", 5.51: "tab:green", 7.0: "tab:purple", 15.61: "tab:red"}
    for w in WIDTHS:
        fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
        for i, dist in enumerate((False, True)):
            for j, rule in enumerate(("a", "b")):
                ax = axs[i, j]
                for px in PX:
                    sub = sel(px, w, dist, rule)
                    S = np.array([r["S"] for r in sub])
                    ax.fill_between(S, [r["q10"] for r in sub], [r["q90"] for r in sub],
                                    color=colors[px], alpha=0.12)
                    ax.plot(S, [r["bias"] for r in sub], "o-", ms=3, color=colors[px],
                            label=f"{px} nm/px")
                ax.axhspan(-10, 10, color="0.9", zorder=0)
                ax.axhline(0, color="k", lw=0.6)
                ax.set_ylim(-120, 160)
                ax.set_title(f"rule ({rule}) {'deepest' if rule == 'a' else 'nearest deep'}, "
                             f"distractor {'yes' if dist else 'no'}", fontsize=10)
                if i == 1:
                    ax.set_xlabel("true SEPARATION (nm)")
                if j == 0:
                    ax.set_ylabel("measured − true (nm)\nmedian, band 10–90%")
        axs[0, 0].legend(frameon=False, fontsize=8)
        fig.suptitle(f"Synthetic test: dark lines of true FWHM {w} nm, blur 7 nm, "
                     f"grey band = ±10 nm", fontsize=11)
        fig.tight_layout()
        fig.savefig(OUT / f"synth_bias_w{w}.png", dpi=150)
        plt.close(fig)
    print("\nsaved: results/synth_check.csv, results/synth_bias_w8.png, results/synth_bias_w40.png")


if __name__ == "__main__":
    main()
