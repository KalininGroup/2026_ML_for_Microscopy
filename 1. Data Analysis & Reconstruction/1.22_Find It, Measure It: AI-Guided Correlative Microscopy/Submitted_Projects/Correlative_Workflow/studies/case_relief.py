"""Synthetic case (d): the "notable relief" threshold.

Rules, on the RMS of each 28 px block of the AFM (1.35 µm, about 3 × 3 EDS pixels) in the band from 0.11 to 1.1 µm:
- R1, the current design standard: RMS above 3 times the AFM noise in the band;
- R2: RMS outside the background of the field itself (log RMS above median plus 3 robust deviations), with R1 as floor;
- upper quartile of the field (the old rule), only as reference.
Band noise: standard deviation of (aligned trace − retrace) ÷ √2 in the band; it is a lower bound,
because the common drift to the two passes cancels.
Synthetic (500 × 500 px of 48.1 nm; white noise of 1 nm plus per-line offset of 0.5 nm, independent in trace and
retrace): F0 smooth (negative control); F1 uniform scratches with RMS in band 10 times that of the noise (nothing is
notable); F2 the same scratches with 10 spots of RMS 2.5 times that of the scratches and a 390 nm pit (the spots and
the pit are notable).
Real: the brass AFM.

Criterion, written before running (20 seeds): the rule must mark at most 1% of the background blocks in F0 and F1
and find at least 90% of the spots in F2, in 80% of the seeds. In brass, if R1 marks more than 50% of the blocks
outside the pit, it is dropped as the design standard.

Usage: python case_relief.py <Brass/data/Brass folder>
"""

import io
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.filters import window
from skimage.registration import phase_cross_correlation

if isinstance(sys.stdout, io.TextIOWrapper):
    sys.stdout.reconfigure(encoding="utf-8")

PX = 24.08 / 500 * 1000  # nm per px of the brass AFM
S1, S2, B, n = 111 / PX, 1110 / PX, 28, 500
NB = n // B


def band(a):
    """Return the band-pass filtered image between scales S1 and S2."""
    return ndi.gaussian_filter(a, S1) - ndi.gaussian_filter(a, S2)


def block_rms(a):
    """Return the RMS of each B×B block of the input image, truncated to NB*B."""
    m = NB * B
    return np.sqrt((a[:m, :m] ** 2).reshape(NB, B, NB, B).mean((1, 3)))


def rules(bt, br, noise_background=None):
    """Compute the rule masks for a trace-retrace pair.

    Args:
        bt: band-pass filtered trace.
        br: band-pass filtered retrace, aligned to trace.
        noise_background: optional boolean mask of the region used to estimate noise; default uses whole image.

    Returns:
        noise: band noise estimate (nm).
        rms: block RMS map.
        r1: R1 mask (RMS > 3 * noise).
        r2: R2 mask (R1 & (log RMS z-score > 3)).
        qt: upper quartile mask (RMS > 75th percentile).
    """
    d = (bt - br) / np.sqrt(2)
    noise = float(np.std(d if noise_background is None else d[noise_background]))
    rms = block_rms(bt)
    r1 = rms > 3 * noise
    lg = np.log(rms)
    z = (lg - np.median(lg)) / (1.4826 * np.median(np.abs(lg - np.median(lg))))
    return noise, rms, r1, r1 & (z > 3), rms > np.percentile(rms, 75)


def afm_noise(rng):
    """Return synthetic AFM noise: 1 nm white noise plus 0.5 nm per-line offset."""
    return rng.normal(0, 1.0, (n, n)) + rng.normal(0, 0.5, (n, 1))


def scratches(rng, target_band_rms):
    """Generate smooth scratches with a given band RMS."""
    t = ndi.gaussian_filter(rng.standard_normal((n, n)), (15, 1.0))
    return t * target_band_rms / np.std(band(t))


NAMES = ("R1 (3 × noise)", "R2 (outside background, R1 floor)", "quartile")
if __name__ == "__main__":
    res = {c: {r: [] for r in NAMES} for c in ("F0", "F1", "F2 background", "F2 spots", "F2 pit")}
    for s in range(20):
        rng = np.random.default_rng(s)
        band_noise = np.std(band(afm_noise(np.random.default_rng(999))))
        base = {"F0": np.zeros((n, n)), "F1": scratches(rng, 10 * band_noise)}
        h2 = base["F1"].copy()
        blocks = rng.choice(NB * NB, 11, replace=False)
        patches, pit = blocks[:10], blocks[10]
        target = np.zeros((NB, NB), bool)
        scratch_rms = np.std(band(base["F1"]))
        # amplitude defined in the band: RMS of the filtered spot = 2.5 × RMS of the filtered scratches
        for k in patches:
            i, j = divmod(int(k), NB)
            p = np.zeros((n, n))
            p[i * B : (i + 1) * B, j * B : (j + 1) * B] = ndi.gaussian_filter(rng.standard_normal((B, B)), 2.0)
            bp = band(p)[i * B : (i + 1) * B, j * B : (j + 1) * B]
            h2 += p * 2.5 * scratch_rms / np.sqrt(np.mean(bp**2))
            target[i, j] = True
        i, j = divmod(int(pit), NB)
        yy, xx = np.mgrid[0:n, 0:n]
        h2 -= 390 * np.exp(-((yy - (i * B + B // 2)) ** 2 + (xx - (j * B + B // 2)) ** 2) / (2 * 8**2))
        near_pit = np.zeros((NB, NB), bool)
        near_pit[max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2] = True
        base["F2"] = h2
        for c, h in base.items():
            _, _, *flags = rules(band(h + afm_noise(rng)), band(h + afm_noise(rng)))
            for r, f in zip(NAMES, flags):
                if c == "F2":
                    background = ~target & ~near_pit
                    res["F2 background"][r].append(f[background].mean())
                    res["F2 spots"][r].append(f[target].mean())
                    res["F2 pit"][r].append(float(f[i, j]))
                else:
                    res[c][r].append(f.mean())

    print(
        f"{NB * NB} blocks of {B} px ({B * PX / 1000:.2f} µm); band σ {S1:.1f} to {S2:.1f} px; "
        f"median [10%; 90%] of 20 seeds"
    )
    for c, d in res.items():
        print(
            f"  {c}: "
            + "; ".join(
                f"{r} {np.median(v):.1%} [{np.percentile(v, 10):.1%}; {np.percentile(v, 90):.1%}]" for r, v in d.items()
            )
        )
    for r in NAMES:
        ok = (
            np.mean(np.array(res["F0"][r]) <= 0.01) >= 0.8
            and np.mean(np.array(res["F1"][r]) <= 0.01) >= 0.8
            and np.mean(np.array(res["F2 spots"][r]) >= 0.9) >= 0.8
        )
        print(f"  verdict {r}: " + ("passes" if ok else "fails"))

    # ---------------------------------------------------------------- real: brass AFM
    S = Path(sys.argv[1]) / "SEM_BSD_AFM"
    at = tifffile.imread(S / "afm_height_trace_processed.tif").astype(float) * 1000
    ar = tifffile.imread(S / "afm_height_retrace_processed.tif").astype(float) * 1000
    # Hann and no phase normalization: phase correlation without a window gave (0; 1.2) px, far from
    # the shift that maximizes r(trace, retrace) (about 3.6 px).
    hp = lambda a: (a - ndi.gaussian_filter(a, 20)) * window("hann", a.shape)
    sh, _, _ = phase_cross_correlation(hp(at), hp(ar), upsample_factor=20, normalization=None)
    ar = ndi.shift(ar, sh, order=1, mode="nearest")
    pit = ndi.binary_dilation(at < np.median(at) - 100, iterations=25)
    far = np.zeros((n, n), bool)
    far[25:-25, 25:-25] = True
    noise, rms, r1, r2, qt = rules(band(at), band(ar), noise_background=~pit & far)
    pb = block_rms(pit.astype(float)) > 0
    print(
        f"\n[brass] retrace → trace shift {np.round(sh, 2)} px; band noise {noise:.2f} nm (lower bound); "
        f"3 × noise = {3 * noise:.2f} nm; RMS of blocks outside the pit: median {np.median(rms[~pb]):.2f} nm, "
        f"p90 {np.percentile(rms[~pb], 90):.2f} nm; {pb.sum()} blocks touch the pit"
    )
    print(
        f"  outside the pit: R1 marks {r1[~pb].mean():.1%}; R2 marks {r2[~pb].mean():.1%} ({r2[~pb].sum()} blocks); "
        f"quartile {qt[~pb].mean():.1%}. Pit blocks marked: R1 {r1[pb].sum()}/{pb.sum()}, "
        f"R2 {r2[pb].sum()}/{pb.sum()}"
    )
    print(
        "  verdict on brass: "
        + (
            "R1 is dropped as standard (marks more than half of the field)"
            if r1[~pb].mean() > 0.5
            else "R1 can remain as standard"
        )
    )
