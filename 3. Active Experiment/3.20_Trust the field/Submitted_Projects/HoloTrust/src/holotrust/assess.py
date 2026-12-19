"""Assess your own object/reference hologram pair: random-noise precision and frames forecast.

    python -m holotrust.assess OBJECT REFERENCE [--carrier Y X] [--radius 12]
                               [--tolerance 0.03] [--output results/assess]

Accepts TIFF/PNG (via Pillow) or .npy images. Reports the detector noise gain
read from the spectrum, the sideband SNR, the predicted uncertainty of the
starter's right-minus-left measurement from this one pair, and the number of
independent pairs forecast to reach the tolerance. Writes phase, phase-sd and
gradient-sd maps plus an overlay PNG. Nothing here needs ground truth.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm

from holo_challenge.core import reconstruct, measurement
from holo_challenge.public import dominant_carrier
from .noise import pair_budget


def load(path):
    path = Path(path)
    if path.suffix == ".npy":
        return np.load(path).astype(float)
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im, float)


def assess(obj, ref, *, carrier=None, radius=12, tolerance=0.03, n_boot=24, alpha=0.05):
    shift = max(0.0, -min(obj.min(), ref.min()))  # offset-corrected linear detectors
    obj, ref = obj + shift, ref + shift
    auto_carrier = carrier is None
    if auto_carrier:
        carrier, _ = dominant_carrier(ref)
    carrier = tuple(int(c) for c in carrier)
    try:
        rec = reconstruct(obj, ref, carrier=carrier, radius=radius)
        b = pair_budget(obj, ref, carrier=carrier, radius=radius, n_boot=n_boot)
    except ValueError as exc:
        report = {"carrier_bins": list(carrier), "aperture_radius_bins": radius, "status": "invalid_input",
                  "verdict": f"invalid input: {exc}", "pairs_forecast_for_tolerance": None}
        return report, None, None
    z = norm.ppf(1 - alpha / 2)
    need = int(np.ceil((z * b.sigma_measurement / tolerance) ** 2))
    if b.sideband_snr < 2.0 or b.wrap_fraction > 0.05:
        verdict = "invalid: fringes too weak in the object or reference for a reliable phase (more frames average to a biased value)"
        need = None
    elif need <= 1:
        verdict = ("predicted random-noise precision of this pair meets the limit; sequential checks "
                   "(>= 4 pairs) and reference validity are not yet established")
    else:
        verdict = f"noise-limited: about {need} independent pairs ({2 * need} frames) forecast for +/-{tolerance} rad (random noise only)"
    warnings = []
    if auto_carrier:
        warnings.append("carrier chosen as the strongest FFT peak (heuristic): inspect assessment.png spectrum panel")
    report = {
        "status": "ok",
        "carrier_bins": list(carrier),
        "aperture_radius_bins": radius,
        "warnings": warnings,
        "noise_gain_object": b.noise_gain_obj,
        "noise_gain_reference": b.noise_gain_ref,
        "sideband_snr": b.sideband_snr,
        "sideband_snr_object": b.sideband_snr_obj,
        "sideband_snr_reference": b.sideband_snr_ref,
        "measurement_rad": measurement(rec.phase),
        "measurement_sd_one_pair_rad": b.sigma_measurement,
        "wrap_fraction": b.wrap_fraction,
        "median_phase_sd_rad": float(np.median(b.phase_sd_map)),
        "median_gradient_sd_rad_per_px": float(np.median(b.grad_sd_map)),
        "pairs_forecast_for_tolerance": need,
        "verdict": verdict,
        "caveat": "Model-based random-noise precision only (approximately white local spectral noise). Reference bias, specimen drift and fixed-pattern noise need repeats (see decide.py) or an independent reference (see refcheck.py).",
    }
    return report, rec.phase, b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("object")
    ap.add_argument("reference")
    ap.add_argument("--carrier", nargs=2, type=int, default=None)
    ap.add_argument("--radius", type=int, default=12, help="aperture radius in FFT bins (default 12, as the starter uses for the 512x512 public pairs; the 128x128 synthetic scenes use 8)")
    ap.add_argument("--tolerance", type=float, default=0.03)
    ap.add_argument("--output", default="results/assess")
    a = ap.parse_args(argv)
    obj, ref = load(a.object), load(a.reference)
    report, phase, b = assess(obj, ref, carrier=a.carrier, radius=a.radius, tolerance=a.tolerance)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    if phase is None:
        (out / "assessment.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        return
    np.save(out / "phase_rad.npy", phase)
    np.save(out / "phase_sd_rad.npy", b.phase_sd_map)
    np.save(out / "gradient_sd_rad_per_px.npy", b.grad_sd_map)
    (out / "assessment.json").write_text(json.dumps(report, indent=2))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    gy, gx = np.gradient(phase)
    g = np.hypot(gx, gy)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), layout="constrained")
    cy, cx = report["carrier_bins"]
    spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(ref - ref.mean()))))
    ax[3].imshow(spec, cmap="magma")
    ax[3].add_patch(plt.Circle((ref.shape[1] // 2 + cx, ref.shape[0] // 2 + cy), a.radius, fill=False, color="cyan"))
    ax[3].set_title("Reference FFT + chosen aperture")
    ax[3].axis("off")
    for axis, arr, title, cmap in (
        (ax[0], phase, "Phase (rad)", "viridis"),
        (ax[1], b.phase_sd_map, "Predicted phase sd (rad)", "magma"),
        (ax[2], np.ma.masked_where(g < 3 * b.grad_sd_map, g), "|grad| > 3x noise RMS (heuristic mask)", "viridis"),
    ):
        im = axis.imshow(arr, cmap=cmap)
        axis.set_title(title)
        axis.axis("off")
        fig.colorbar(im, ax=axis, shrink=0.7)
    fig.suptitle(report["verdict"], fontsize=9)
    fig.savefig(out / "assessment.png", dpi=150)
    plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
