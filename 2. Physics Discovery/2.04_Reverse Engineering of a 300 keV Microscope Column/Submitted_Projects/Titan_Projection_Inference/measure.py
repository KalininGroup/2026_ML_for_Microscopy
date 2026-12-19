"""Extract image observables from the acquisitions of a run.

This is a pure analysis step: it reads only ``manifest.json`` and the ``.npy``
images written by ``acquire.py``. It never contacts the oracle and never reads
hidden truth, so the same code works on practice seeds and on the evaluation
server.

Per acquisition it measures

    beam position on the camera   intensity centroid (x right, y up)
    beam radius on the camera     second moment of the envelope
    grating period on the camera  lattice peaks of the cross-grating image
    grating direction             lattice vector direction, modulo 90 degrees
    magnification                 period / grating period on the specimen

The specimen is a cross grating of ``GRATING_PERIOD_M`` on the specimen, so a
period ``p`` on the camera corresponds to a magnification ``p / GRATING_PERIOD_M``.
The two lattice vectors are measured independently and their disagreement, the
second-order peak power and the number of visible periods are reported as
quality metrics.

Example:

    source activate.sh
    python measure.py --run outputs/run_L1_seed3 \\
        --output outputs/observables_L1_seed3.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

# Grating period on the specimen: the calibration replica has 2160 lines/mm.
# Same value as mlm3.column_oracle.oracle.GRATING_PERIOD_M (a test checks
# that the two constants stay in sync) and as examples/quickstart.py.
GRATING_PERIOD_M = 463e-9

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SCHEMA_VERSION = 1

# Analysis variants: threshold of the illuminated patch, high-pass width as a
# fraction of the patch and margin around it. The reported value is the median
# over the variants, the spread is the analysis uncertainty.
THRESHOLDS = (0.08, 0.12)
SIGMA_FRACTIONS = (0.16, 0.22, 0.30)
MARGINS = (4, 8)
PAD = 12                      # zero padding factor of the patch FFT
PERIOD_MAX_FRACTION = 1.0     # only periods shorter than this fraction of the patch
PAIR_ANGLE = (65.0, 115.0)    # accepted angle between the two lattice vectors
PAIR_RATIO = 1.25             # accepted ratio of the two lattice periods
N_PEAKS = 60                  # strongest local maxima considered by the pair search
BEAM_SIGMA_FLOOR_PX = 0.1     # floor of the centroid uncertainty (grating phase)
PERIOD_SIGMA_FLOOR_REL = 0.005
ANGLE_SIGMA_FLOOR_DEG = 0.2


# --------------------------------------------------------------------------- patch


def extract_patch(image: np.ndarray, threshold_rel: float = 0.12,
                  margin: int = 6) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    """Bounding box of the illuminated region plus a margin, as a sub-image."""
    peak = float(image.max())
    if not np.isfinite(peak) or peak <= 0:
        return None
    rows, cols = np.nonzero(image > threshold_rel * peak)
    if rows.size == 0:
        return None
    y0, y1 = int(rows.min()), int(rows.max())
    x0, x1 = int(cols.min()), int(cols.max())
    h, w = image.shape
    box = (max(0, y0 - margin), min(h, y1 + 1 + margin),
           max(0, x0 - margin), min(w, x1 + 1 + margin))
    patch = image[box[0]:box[1], box[2]:box[3]].astype(float)
    return patch, box


# --------------------------------------------------------------------------- beam


def beam_centroid(image: np.ndarray, pixel_size_m: float) -> dict[str, Any] | None:
    """Intensity centroid in camera coordinates, with its photon-noise error.

    The oracle bins with ``ix = floor((cam_x + half) / px)`` and
    ``iy = floor((half - cam_y) / px)``, so the centre of pixel ``i`` sits at
    ``(i + 0.5 - n/2) * px`` along +x and ``(n/2 - i - 0.5) * px`` along +y.
    """
    counts = float(image.sum())
    if counts <= 0:
        return None
    rows, cols = np.indices(image.shape, dtype=float)
    h, w = image.shape
    x = float((image * cols).sum() / counts)
    y = float((image * rows).sum() / counts)
    var_x = float((image * (cols - x) ** 2).sum()) / counts ** 2
    var_y = float((image * (rows - y) ** 2).sum()) / counts ** 2
    sigma_x = max(np.sqrt(var_x), BEAM_SIGMA_FLOOR_PX)
    sigma_y = max(np.sqrt(var_y), BEAM_SIGMA_FLOOR_PX)
    cam_x = (x + 0.5 - w / 2.0) * pixel_size_m
    cam_y = (h / 2.0 - y - 0.5) * pixel_size_m
    return {
        "beam_cam_m": [cam_x, cam_y],
        "beam_cam_sigma_m": [sigma_x * pixel_size_m, sigma_y * pixel_size_m],
        "beam_rms_m": float(np.sqrt(var_x + var_y) * pixel_size_m),
        "counts": counts,
    }


def envelope_radius(image: np.ndarray, pixel_size_m: float, period_px: float | None) -> float | None:
    """RMS radius of the illumination envelope, with the grating averaged out.

    The image is low-pass filtered with a width proportional to the grating
    period, which removes the periodic modulation, and the variance added by
    that filter is subtracted again.
    """
    counts = float(image.sum())
    if counts <= 0:
        return None
    smooth_px = max(2.0, 0.5 * (period_px or 6.0))
    smooth = gaussian_filter(image.astype(float), smooth_px)
    total = float(smooth.sum())
    if total <= 0:
        return None
    rows, cols = np.indices(image.shape, dtype=float)
    x = float((smooth * cols).sum() / total)
    y = float((smooth * rows).sum() / total)
    var_x = float((smooth * (cols - x) ** 2).sum()) / total - smooth_px ** 2
    var_y = float((smooth * (rows - y) ** 2).sum()) / total - smooth_px ** 2
    radius = np.sqrt(max(var_x, 0.0) + max(var_y, 0.0))
    return float(radius * pixel_size_m)


# -------------------------------------------------------------------------- lattice


def _vertex(a: float, b: float, c: float) -> float:
    denominator = a - 2.0 * b + c
    return 0.5 * (a - c) / denominator if denominator != 0 else 0.0


def _lattice_peaks(power: np.ndarray, center: int, rmin: float, rmax: float,
                   top: int = N_PEAKS) -> list[dict[str, float]]:
    """Strongest local maxima of the power spectrum, parabolically refined."""
    local = maximum_filter(power, size=3)
    rows, cols = np.nonzero((power == local) & (power > 0))
    peaks = []
    for j, i in zip(rows, cols):
        if j < 2 or i < 2 or j >= power.shape[0] - 2 or i >= power.shape[1] - 2:
            continue
        radius = float(np.hypot(j - center, i - center))
        if radius < rmin or radius > rmax:
            continue
        dj = _vertex(power[j - 1, i], power[j, i], power[j + 1, i])
        di = _vertex(power[j, i - 1], power[j, i], power[j, i + 1])
        peaks.append({
            "power": float(power[j, i]),
            "ky": float(j + dj - center),
            "kx": float(i + di - center),
        })
    peaks.sort(key=lambda p: -p["power"])
    return peaks[:top]


def lattice_pair(peaks: list[dict[str, float]], n: int, pixel_size_m: float,
                 rmin: float, rmax: float, power: np.ndarray,
                 center: int) -> dict[str, Any] | None:
    """Best orthogonal pair of lattice vectors, scored by peak power."""
    best = None
    for a in range(len(peaks)):
        for b in range(a + 1, len(peaks)):
            pa, pb = peaks[a], peaks[b]
            ka = np.array([pa["kx"], pa["ky"]])
            kb = np.array([pb["kx"], pb["ky"]])
            na, nb = float(np.linalg.norm(ka)), float(np.linalg.norm(kb))
            if na <= 0 or nb <= 0:
                continue
            angle = float(np.degrees(np.arccos(np.clip(abs(ka @ kb) / (na * nb), -1.0, 1.0))))
            if not (PAIR_ANGLE[0] <= angle <= PAIR_ANGLE[1]):
                continue
            if max(na, nb) / min(na, nb) > PAIR_RATIO:
                continue
            # second order (k1 + k2) confirms that both vectors belong to one lattice
            second = 0.0
            k2 = ka + kb
            if rmin <= float(np.hypot(*k2)) <= rmax:
                jj = int(round(center + k2[1]))
                ii = int(round(center + k2[0]))
                if 1 <= jj < power.shape[0] - 1 and 1 <= ii < power.shape[1] - 1:
                    second = float(power[jj - 1:jj + 2, ii - 1:ii + 2].max())
            score = pa["power"] + pb["power"] + 0.5 * second
            if best is None or score > best[0]:
                best = (score, pa, pb, angle, second)
    if best is None:
        return None
    _, pa, pb, angle, second = best
    period1 = n * pixel_size_m / float(np.hypot(pa["kx"], pa["ky"]))
    period2 = n * pixel_size_m / float(np.hypot(pb["kx"], pb["ky"]))
    angle1 = float(np.degrees(np.arctan2(-pa["ky"], pa["kx"])))
    angle2 = float(np.degrees(np.arctan2(-pb["ky"], pb["kx"])))
    angle2 += 90.0 * round((angle1 - angle2) / 90.0)      # same branch as angle1
    return {
        "period1_m": period1,
        "period2_m": period2,
        "angle1_deg": angle1,
        "angle2_deg": angle2,
        "angle_between_deg": angle,
        "second_order_ratio": second / max(pa["power"], pb["power"]),
        "n_peaks": len(peaks),
        # FFT-bin offsets of the two chosen peaks, kept for the local refinement
        "k1_bin": [pa["kx"], pa["ky"]],
        "k2_bin": [pb["kx"], pb["ky"]],
    }


def lattice_once(patch: np.ndarray, pixel_size_m: float, *, pad: int = PAD,
                 sigma_frac: float = 0.22,
                 period_max_fraction: float = PERIOD_MAX_FRACTION) -> dict[str, Any] | None:
    """Lattice of a single patch: high-pass, window, zero-padded FFT, pair search."""
    h, w = patch.shape
    if min(h, w) < 8:
        return None
    filtered = patch.astype(float) - gaussian_filter(
        patch.astype(float), max(1.0, sigma_frac * max(h, w)))
    filtered -= filtered.mean()
    n = int(max(h, w) * pad)
    window = np.outer(np.hanning(h), np.hanning(w))
    spectrum = np.fft.fftshift(
        np.abs(np.fft.fft2(filtered * window, s=(n, n))) ** 2)
    center = n // 2
    rmin = n / max(period_max_fraction * max(h, w), 1.0)
    rmax = min(n / 2 - 2, n / 2.2)          # stay above twice the pixel sampling
    if rmax <= rmin:
        return None
    peaks = _lattice_peaks(spectrum, center, rmin, rmax)
    if len(peaks) < 2:
        return None
    pair = lattice_pair(peaks, n, pixel_size_m, rmin, rmax, spectrum, center)
    if pair is None:
        return None
    period = 0.5 * (pair["period1_m"] + pair["period2_m"])
    pair["period_m"] = period
    pair["period_px"] = period / pixel_size_m
    pair["n_periods"] = min(h, w) * pixel_size_m / period
    pair["angle_deg"] = 0.5 * (pair["angle1_deg"] + pair["angle2_deg"])
    return pair


def canonical_angle(angle_deg: float) -> float:
    """Angle modulo 90 degrees in the window [-45, 45)."""
    return (angle_deg + 45.0) % 90.0 - 45.0


def unwrap_angle_about(angle: float, reference: float) -> float:
    """Put an angle on the 90-degree branch nearest to ``reference``."""
    return float(angle + 90.0 * round((reference - angle) / 90.0))


def unwrap_angles(angles: list[float]) -> list[float]:
    """Add multiples of 90 degrees so that every angle stays near the first one."""
    if not angles:
        return []
    reference = angles[0]
    return [unwrap_angle_about(a, reference) for a in angles]


def measure_lattice(image: np.ndarray, pixel_size_m: float, *,
                    ensemble: bool = True) -> dict[str, Any]:
    """Lattice of an image: median over the analysis variants plus its spread."""
    thresholds = THRESHOLDS if ensemble else (0.12,)
    sigmas = SIGMA_FRACTIONS if ensemble else (0.22,)
    margins = MARGINS if ensemble else (6,)
    periods, angles, variants, flags = [], [], 0, []
    for threshold in thresholds:
        for sigma_frac in sigmas:
            for margin in margins:
                extracted = extract_patch(image, threshold, margin)
                if extracted is None:
                    continue
                patch, _ = extracted
                result = lattice_once(patch, pixel_size_m, sigma_frac=sigma_frac)
                if result is None:
                    continue
                variants += 1
                periods.append(result["period_m"])
                angles.append(canonical_angle(result["angle_deg"]))
                if variants == 1:
                    first = result
    if variants == 0:
        return {"ok": False, "flags": ["no_lattice"], "n_variants": 0}
    period = float(np.median(periods))
    angle = float(np.median(angles))
    if len(periods) >= 3:
        period_sigma = 1.4826 * float(np.median(np.abs(np.array(periods) - period)))
        angle_sigma = 1.4826 * float(np.median(np.abs(np.array(angles) - angle)))
    else:
        # A single variant has no spread to report: fall back to the floors.
        period_sigma = angle_sigma = 0.0
    period_sigma = max(period_sigma, PERIOD_SIGMA_FLOOR_REL * period)
    angle_sigma = max(angle_sigma, ANGLE_SIGMA_FLOOR_DEG)

    quality = {
        "n_variants": variants,
        "period_spread_rel": float((max(periods) - min(periods)) / period) if periods else None,
        "angle_spread_deg": float(max(angles) - min(angles)) if angles else None,
        "period1_m": first["period1_m"],
        "period2_m": first["period2_m"],
        "angle_between_deg": first["angle_between_deg"],
        "second_order_ratio": first["second_order_ratio"],
        "n_peaks": first["n_peaks"],
        "n_periods": first["n_periods"],
        "period_px": period / pixel_size_m,
    }
    if quality["n_periods"] < 2.0:
        flags.append("few_periods")
    if quality["period_px"] < 3.0:
        flags.append("near_nyquist")
    if abs(quality["angle_between_deg"] - 90.0) > 8.0:
        flags.append("non_orthogonal")
    if quality["second_order_ratio"] < 0.05:
        flags.append("no_second_order")
    if quality["period_spread_rel"] > 0.02:
        flags.append("unstable")
    if variants < 3:
        flags.append("few_variants")
    return {
        "ok": True,
        "flags": flags,
        "period_m": period,
        "period_sigma_m": float(period_sigma),
        "magnification": period / GRATING_PERIOD_M,
        "magnification_sigma": float(period_sigma) / GRATING_PERIOD_M,
        "log_magnification": float(np.log(period / GRATING_PERIOD_M)),
        "angle_deg": angle,
        "angle_sigma_deg": float(angle_sigma),
        "quality": quality,
    }


# ---------------------------------------------------------------------------- shots


def measure_shot(record: dict, run_dir: Path, *, ensemble: bool = False) -> dict[str, Any]:
    """Observables of one acquisition record of a manifest."""
    shot = {
        "shot_id": record.get("shot_id"),
        "setting_id": record.get("setting_id"),
        "kind": record.get("kind"),
        "label": record.get("label"),
        "specimen": bool(record.get("specimen")),
        "ht_offset_V": record.get("ht_offset_V"),
        "exposure_s": record.get("exposure_s"),
        "binning": record.get("binning"),
        "pixel_size_m": record.get("pixel_size_m"),
        "commands": record.get("commands", {}),
        "flags": [],
        "ok": False,
    }
    path = run_dir / record.get("path", "")
    if not record.get("path") or not path.exists():
        shot["flags"].append("missing")
        return shot
    image = np.load(path).astype(float)
    pixel_size_m = float(record.get("pixel_size_m") or 0.0)
    if pixel_size_m <= 0:
        shot["flags"].append("no_pixel_size")
        return shot
    if not np.isfinite(image).all() or image.max() <= 0:
        shot["flags"].append("empty")
        return shot

    beam = beam_centroid(image, pixel_size_m)
    if beam is None:
        shot["flags"].append("empty")
        return shot
    shot.update(beam)

    if not shot["specimen"]:
        # Specimen out: only the beam itself is visible, so its RMS radius is
        # already the envelope radius.
        shot["beam_radius_m"] = shot.pop("beam_rms_m")
        shot["ok"] = True
        return shot

    lattice = measure_lattice(image, pixel_size_m, ensemble=ensemble)
    shot["flags"].extend(lattice.pop("flags"))
    shot.update({k: v for k, v in lattice.items() if k != "ok"})
    period_px = lattice["period_m"] / pixel_size_m if lattice.get("ok") else None
    radius = envelope_radius(image, pixel_size_m, period_px)
    if radius is not None:
        shot["beam_radius_m"] = radius
    shot.pop("beam_rms_m", None)      # contaminated by the grating modulation
    shot["ok"] = bool(lattice["ok"])
    return shot


def measure_run(run_dir: str | Path, *, ensemble: bool = False,
                quiet: bool = True) -> dict[str, Any]:
    """Measure every acquisition of a run and write the observables document."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    shots = []
    for record in manifest.get("images", []):
        shot = measure_shot(record, run_dir, ensemble=ensemble)
        shots.append(shot)
        if not quiet:
            state = "ok" if shot["ok"] else ",".join(shot["flags"]) or "failed"
            period = shot.get("period_m")
            detail = f", M={shot['magnification']:.1f}" if period else ""
            print(f"{shot['shot_id']}: {state}{detail}")

    # Angular continuity: keep every direction within 45 degrees of the first one.
    lattice_shots = [s for s in shots if s.get("period_m")]
    if lattice_shots:
        raw = [s["angle_deg"] for s in lattice_shots]
        unwrapped = unwrap_angles(raw)
        reference = unwrapped[0]
        for shot, angle in zip(lattice_shots, unwrapped):
            shot["angle_deg"] = angle
            shot["angle_reference_deg"] = angle - reference
            if abs(canonical_angle(angle)) > 40.0:
                shot["flags"].append("near_branch")

    flags: dict[str, int] = {}
    for shot in shots:
        for flag in shot["flags"]:
            flags[flag] = flags.get(flag, 0) + 1
    periods = [s["period_m"] for s in shots if s.get("period_m")]
    magnifications = [s["magnification"] for s in shots if s.get("magnification")]
    document = {
        "schema_version": SCHEMA_VERSION,
        "run": str(run_dir.resolve()),
        "plan_digest": manifest.get("plan_digest"),
        "level": manifest.get("level"),
        "seed": manifest.get("seed"),
        "backend": manifest.get("backend"),
        "extraction_mode": "ensemble_12" if ensemble else "fast_single",
        "extraction_variants": 12 if ensemble else 1,
        "grating_period_m": GRATING_PERIOD_M,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_shots": len(shots),
        "n_ok": sum(1 for s in shots if s["ok"]),
        "flags": flags,
        "period_range_m": [min(periods), max(periods)] if periods else None,
        "magnification_range": [min(magnifications), max(magnifications)] if magnifications else None,
        "shots": shots,
    }
    return document


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path, help="directory with manifest.json and images/")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ensemble", action="store_true",
                        help="median over 12 analysis variants (slower diagnostic mode)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    document = measure_run(args.run, ensemble=args.ensemble, quiet=args.quiet)
    output = args.output or OUTPUT_DIR / f"observables_{args.run.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    print(f"Shots: {document['n_ok']}/{document['n_shots']} with observables")
    if document["magnification_range"]:
        low, high = document["magnification_range"]
        print(f"Magnification range: {low:.1f} .. {high:.1f}")
    if document["flags"]:
        print(f"Flags: {document['flags']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
