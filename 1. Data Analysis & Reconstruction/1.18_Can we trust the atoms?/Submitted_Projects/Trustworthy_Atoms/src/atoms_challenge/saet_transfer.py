"""Audit threshold transfer to real Re:MoS2 ADF-STEM projections."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.ndimage import gaussian_filter, maximum_filter

from .audit import stress_views
from .metrics import localization_metrics, match_coordinates, pooled
from .run import write_csv
from .smbfo_rescue import close_fraction, evaluate_crop, interior, spatial_score
from .wei_grouped import detector

PIXEL_NM = .03434


def reference_points(image):
    """Approximate prominent-column coordinates from the published processed image."""
    smooth = gaussian_filter(image, .8)
    contrast = smooth - gaussian_filter(smooth, 4.)
    cutoff = .18 * np.quantile(contrast, .995)
    peak = (contrast == maximum_filter(contrast, size=7)) & (contrast > cutoff)
    y, x = np.where(peak)
    return interior(np.column_stack((x, y)), image.shape)


def project_views(directory, cohort, checksums):
    arrays = []
    for stem, key in (("raw", "Data"), ("prep", "NewDset2")):
        name = f"{stem}{cohort}.mat"
        path = Path(directory) / name
        if sha256(path.read_bytes()).hexdigest() != checksums[name]:
            raise ValueError(f"Unexpected checksum: {name}")
        arrays.append(loadmat(path, variable_names=[key])[key])
    raw, prepared = arrays
    if prepared.shape != (510, 510, 13) or raw.shape != (512, 512, 14):
        raise ValueError("Unexpected projection dimensions.")
    for frame in range(13):
        image = raw[1:-1, 1:-1, frame]
        reference = prepared[:, :, frame]
        aligned = [gaussian_filter(view, 1.2)[40:-40, 40:-40].ravel()
                   for view in (image, reference)]
        if np.corrcoef(*aligned)[0, 1] < .9:
            raise ValueError(f"Raw and processed views do not align for frame {frame}.")
        image, reference = image[135:375, 135:375], reference[135:375, 135:375]
        points = reference_points(reference)
        if not len(points):
            raise ValueError("Empty processed-image reference.")
        yield frame, image, points


def agreement_fraction(primary, comparison, pixel_nm):
    """Fraction of the two readouts' combined detections that agree spatially."""
    if not len(primary) or not len(comparison):
        return 0.0
    pairs, _ = match_coordinates(primary, comparison, tolerance=.04 / pixel_nm)
    return 2 * len(pairs) / (len(primary) + len(comparison))


def row_offset_fraction(image):
    """Measure common-mode row jumps relative to all vertical differences."""
    jumps = np.diff(np.asarray(image, dtype=float), axis=0)
    if not jumps.size:
        return 0.0
    energy = np.mean(jumps**2)
    if energy == 0:
        return 0.0
    return float(np.mean(np.median(jumps, axis=1)**2) / energy)


def gradient_energy_fraction(image):
    """Measure pixel-scale intensity variation relative to global variation."""
    image = np.asarray(image, dtype=float)
    variance = np.var(image)
    if variance == 0:
        return 0.0
    return float(sum(np.mean(np.diff(image, axis=axis)**2) for axis in (0, 1)
                     if image.shape[axis] > 1) / variance)


def supported_blur_readout(gradient_energy, occupancy, agreement):
    """Allow smooth images when the two readouts support a near-full lattice."""
    return gradient_energy >= .25 or (occupancy >= .90 and agreement >= .97)


def dense_blur_readout(gradient_energy, occupancy, agreement):
    """Allow slightly lower agreement when the lattice is more fully occupied."""
    return (supported_blur_readout(gradient_energy, occupancy, agreement)
            or (occupancy >= .92 and agreement >= .95))


def audit_views(views, stress):
    for frame, image, reference in views:
        variants = stress_views(image, seed=118 + frame) if stress else [("original", image)]
        for condition, view in variants:
            yield frame, condition, view, reference


def run(views, previous, correction, output, *, agreement_gate=False, stress=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for frame, condition, image, reference in audit_views(views, stress):
        row_offset = row_offset_fraction(image) if agreement_gate else None
        gradient_energy = gradient_energy_fraction(image) if agreement_gate else None
        _, points, _, score, _, occupancy, crowding, rescued = evaluate_crop(image, PIXEL_NM, previous)
        score = spatial_score(score, crowding, rescued, previous)
        options = [("v6", points, score, occupancy, crowding, None)]
        if correction:
            points = interior(detector(image, PIXEL_NM, correction["detector"]), image.shape)
            area = np.prod(np.asarray(image.shape) - 8) * PIXEL_NM**2
            expected = 2 * area / (np.sqrt(3) * correction["repeat_nm"]**2)
            occupancy = len(points) / expected
            crowding = close_fraction(points, PIXEL_NM, previous["minimum_spacing_nm"])
            accepted = occupancy <= previous["maximum_occupancy"] and crowding <= previous["maximum_base_close_fraction"]
            options.append(("hexagonal", points, occupancy if accepted else 0., occupancy, crowding, None))
            if agreement_gate:
                fine = interior(detector(image, PIXEL_NM, correction["detector"],
                                         euclidean_candidates=True), image.shape)
                _, spacing, contrast, background = correction["detector"]
                coarse = interior(detector(image, PIXEL_NM, (.04, spacing, contrast, background),
                                           euclidean_candidates=True), image.shape)
                agreement = agreement_fraction(coarse, fine, PIXEL_NM)
                occupancy = len(coarse) / expected
                crowding = close_fraction(coarse, PIXEL_NM, previous["minimum_spacing_nm"])
                accepted = (occupancy <= previous["maximum_occupancy"]
                            and crowding <= previous["maximum_base_close_fraction"])
                options.append(("geometry_occupancy", coarse, occupancy if accepted else 0.,
                                occupancy, crowding, agreement))
                agreement_ok = accepted and agreement >= .80
                options.append(("geometry_agreement", coarse, occupancy if agreement_ok else 0.,
                                occupancy, crowding, agreement))
                row_ok = agreement_ok and row_offset <= .50
                options.append(("geometry_row_guard", coarse, occupancy if row_ok else 0.,
                                occupancy, crowding, agreement))
                options.append(("geometry_blur_guard", coarse,
                                occupancy if row_ok and gradient_energy >= .25 else 0.,
                                occupancy, crowding, agreement))
                supported = supported_blur_readout(gradient_energy, occupancy, agreement)
                options.append(("geometry_supported_blur", coarse,
                                occupancy if row_ok and supported else 0.,
                                occupancy, crowding, agreement))
                dense = dense_blur_readout(gradient_energy, occupancy, agreement)
                options.append(("geometry_dense_blur", coarse,
                                occupancy if row_ok and dense else 0.,
                                occupancy, crowding, agreement))
        for method, points, score, occupancy, crowding, agreement in options:
            records.append({
                "projection": frame, "method": method,
                **({"condition": condition} if stress else {}), "score": score,
                "accepted": score >= previous["minimum_occupancy"],
                "occupancy": occupancy, "close_fraction": crowding,
                **({"scale_agreement": agreement, "row_offset_fraction": row_offset,
                    "gradient_energy_fraction": gradient_energy} if agreement_gate else {}),
                **localization_metrics(points, reference, pixel_size_nm=PIXEL_NM),
            })
    summary = []
    for method in dict.fromkeys(row["method"] for row in records):
        rows = [row for row in records if row["method"] == method]
        summary.append({
            "method": method,
            "successful": sum(row["f1"] >= .8 for row in rows),
            "failed": sum(row["f1"] < .8 for row in rows),
            "accepted_success": sum(row["accepted"] and row["f1"] >= .8 for row in rows),
            "accepted_failure": sum(row["accepted"] and row["f1"] < .8 for row in rows),
            **pooled(rows),
        })
    write_csv(output / "frames.csv", records)
    write_csv(output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", required=True)
    parser.add_argument("--cohort", type=int, choices=(1, 2), required=True)
    parser.add_argument("--correction", type=Path)
    parser.add_argument("--out", required=True)
    parser.add_argument("--agreement-gate", action="store_true")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    checksums = {name: digest for digest, name in
                 (line.split() for line in Path("results/saet-source.sha256").read_text().splitlines())}
    previous = json.loads(Path("results/confidence-v6-spacing.json").read_text())
    correction = json.loads(args.correction.read_text()) if args.correction else None
    if args.agreement_gate and correction is None:
        parser.error("--agreement-gate requires --correction")
    run(project_views(args.source_dir, args.cohort, checksums), previous, correction, args.out,
        agreement_gate=args.agreement_gate, stress=args.stress)


if __name__ == "__main__":
    main()
