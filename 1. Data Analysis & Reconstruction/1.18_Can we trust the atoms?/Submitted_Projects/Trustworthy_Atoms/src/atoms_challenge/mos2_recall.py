"""Evaluate geometry-aware peak finding against separately published MoS2 labels."""

import argparse
from hashlib import md5
import io
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .baseline import predict
from .metrics import localization_metrics, match_coordinates, pooled
from .run import write_csv
from .saet_transfer import PIXEL_NM, project_views
from .smbfo_rescue import interior
from .wei_grouped import detector

PREVIOUS = (.028, .16, .18, True)
REVISED = (.04, .16, .18, True)
EXPERIMENTS = ("036", "040", "041")
ARCHIVE_GROUPS = {
    "caa7634e5b533a7caf2d312e6fea5eaf": EXPERIMENTS,
    "f36c6939959546df2d57ba96e5078b33": None,
}


def convert_coordinates(records, source_scale, image_scale):
    points = np.asarray(records, dtype=float).reshape(-1, 3)
    if not np.isfinite(points).all() or source_scale <= 0 or image_scale <= 0:
        raise ValueError("Invalid annotation coordinates or pixel calibration.")
    return points[:, [1, 0]] * (source_scale / image_scale)


def external_views(path):
    digest = md5(Path(path).read_bytes()).hexdigest()
    if digest not in ARCHIVE_GROUPS:
        raise ValueError("External archive differs from the published release.")
    with ZipFile(path) as archive:
        groups = ARCHIVE_GROUPS[digest]
        if groups is None:
            prefix_by_group = {match[2]: match[1] for name in archive.namelist()
                               if (match := re.fullmatch(r"(Exports AE EELS/Exp-(\d+))-ADF-stack.ndata1", name))}
            if not prefix_by_group or set(prefix_by_group) & set(EXPERIMENTS):
                raise ValueError("Held-out archive has no groups or overlaps the development group IDs.")
        else:
            prefix_by_group = {group: f"exports/Exp-{group}" for group in groups}
        for group, prefix in sorted(prefix_by_group.items()):
            with ZipFile(io.BytesIO(archive.read(f"{prefix}-ADF-stack.ndata1"))) as adf:
                images = np.load(io.BytesIO(adf.read("data.npy")), allow_pickle=False)
                image_meta = json.loads(adf.read("metadata.json"))
            with ZipFile(io.BytesIO(archive.read(f"{prefix}-Label-stack.ndata1"))) as labels:
                label_meta = json.loads(labels.read("metadata.json"))
            image_scale, source_scale = (m["spatial_calibrations"][-2:] for m in (image_meta, label_meta))
            for axes in (image_scale, source_scale):
                if axes[0] != axes[1] or axes[0]["units"] != "nm":
                    raise ValueError("Unexpected spatial calibration.")
            if image_scale[0]["offset"] != source_scale[0]["offset"]:
                raise ValueError("Image and label origins differ.")
            labelled = label_meta["metadata"]
            if set(labelled) != set(image_meta["metadata"]) or any(int(i) >= len(images) for i in labelled):
                raise ValueError("Image and label frame indices differ.")
            for key in sorted(labelled, key=int):
                frame = int(key)
                image = images[frame]
                classes = labelled[key]["All coordinates"]
                points = convert_coordinates([point for coordinates in classes.values() for point in coordinates],
                                             source_scale[0]["scale"], image_scale[0]["scale"])
                yield f"Exp-{group}-{frame}", image, interior(points, image.shape), image_scale[0]["scale"]


def supported_additions(anchors, candidates, pixel_nm):
    """Return observed peaks bracketed by at least three established columns."""
    if len(anchors) < 3 or not len(candidates):
        return np.empty((0, 2))
    tree = cKDTree(anchors)
    nearest = tree.query(candidates)[0] * pixel_nm
    neighbors = tree.query_ball_point(candidates, .24 / pixel_nm)
    added = []
    for point, distance, indices in zip(candidates, nearest, neighbors, strict=True):
        if distance < .145 or len(indices) < 3:
            continue
        arms = anchors[indices] - point
        angles = np.sort(np.arctan2(arms[:, 1], arms[:, 0]))
        if np.max(np.diff(np.r_[angles, angles[0] + 2 * np.pi])) <= np.deg2rad(165):
            added.append(point)
    return np.asarray(added, dtype=float).reshape(-1, 2)


def weak_peak_repair(anchors, candidates, corroborated, shape, pixel_nm):
    """Keep finer peaks near the border after independent scale corroboration."""
    if len(anchors) < 2 or not len(candidates):
        return np.empty((0, 2))
    nearby = cKDTree(anchors)
    pairs, _ = match_coordinates(candidates, corroborated, tolerance=1.5)
    candidates = candidates[pairs[:, 0]]
    distances = nearby.query(candidates)[0] * pixel_nm
    additions = []
    for point, distance in zip(candidates, distances, strict=True):
        edge = np.min(np.r_[point - 4, np.asarray(shape[::-1]) - 4 - point])
        if distance < .145 or edge * pixel_nm >= .10:
            continue
        arms = anchors[nearby.query_ball_point(point, .21 / pixel_nm)] - point
        if len(arms) == 2 and np.dot(*arms) < 0:
            additions.append(point)
    return interior(np.asarray(additions).reshape(-1, 2), shape)


def quadratic_peak(image, point):
    """Refine a peak only when the local fit has a nearby interior maximum."""
    x, y = np.rint(point).astype(int)
    patch = image[y - 1:y + 2, x - 1:x + 2]
    gx = (patch[1, 2] - patch[1, 0]) / 2
    gy = (patch[2, 1] - patch[0, 1]) / 2
    cross = (patch[2, 2] - patch[0, 2] - patch[2, 0] + patch[0, 0]) / 4
    hessian = np.array([
        [patch[1, 0] + patch[1, 2] - 2 * patch[1, 1], cross],
        [cross, patch[0, 1] + patch[2, 1] - 2 * patch[1, 1]],
    ])
    if np.max(np.linalg.eigvalsh(hessian)) >= 0:
        return point
    offset = np.linalg.solve(hessian, [-gx, -gy])
    return np.array([x, y]) + offset if np.max(np.abs(offset)) <= 1 else point


def interior_weak_peaks(image, anchors, pixel_nm, *, threshold=.28):
    """Search inside the exclusion footprint, then require local lattice support."""
    data = np.asarray(image, dtype=float)
    residual = data - gaussian_filter(data, .208 / pixel_nm)
    readouts = [
        predict(residual, sigma / pixel_nm, min_distance=2, threshold=threshold, candidate_radius=1)
        for sigma in (.016, .023)
    ]
    first, second = [interior(readout["xy"], image.shape) for readout in readouts]
    pairs, _ = match_coordinates(first, second, tolerance=1.)
    provisional = supported_additions(anchors, second[pairs[:, 1]], pixel_nm)
    located = [quadratic_peak(readouts[1]["processed"], point) for point in provisional]
    # Matching two weak readouts can still yield nearby duplicate proposals.
    kept = []
    for point in located:
        if np.all(np.linalg.norm(np.vstack((anchors, np.asarray(kept).reshape(-1, 2))) - point, axis=1) * pixel_nm >= .145):
            kept.append(point)
    return interior(np.asarray(kept, dtype=float).reshape(-1, 2), image.shape)


def screen_interior_peaks(image, anchors, candidates, pixel_nm, *, strict=False, balanced=False, strong_contrast=False, compact_shell=False, isolated_peak=False, narrow_peak=False, uniform_ring=False, inner_ring=False, outer_ring=False, wide_ring=False, weak_outer=False, tight_neighbor=False, short_ring=False, ring_decay=False, dual_ring=False, weak_inner=False, narrow_core=False):
    """Check added peaks for local contrast and a balanced three-column shell."""
    if len(anchors) < 3 or not len(candidates):
        return np.empty((0, 2))
    smoothed = gaussian_filter(np.asarray(image, dtype=float), .023 / pixel_nm)
    angles = np.arange(12) * np.pi / 6
    ring_directions = np.column_stack((np.cos(angles), np.sin(angles)))

    def contrasts(points, radius=.065):
        center = map_coordinates(smoothed, points[:, ::-1].T, order=1, mode="nearest")
        samples = (points[:, None] + ring_directions * (radius / pixel_nm))[..., ::-1].reshape(-1, 2)
        values = map_coordinates(smoothed, samples.T, order=1, mode="nearest").reshape(-1, 12)
        return center, values

    center, around = contrasts(anchors)
    normalizer = np.median(center - around.mean(axis=1))
    if normalizer <= 0:
        return np.empty((0, 2))
    center, around = contrasts(candidates)
    inner_quartile = np.quantile(around, .75, axis=1)
    contrast = (center - inner_quartile) / normalizer
    distances, neighbors = cKDTree(anchors).query(candidates, k=3)
    distances *= pixel_nm
    arms = anchors[neighbors] - candidates[:, None]
    directions = np.sort(np.arctan2(arms[..., 1], arms[..., 0]), axis=1)
    gaps = np.diff(np.column_stack((directions, directions[:, 0] + 2 * np.pi)), axis=1)
    accepted = ((contrast >= .30) & (distances.std(axis=1) <= .015)
                & (distances[:, -1] <= .19) & (gaps.max(axis=1) <= np.deg2rad(135)))
    weak_inner |= narrow_core
    dual_ring |= weak_inner
    ring_decay |= dual_ring
    short_ring |= ring_decay
    tight_neighbor |= short_ring
    weak_outer |= tight_neighbor
    wide_ring |= weak_outer
    outer_ring |= wide_ring
    inner_ring |= outer_ring
    uniform_ring |= inner_ring
    narrow_peak |= uniform_ring
    isolated_peak |= narrow_peak
    compact_shell |= isolated_peak
    strong_contrast |= compact_shell
    if strict or balanced or strong_contrast:
        reference, surround = contrasts(anchors, .09)
        outer_scale = np.median(reference - surround.mean(axis=1))
        if outer_scale <= 0:
            return np.empty((0, 2))
        center, surround = contrasts(candidates, .09)
        outer_quartile = np.quantile(surround, .75, axis=1)
        outer = (center - outer_quartile) / outer_scale
        outer_spread = (outer_quartile - surround.mean(axis=1)) / outer_scale
        shell = (outer >= .10) & (distances[:, 0] >= .15)
        angular = gaps.max(axis=1) <= np.deg2rad(130)
        alternate = np.zeros(len(candidates), dtype=bool)
        if balanced or strong_contrast:
            reference, surround = contrasts(anchors, .115)
            wide_scale = np.median(reference - surround.mean(axis=1))
            if wide_scale > 0:
                center, surround = contrasts(candidates, .115)
                wide_quartile = np.quantile(surround, .75, axis=1)
                wide = (center - wide_quartile) / wide_scale
                even_shell = distances.std(axis=1) <= .009
                angular |= (wide >= .05) & even_shell
                if strong_contrast:
                    # Strong signal on all rings can support a slightly distorted shell.
                    alternate = ((contrast >= .50) & (outer >= .28)
                                 & (wide >= .05) & (distances[:, 0] >= .147))
                if compact_shell:
                    # Even neighbor spacing supports a peak whose wide ring is nearly flat.
                    alternate |= even_shell & (outer >= .20) & (wide >= 0)
                if isolated_peak and .023 >= pixel_nm:
                    # Additional separation from anchors limits overlap with their peaks.
                    alternate |= even_shell & shell & (distances[:, 0] >= .16) & (wide >= -.05)
                if narrow_peak and pixel_nm <= .023:
                    reference, surround = contrasts(anchors, .045)
                    narrow_scale = np.median(reference - surround.mean(axis=1))
                    if narrow_scale > 0:
                        center, surround = contrasts(candidates, .045)
                        narrow = (center - np.quantile(surround, .75, axis=1)) / narrow_scale
                        alternate |= ((narrow >= .46) & (wide >= -.05)
                                      & (distances[:, 0] >= .155) & (distances.std(axis=1) <= .011))
                        if short_ring:
                            short_spread = (np.quantile(surround, .75, axis=1)
                                            - surround.mean(axis=1)) / narrow_scale
                            alternate |= (gaps.max(axis=1) >= 2.34) & (short_spread <= .175)
                            if narrow_core:
                                alternate |= (narrow >= .475) & (contrast +
                                    (inner_quartile - around.mean(axis=1)) / normalizer <= .475)
                            if dual_ring:
                                alternate |= (short_spread <= .075) & (outer_spread <= .125)
                        if uniform_ring:
                            ring_spread = (np.quantile(surround, .75, axis=1)
                                           - surround.mean(axis=1)) / narrow_scale
                            alternate |= ((ring_spread <= .09) & (outer >= .20) & (wide >= -.10)
                                          & (distances[:, 0] >= .145) & (distances.std(axis=1) <= .014))
                            alternate |= ((ring_spread <= .14) & (outer >= .10)
                                          & (distances[:, 0] >= .155) & (distances.std(axis=1) <= .010))
                if inner_ring and pixel_nm <= .023:
                    inner_spread = (inner_quartile - around.mean(axis=1)) / normalizer
                    alternate |= ((contrast >= .40) & (inner_spread <= .08)
                                  & (distances[:, 0] >= .15) & (wide >= -.10))
                if outer_ring and pixel_nm <= .023:
                    alternate |= ((outer >= .15) & (outer_spread <= .08) & (wide >= 0)
                                  & (distances[:, 0] >= .145) & (distances[:, -1] <= .186))
                if weak_outer and pixel_nm <= .023:
                    inner_spread = (inner_quartile - around.mean(axis=1)) / normalizer
                    alternate |= (outer <= .175) & (inner_spread >= .025)
                if wide_ring and pixel_nm <= .023:
                    wide_spread = (wide_quartile - surround.mean(axis=1)) / wide_scale
                    alternate |= ((wide >= 0) & (wide_spread <= .15)
                                  & (distances[:, 0] >= .16) & (outer_spread <= .12))
                if tight_neighbor and pixel_nm <= .023:
                    alternate |= (distances[:, -1] <= .184) & (gaps.max(axis=1) <= 2.30)
        if ring_decay and pixel_nm <= .023:
            inner_mean = (inner_quartile - around.mean(axis=1)) / normalizer + contrast
            outer_mean = outer + outer_spread
            alternate |= (inner_mean >= .525) & (outer_mean <= .45)
        if weak_inner and pixel_nm <= .023:
            alternate |= (contrast <= .35) & (distances[:, 0] >= .158)
        accepted &= (shell & angular) | alternate
    return candidates[accepted]


def stage_losses(reference, generated, interior_candidates, final, tolerance=2.0):
    """Attribute final misses by candidate availability, before one-to-one assignment."""
    pairs, _ = match_coordinates(final, reference, tolerance)
    missed = np.ones(len(reference), dtype=bool)
    missed[pairs[:, 1]] = False
    points = reference[missed]

    def nearby(candidates):
        if not len(candidates):
            return np.zeros(len(points), dtype=bool)
        return cKDTree(candidates).query(points)[0] <= tolerance

    raw = nearby(generated)
    pool = nearby(interior_candidates)
    retained = nearby(final)
    return {
        "references": len(reference),
        "matched": len(pairs),
        "no_generated_candidate": int(np.count_nonzero(~(raw | pool | retained))),
        "preselection_loss": int(np.count_nonzero(raw & ~pool & ~retained)),
        "final_screen_loss": int(np.count_nonzero(pool & ~retained)),
        "assignment_collision": int(np.count_nonzero(retained)),
    }


def generation_diagnostics(image, pixel_nm, truth, generated, pool, final):
    """Probe missing sites with a fixed nested ladder of local maximum screens."""
    pairs, _ = match_coordinates(final, truth)
    missing = np.ones(len(truth), dtype=bool)
    missing[pairs[:, 1]] = False

    def covered(candidates, radius=2):
        return cKDTree(candidates).query(truth)[0] <= radius

    missing &= ~(covered(generated) | covered(pool) | covered(final))
    residual = image - gaussian_filter(image, .208 / pixel_nm)
    readouts = [
        interior(predict(residual, .023 / pixel_nm, min_distance=spacing,
                         threshold=threshold, candidate_radius=1)["xy"], image.shape)
        for spacing, threshold in ((2, .28), (2, .12), (1, .12), (1, 0.))
    ]
    baseline, contrast, separation, minimum = [covered(points) for points in readouts]
    return {
        "single_scale_standard": int(np.count_nonzero(missing & baseline)),
        "lower_contrast_only": int(np.count_nonzero(missing & ~baseline & contrast)),
        "remove_separation": int(np.count_nonzero(missing & ~(baseline | contrast) & separation)),
        "near_zero_contrast": int(np.count_nonzero(missing & ~(baseline | contrast | separation) & minimum)),
        "distance_2_to_4_px": int(np.count_nonzero(missing & ~(baseline | contrast | separation | minimum)
                                                  & covered(readouts[-1], 4))),
        "no_peak_within_4_px": int(np.count_nonzero(missing & ~(baseline | contrast | separation | minimum)
                                                  & ~covered(readouts[-1], 4))),
    }


def run(views, output, *, anchor=False, weak_repair=False, interior_repair=False, screen_interior=False, strict_screen=False, balanced_screen=False, contrast_screen=False, shell_screen=False, isolated_screen=False, narrow_screen=False, uniform_ring_screen=False, inner_ring_screen=False, outer_ring_screen=False, wide_ring_screen=False, weak_outer_screen=False, tight_neighbor_screen=False, short_ring_screen=False, ring_decay_screen=False, dual_ring_screen=False, weak_inner_screen=False, narrow_core_screen=False, stage_audit=False, relaxed_generator=False):
    narrow_core_screen = narrow_core_screen or relaxed_generator
    weak_inner_screen = weak_inner_screen or narrow_core_screen or stage_audit
    dual_ring_screen = dual_ring_screen or weak_inner_screen
    ring_decay_screen = ring_decay_screen or dual_ring_screen
    short_ring_screen = short_ring_screen or ring_decay_screen
    tight_neighbor_screen = tight_neighbor_screen or short_ring_screen
    weak_outer_screen = weak_outer_screen or tight_neighbor_screen
    wide_ring_screen = wide_ring_screen or weak_outer_screen
    outer_ring_screen = outer_ring_screen or wide_ring_screen
    inner_ring_screen = inner_ring_screen or outer_ring_screen
    uniform_ring_screen = uniform_ring_screen or inner_ring_screen
    narrow_screen = narrow_screen or uniform_ring_screen
    isolated_screen = isolated_screen or narrow_screen
    shell_screen = shell_screen or isolated_screen
    contrast_screen = contrast_screen or shell_screen
    balanced_screen = balanced_screen or contrast_screen
    strict_screen = strict_screen or balanced_screen
    screen_interior = screen_interior or strict_screen
    interior_repair = interior_repair or screen_interior
    weak_repair = weak_repair or interior_repair
    anchor = anchor or weak_repair
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    records, stages = [], []
    for identity, image, truth, pixel_nm in views:
        old = detector(image, pixel_nm, PREVIOUS)
        fine = detector(image, pixel_nm, PREVIOUS, euclidean_candidates=True)
        coarse = detector(image, pixel_nm, REVISED, euclidean_candidates=True)
        fine, coarse = (interior(points, image.shape) for points in (fine, coarse))
        pairs, _ = match_coordinates(fine, coarse, tolerance=1.)
        agree = (fine[pairs[:, 0]] + coarse[pairs[:, 1]]) / 2
        methods = [("hexagonal", old), ("geometry", coarse), ("consensus", agree)]
        if anchor:
            retained = coarse[pairs[:, 1]]
            methods.append(("coarse_anchor", retained))
            weak = [
                interior(detector(image, pixel_nm, (sigma, .16, .18, True),
                                  euclidean_candidates=True), image.shape)
                for sigma in (.022, .034)
            ]
            pairs, _ = match_coordinates(*weak, tolerance=.75)
            candidates = weak[1][pairs[:, 1]]
            added = supported_additions(retained, candidates, pixel_nm)
            repaired = np.vstack((retained, added))
            methods.append(("local_repair", repaired))
            if weak_repair:
                fine_candidates = interior(detector(image, pixel_nm, (.012, .16, .18, True),
                                                    euclidean_candidates=True), image.shape)
                extra = weak_peak_repair(repaired, fine_candidates, weak[0], image.shape, pixel_nm)
                edge_points = np.vstack((repaired, extra))
                methods.append(("weak_repair", edge_points))
                if interior_repair:
                    recovered = interior_weak_peaks(image, edge_points, pixel_nm)
                    methods.append(("interior_repair", np.vstack((edge_points, recovered))))
                    if screen_interior:
                        kept = screen_interior_peaks(image, edge_points, recovered, pixel_nm)
                        methods.append(("screened_repair", np.vstack((edge_points, kept))))
                        if strict_screen:
                            strict = screen_interior_peaks(image, edge_points, recovered, pixel_nm, strict=True)
                            methods.append(("strict_repair", np.vstack((edge_points, strict))))
                            variants = (
                                (balanced_screen, "balanced_repair", {"balanced": True}),
                                (contrast_screen, "contrast_repair", {"strong_contrast": True}),
                                (shell_screen, "shell_repair", {"compact_shell": True}),
                                (isolated_screen, "isolated_repair", {"isolated_peak": True}),
                                (narrow_screen, "narrow_repair", {"narrow_peak": True}),
                                (uniform_ring_screen, "uniform_ring_repair", {"uniform_ring": True}),
                                (inner_ring_screen, "inner_ring_repair", {"inner_ring": True}),
                                (outer_ring_screen, "outer_ring_repair", {"outer_ring": True}),
                                (wide_ring_screen, "wide_ring_repair", {"wide_ring": True}),
                                (weak_outer_screen, "weak_outer_repair", {"weak_outer": True}),
                                (tight_neighbor_screen, "tight_neighbor_repair", {"tight_neighbor": True}),
                                (short_ring_screen, "short_ring_repair", {"short_ring": True}),
                                (ring_decay_screen, "ring_decay_repair", {"ring_decay": True}),
                                (dual_ring_screen, "dual_ring_repair", {"dual_ring": True}),
                                (weak_inner_screen, "weak_inner_repair", {"weak_inner": True}),
                                (narrow_core_screen, "narrow_core_repair", {"narrow_core": True}),
                            )
                            for enabled, method, options in variants:
                                if not enabled:
                                    break
                                recovered_peaks = screen_interior_peaks(
                                    image, edge_points, recovered, pixel_nm, **options)
                                methods.append((method, np.vstack((edge_points, recovered_peaks))))
        if relaxed_generator:
            final = dict(methods)["narrow_core_repair"]
            added = interior_weak_peaks(image, final, pixel_nm, threshold=.12)
            kept = screen_interior_peaks(image, final, added, pixel_nm, strict=True)
            methods.append(("relaxed_generator", np.vstack((final, kept))))
        if stage_audit:
            generated = np.vstack((interior(old, image.shape), fine, coarse, *weak, fine_candidates))
            pool = np.vstack((edge_points, recovered))
            final = dict(methods)["weak_inner_repair"]
            stages.append({"image_id": identity, **stage_losses(truth, generated, pool, final),
                           **generation_diagnostics(image, pixel_nm, truth, generated, pool, final)})
        for name, points in methods:
            records.append({
                "image_id": identity, "method": name,
                **localization_metrics(interior(points, image.shape), truth, pixel_size_nm=pixel_nm),
            })
    write_csv(output / "frames.csv", records)
    if stage_audit:
        write_csv(output / "stage_losses.csv", stages)
    write_csv(output / "summary.csv", [
        {"method": method, **pooled([row for row in records if row["method"] == method])}
        for method in dict.fromkeys(row["method"] for row in records)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive")
    source.add_argument("--saet-dir")
    parser.add_argument("--saet-cohort", type=int, choices=(1, 2), default=2)
    parser.add_argument("--out", required=True)
    parser.add_argument("--anchor", action="store_true")
    parser.add_argument("--weak-repair", action="store_true")
    parser.add_argument("--interior-repair", action="store_true")
    parser.add_argument("--screen-interior", action="store_true")
    parser.add_argument("--strict-screen", action="store_true")
    parser.add_argument("--balanced-screen", action="store_true")
    parser.add_argument("--contrast-screen", action="store_true")
    parser.add_argument("--shell-screen", action="store_true")
    parser.add_argument("--isolated-screen", action="store_true")
    parser.add_argument("--narrow-screen", action="store_true")
    parser.add_argument("--uniform-ring-screen", action="store_true")
    parser.add_argument("--inner-ring-screen", action="store_true")
    parser.add_argument("--outer-ring-screen", action="store_true")
    parser.add_argument("--wide-ring-screen", action="store_true")
    parser.add_argument("--weak-outer-screen", action="store_true")
    parser.add_argument("--tight-neighbor-screen", action="store_true")
    parser.add_argument("--short-ring-screen", action="store_true")
    parser.add_argument("--ring-decay-screen", action="store_true")
    parser.add_argument("--dual-ring-screen", action="store_true")
    parser.add_argument("--weak-inner-screen", action="store_true")
    parser.add_argument("--narrow-core-screen", action="store_true")
    parser.add_argument("--stage-audit", action="store_true")
    parser.add_argument("--relaxed-generator", action="store_true")
    args = parser.parse_args()
    if args.archive:
        views = external_views(args.archive)
    else:
        checksums = {name: digest for digest, name in
                     (line.split() for line in Path("results/saet-source.sha256").read_text().splitlines())}
        views = ((str(frame), image, truth, PIXEL_NM)
                 for frame, image, truth in project_views(args.saet_dir, args.saet_cohort, checksums))
    run(views, args.out, anchor=args.anchor, weak_repair=args.weak_repair,
        interior_repair=args.interior_repair, screen_interior=args.screen_interior,
        strict_screen=args.strict_screen, balanced_screen=args.balanced_screen,
        contrast_screen=args.contrast_screen, shell_screen=args.shell_screen,
        isolated_screen=args.isolated_screen, narrow_screen=args.narrow_screen,
        uniform_ring_screen=args.uniform_ring_screen, inner_ring_screen=args.inner_ring_screen,
        outer_ring_screen=args.outer_ring_screen,
        wide_ring_screen=args.wide_ring_screen, weak_outer_screen=args.weak_outer_screen,
        tight_neighbor_screen=args.tight_neighbor_screen, short_ring_screen=args.short_ring_screen, ring_decay_screen=args.ring_decay_screen, dual_ring_screen=args.dual_ring_screen, weak_inner_screen=args.weak_inner_screen,
        narrow_core_screen=args.narrow_core_screen, stage_audit=args.stage_audit, relaxed_generator=args.relaxed_generator)



if __name__ == "__main__":
    main()
