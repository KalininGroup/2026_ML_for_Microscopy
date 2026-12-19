"""Measure the thickness of the membrane in the grey values of the TEM images.

uv run python thickness/measure_tem_thickness.py data/raw --masks results/masks --output outputs/thickness

The mask only gives the centre line. At each position on it, the two edges are searched in the image, at right angles
to the line. Positions near junctions or with weak edges are skipped. Without --masks, the expert masks are used.

thickness_quality.csv has one row per measured position. `coarse_sampling` is 1 where there are too few pixels for a
reliable width (10 nm per pixel or more, or a width below 3 pixels). skipped_images.csv lists images not measured.
"""

import argparse
from collections import Counter
import re
from pathlib import Path
import sys

import h5py
import hdf5plugin  # noqa: F401 - registers NeXus decompression codecs.
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from skimage.feature import match_template
from skimage.morphology import skeletonize

from membrane_measurements import NX_IMAGE, NX_MASK, axis_step_nm, load_input, write_csv


def align_original(raw, preview, mask):
    """Find an integer crop shared by several unmarked patches."""
    difference = np.subtract(raw.shape, preview.shape)
    if np.any(difference < 0):
        raise ValueError('The original must contain the mask-sized preview.')
    patch_size = 96
    offsets = []
    for row in np.linspace(0, preview.shape[0] - patch_size, 5, dtype=int):
        for col in np.linspace(0, preview.shape[1] - patch_size, 5, dtype=int):
            region = np.s_[row:row + patch_size, col:col + patch_size]
            patch = preview[region]
            if mask[region].mean() > 0.02 or patch.std() < 5:
                continue
            search = raw[row:row + patch_size + difference[0], col:col + patch_size + difference[1]]
            correlation = match_template(search, patch)
            offset = np.unravel_index(correlation.argmax(), correlation.shape)
            if correlation[offset] >= 0.95:
                offsets.append(offset)
    if len(offsets) < 3 or len(set(offsets)) != 1:
        raise ValueError(f'Original and mask did not agree on a crop offset: {offsets}')
    row, col = offsets[0]
    return raw[row:row + preview.shape[0], col:col + preview.shape[1]], (row, col)


def split_arms(centerline):
    """Trace the skeleton between junctions and preserve separate branch arms."""
    points = set(map(tuple, np.argwhere(centerline)))
    neighbors = {point: [] for point in sorted(points)}
    for row, col in neighbors:
        for dy, dx in ((0, 1), (1, -1), (1, 0), (1, 1)):
            following = (row + dy, col + dx)
            if following not in points:
                continue
            if dx and dy and ((row + dy, col) in points or (row, col + dx) in points):
                continue
            neighbors[row, col].append(following)
            neighbors[following].append((row, col))
    links_seen = set()
    arms = []
    # Starting with junctions and tips leaves only cycles for the second pass.
    for point in sorted(neighbors, key=lambda p: len(neighbors[p]) == 2):
        for following in neighbors[point]:
            link = frozenset((point, following))
            if link in links_seen:
                continue
            path = [point, following]
            links_seen.add(link)
            while len(neighbors[path[-1]]) == 2 and path[-1] != point:
                left, right = neighbors[path[-1]]
                next_point = right if left == path[-2] else left
                links_seen.add(frozenset((path[-1], next_point)))
                path.append(next_point)
            arms.append(np.array(path))
    junctions = np.zeros(centerline.shape, dtype=bool)
    for point, adjacent in neighbors.items():
        if len(adjacent) >= 3:
            junctions[point] = True
    return arms, junctions


def measure_arm(smoothed, arm, radius_image, junction_distance, pixel_nm):
    """Measure opposite contrast edges on profiles normal to one arm."""
    if len(arm) < 7:
        return []
    closed = np.array_equal(arm[0], arm[-1])
    if closed:
        arm = arm[:-1]
    rows, cols = arm.T
    indices = np.arange(len(arm))
    tangent_window = max(3, min(12, round(40 / pixel_nm)))
    if closed:
        before = (indices - tangent_window) % len(arm)
        after = (indices + tangent_window) % len(arm)
    else:
        before = np.maximum(indices - tangent_window, 0)
        after = np.minimum(indices + tangent_window, len(arm) - 1)
    tangents = (arm[after] - arm[before]).astype(float)
    norm = np.linalg.norm(tangents, axis=1)
    normals = tangents[:, ::-1] * (1, -1) / np.maximum(norm[:, None], 1)
    radius = radius_image[rows, cols]
    keep = (norm > 0) & (junction_distance[rows, cols] > np.maximum(50 / pixel_nm, radius + 3))
    if not closed:
        keep[:3] = False
        keep[-3:] = False
    reach = np.clip(2 * radius + 4, 8, 64)
    offsets = np.arange(-reach.max(), reach.max() + 0.25, 0.5)
    points = arm[:, None, :] + normals[:, None, :] * offsets[None, :, None]
    profiles = ndi.map_coordinates(smoothed, points.transpose(2, 0, 1), order=1, mode='constant', cval=np.nan)
    steps = np.diff(profiles, axis=1)
    midpoints = (offsets[1:] + offsets[:-1]) / 2
    results = []
    for index in np.flatnonzero(keep):
        profile, derivative = profiles[index], steps[index]
        midpoint = int(np.argmin(np.abs(offsets)))
        core = profile[midpoint]
        if not np.isfinite(core):
            continue
        side = (np.abs(midpoints) <= reach[index] - 2) & (np.abs(midpoints) >= 0.75)
        left = np.flatnonzero(side & (midpoints < 0) & np.isfinite(derivative))
        right = np.flatnonzero(side & (midpoints > 0) & np.isfinite(derivative))
        if not len(left) or not len(right):
            continue
        # Weight nearby edges mildly while allowing width to differ from the mask.
        weights = 1 + np.abs(midpoints) / reach[index]
        edge_a = left[np.argmax(-derivative[left] / weights[left])]
        edge_b = right[np.argmax(derivative[right] / weights[right])]
        outer_a = profile[max(0, edge_a - 4):edge_a + 1]
        outer_b = profile[edge_b + 1:edge_b + 6]
        contrast = min(np.median(outer_a) - core, np.median(outer_b) - core)
        if not np.isfinite(contrast) or contrast < 4 or min(-derivative[edge_a], derivative[edge_b]) < 0.75:
            continue
        width_px = midpoints[edge_b] - midpoints[edge_a]
        if width_px < 2:
            continue
        edges = arm[index] + np.array([[midpoints[edge_a]], [midpoints[edge_b]]]) * normals[index]
        results.append((int(rows[index]), int(cols[index]), width_px * pixel_nm, float(contrast), edges))
    return results


def load_prediction(prediction, clean_nxs):
    """Load a calibrated 8-bit clean image and a prediction on its pixel grid."""
    with h5py.File(clean_nxs) as source:
        if f'{NX_MASK}/real' in source:
            raise ValueError('Expected an unannotated clean NeXus file.')
        grid = source[NX_IMAGE]
        gray = grid['real'][()]
        if gray.ndim != 2 or gray.dtype != np.uint8:
            raise ValueError('Expected a 2-D 8-bit grayscale TEM image.')
        spacing = []
        for dim, name in enumerate(('axis_j', 'axis_i')):
            axis = grid[name]
            if (axis.shape != (gray.shape[dim],)
                    or grid.attrs.get(f'{name}_indices', dim) != dim
                    or not np.all(np.diff(axis[:]) > 0)):
                raise ValueError(f'Invalid calibration axis {name}.')
            spacing.append(axis_step_nm(axis))
    mask, _, _ = load_input(prediction, spacing[1])
    if mask.shape != gray.shape:
        raise ValueError(f'Prediction shape {mask.shape} differs from image shape {gray.shape}.')
    if not mask.any():
        raise ValueError('Empty prediction.')
    return mask, spacing, gray


def measure_image(annotation, raw_path=None, clean_nxs=None):
    """Measure one image. Returns the rows for the table and the edges for the overlay."""
    if clean_nxs is None:
        mask, spacing, preview = load_input(annotation)
    else:
        mask, spacing, preview = load_prediction(annotation, clean_nxs)
    if not np.isclose(*spacing, rtol=1e-6, atol=0):
        raise ValueError('This profile measurement requires square pixels.')
    pixel_nm = spacing[1] if clean_nxs is not None else spacing[0]
    image_id = clean_nxs.stem if clean_nxs is not None else raw_path.stem
    aligned, offset = preview, (None, None)
    if raw_path is not None:
        with Image.open(raw_path) as image:
            if clean_nxs is not None and (image.mode != 'L' or image.getexif().get(274, 1) != 1):
                raise ValueError('Expected an unrotated 8-bit grayscale TIFF.')
            raw = np.asarray(image.convert('L'))
        aligned, offset = align_original(raw, preview, mask)
        if clean_nxs is not None and not np.array_equal(aligned, preview):
            raise ValueError('Aligned TIFF differs from the clean NeXus image.')
    tiff_row, tiff_col = offset
    centerline = skeletonize(mask)
    arms, junctions = split_arms(centerline)
    junction_distance = ndi.distance_transform_edt(~junctions) if junctions.any() else np.full(mask.shape, np.inf)
    radius_image = ndi.distance_transform_edt(mask)
    smoothed = ndi.gaussian_filter(aligned.astype(np.float32), sigma=0.9)
    rows = []
    examples = []
    for arm_id, arm in enumerate(arms, start=1):
        measured = measure_arm(smoothed, arm, radius_image, junction_distance, pixel_nm)
        widths = np.array([point[2] for point in measured])
        if not len(widths):
            continue
        median = np.median(widths)
        mad = np.median(np.abs(widths - median))
        high = median + max(2 * pixel_nm, 3 * 1.4826 * mad)
        # Require several adjacent high measurements to flag a bulge.
        for index, (row, col, width, contrast, edges) in enumerate(measured):
            window = measured[max(0, index - 2):index + 3]
            sustained = sum(p[2] > high and np.hypot(p[0] - row, p[1] - col) <= 3 for p in window) >= 3
            bulge = len(widths) >= 12 and width > high and sustained
            coarse = pixel_nm >= 10 or width < 3 * pixel_nm
            rows.append((
                image_id, row, col, round(width, 4), arm_id, int(bulge), int(coarse),
                round(pixel_nm, 6), round(contrast, 3),
                row + tiff_row if tiff_row is not None else None,
                col + tiff_col if tiff_col is not None else None,
            ))
            if index % 35 == 0 or bulge and index % 10 == 0:
                examples.append((edges, bulge))
    return rows, examples, aligned, int(centerline.sum()), len(arms), offset


def save_overlay(path, original, edges):
    """Save the image with a line across the membrane at sampled positions."""
    overlay = Image.fromarray(original).convert('RGB')
    drawing = ImageDraw.Draw(overlay)
    for points, bulge in edges:
        xy = [tuple(point[::-1]) for point in points]
        drawing.line(xy, fill='#ff6a38' if bulge else '#43e9eb', width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay.save(path)


def run_batch(nxs_folder, output, masks=None, tiff_folder=None, exclude=(), overlays=True):
    """Measure one model directory or the original annotated TEM set."""
    if masks is None:
        labels = sorted(nxs_folder.glob('*Basal*.nxs'))
        inputs = [(re.split('_Basal', p.stem, flags=re.I)[0], p) for p in labels]
        if tiff_folder is None:
            tiff_folder = nxs_folder.parent / 'TEM_TIF_files'
    else:
        inputs = [
            (p.stem, p) for p in sorted(masks.iterdir())
            if p.is_file() and p.suffix.lower() in {'.npy', '.png'}
        ]
    if not inputs:
        raise ValueError('No input masks were found.')

    output.mkdir(parents=True, exist_ok=True)
    duplicates = Counter(image_id for image_id, _ in inputs)
    all_rows, summaries, skipped = [], [], []
    for image_id, annotation in inputs:
        try:
            if image_id in exclude:
                raise ValueError('Excluded by --exclude-image.')
            if duplicates[image_id] > 1:
                raise ValueError('More than one mask has this image ID.')
            clean = nxs_folder / f'{image_id}.nxs' if masks is not None else None
            tiff = tiff_folder / f'{image_id}.TIF' if tiff_folder is not None else None
            rows, edges, original, pixels, arms, offset = measure_image(annotation, tiff, clean)
        except (OSError, ValueError, KeyError) as err:
            skipped.append((image_id, annotation.name, str(err)))
            print(f'{image_id}: skipped image ({err})', file=sys.stderr, flush=True)
            continue
        if overlays:
            save_overlay(output / 'overlays' / f'{image_id}_edges.png', original, edges)
        all_rows.extend(rows)
        bulges = sum(r[5] for r in rows)
        summaries.append((
            image_id, pixels, len(rows), pixels - len(rows), arms, len({r[4] for r in rows}),
            bulges, sum(r[6] for r in rows), *offset,
        ))
        print(f'{image_id}: {len(rows)} accepted profiles, {pixels - len(rows)} skipped, '
              f'{bulges} possible bulges', flush=True)

    fields = ['image', 'row', 'col', 'thickness_nm', 'arm_id', 'bulge_flag', 'coarse_sampling',
              'pixel_nm', 'edge_contrast_gray', 'tiff_row', 'tiff_col']
    write_csv(output / 'thickness_per_position.csv', fields[:4], (r[:4] for r in all_rows))
    write_csv(output / 'thickness_quality.csv', fields, all_rows)
    write_csv(output / 'image_summary.csv', [
        'image', 'skeleton_pixels', 'accepted_profiles', 'skipped_positions', 'traced_arms',
        'arms_with_profiles', 'bulge_flagged_positions', 'coarse_sampling_positions',
        'tiff_row_offset', 'tiff_col_offset',
    ], summaries)
    write_csv(output / 'skipped_images.csv', ['image', 'mask', 'reason'], skipped)
    return len(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('challenge_folder', type=Path,
                        help='Challenge root or the TEM_nxs_files directory.')
    parser.add_argument('--output', type=Path, default=Path('output/tem_grayscale_thickness'))
    parser.add_argument('--masks', type=Path, help='Binary .npy or .png directory for one model.')
    parser.add_argument('--tiff-folder', type=Path,
                        help='Measure the original TIFF crop after verifying it against the clean NeXus image.')
    parser.add_argument('--exclude-image', action='append', default=[],
                        help='Skip an image ID (repeat for additional IDs).')
    parser.add_argument('--no-overlays', action='store_true')
    args = parser.parse_args()
    nxs_folder = args.challenge_folder / 'TEM_nxs_files'
    if not nxs_folder.is_dir():
        nxs_folder = args.challenge_folder
    try:
        matched = run_batch(nxs_folder, args.output, args.masks, args.tiff_folder,
                            args.exclude_image, not args.no_overlays)
    except (OSError, ValueError) as err:
        parser.error(str(err))
    if not matched:
        parser.exit(1, f'No images passed input checks. See {args.output / "skipped_images.csv"}.\n')


if __name__ == '__main__':
    main()
