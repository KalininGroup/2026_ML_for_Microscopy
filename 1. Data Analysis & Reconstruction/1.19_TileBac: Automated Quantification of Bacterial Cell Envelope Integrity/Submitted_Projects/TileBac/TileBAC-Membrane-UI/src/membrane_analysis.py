"""Measurement functions extracted from TileBAC_Experiments.ipynb."""
import cv2
import numpy as np
from scipy import ndimage
from scipy.ndimage import gaussian_filter1d, map_coordinates
from skimage import measure
from skimage.measure import find_contours

NM_PER_PIXEL = 2.128

BORDER_MARGIN_PX = 20

CNR_THRESHOLD = 1.25

def analyze_bacterium(gray_img, im_inst, om_inst, cell_idx, image_name, split, source_tag, nm_per_px):
    h, w = gray_img.shape
    props = measure.regionprops(im_inst.astype(np.uint8))
    if not props:
        return None, [], None
    prop = props[0]
    cy, cx = prop.centroid
    orientation = prop.orientation
    major_len_nm = prop.axis_major_length * nm_per_px
    minor_len_nm = prop.axis_minor_length * nm_per_px

    min_row, min_col, max_row, max_col = prop.bbox
    touches_border = (
        min_row < BORDER_MARGIN_PX or min_col < BORDER_MARGIN_PX
        or max_row > (h - BORDER_MARGIN_PX) or max_col > (w - BORDER_MARGIN_PX)
    )

    contours, _ = cv2.findContours(im_inst.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, [], None
    cnt = max(contours, key=cv2.contourArea)[:, 0, :]
    if len(cnt) < 30:
        return None, [], None

    win = max(5, (len(cnt) // 36) | 1)
    kernel = np.ones(win) / win
    xs = np.convolve(np.pad(cnt[:, 0], win, mode="wrap"), kernel, mode="same")[win:-win]
    ys = np.convolve(np.pad(cnt[:, 1], win, mode="wrap"), kernel, mode="same")[win:-win]
    dx, dy = np.gradient(xs), np.gradient(ys)
    ddx, ddy = np.gradient(dx), np.gradient(dy)
    curvature_nm = np.abs(dx * ddy - dy * ddx) / (np.power(dx**2 + dy**2, 1.5) + 1e-6) / nm_per_px

    # old axiscode
    # rel_angles = (np.arctan2(cnt[:, 1] - cy, cnt[:, 0] - cx) - orientation + np.pi) % (2 * np.pi) - np.pi
    # is_polar = (np.abs(rel_angles) < np.deg2rad(30)) | (np.abs(np.abs(rel_angles) - np.pi) < np.deg2rad(30))

    # Correct major-axis orientation
    axis_x = np.sin(prop.orientation)
    axis_y = np.cos(prop.orientation)

    # Radial vectors from bacterium center
    radial_x = xs - cx
    radial_y = ys - cy

    radial_norm = np.hypot(radial_x, radial_y) + 1e-8

    # Alignment with bacterial major axis
    alignment = np.abs(
        radial_x * axis_x + radial_y * axis_y
    ) / radial_norm

    # Polar regions: within 30 degrees of either pole
    is_polar = alignment >= np.cos(np.deg2rad(30))
    normals_x = -dy / (np.hypot(dx, dy) + 1e-6)
    normals_y = dx / (np.hypot(dx, dy) + 1e-6)
    outward_sign = np.sign((xs - cx) * normals_x + (ys - cy) * normals_y)
    outward_sign[outward_sign == 0] = 1.0
    normals_x *= outward_sign
    normals_y *= outward_sign

    max_search_px = max(5, int(round(80.0 / nm_per_px)))
    radii = np.arange(1, max_search_px + 1)[None, :]
    raw_sx = np.round(xs[:, None] + normals_x[:, None] * radii).astype(int)
    raw_sy = np.round(ys[:, None] + normals_y[:, None] * radii).astype(int)

    ray_oob = (raw_sx < 0) | (raw_sx >= w) | (raw_sy < 0) | (raw_sy >= h)
    sample_x = np.clip(raw_sx, 0, w - 1)
    sample_y = np.clip(raw_sy, 0, h - 1)

    om_hits = om_inst[sample_y, sample_x] > 0
    om_present = om_hits.any(axis=1)
    furthest_idx = np.where(om_present, max_search_px - np.argmax(om_hits[:, ::-1], axis=1), 0)
    periplasm_thickness_nm = furthest_idx * nm_per_px

    band_w = min(10, max_search_px)
    band_vals = gray_img[sample_y[:, :band_w], sample_x[:, :band_w]].astype(np.float32)
    outer_bg_vals = gray_img[sample_y[:, -band_w:], sample_x[:, -band_w:]].astype(np.float32)
    bg_std = outer_bg_vals.std(axis=1)

    # FIXED: Safe CNR calculation capped at 20.0 to prevent extreme flat-background spikes
    raw_cnr = np.abs(band_vals.mean(axis=1) - outer_bg_vals.mean(axis=1)) / np.maximum(bg_std, 1.0)
    local_cnr = np.where((bg_std < 1.0) | ray_oob.any(axis=1), 0.0, np.clip(raw_cnr, 0.0, 20.0))

    gap_mask = (~om_present).astype(np.uint8)
    labeled_gaps, n_gaps = ndimage.label(gap_mask)
    if n_gaps > 1 and labeled_gaps[0] > 0 and labeled_gaps[-1] > 0:
        labeled_gaps[labeled_gaps == labeled_gaps[-1]] = labeled_gaps[0]

    step_lengths_nm = np.hypot(np.diff(xs, append=xs[0]), np.diff(ys, append=ys[0])) * nm_per_px
    total_perimeter_nm = float(step_lengths_nm.sum())

    break_records = []
    valid_break_count, missing_length_nm, polar_breaks, lateral_breaks = 0, 0.0, 0, 0

    for g_id in np.unique(labeled_gaps):
        if g_id == 0:
            continue
        idx = np.where(labeled_gaps == g_id)[0]
        gap_len_nm = float(step_lengths_nm[idx].sum())
        if gap_len_nm < 10.0:
            continue

        gap_x, gap_y = float(xs[idx].mean()), float(ys[idx].mean())

        near_tile_edge = (
            (xs[idx] < BORDER_MARGIN_PX).any() or (ys[idx] < BORDER_MARGIN_PX).any()
            or (xs[idx] > (w - BORDER_MARGIN_PX)).any() or (ys[idx] > (h - BORDER_MARGIN_PX)).any()
            or ray_oob[idx].any()
        )
        mean_gap_cnr = float(local_cnr[idx].mean())
        zone = "Polar" if float(is_polar[idx].mean()) >= 0.5 else "Lateral"

        if near_tile_edge:
            cause = "Tiling_Border_Artifact"
        elif mean_gap_cnr < CNR_THRESHOLD:
            cause = "Low_Contrast_Noise_Artifact"
        else:
            cause = "Biological_Disruption_or_SegError"
            valid_break_count += 1
            missing_length_nm += gap_len_nm
            if zone == "Polar":
                polar_breaks += 1
            else:
                lateral_breaks += 1

        break_records.append({
            "image": image_name, "split": split, "source": source_tag,
            "cell_id": cell_idx, "gap_id": int(g_id),
            "gap_x": round(gap_x, 1), "gap_y": round(gap_y, 1),
            "start_x": round(float(xs[idx[0]]), 1), "start_y": round(float(ys[idx[0]]), 1),
            "end_x": round(float(xs[idx[-1]]), 1), "end_y": round(float(ys[idx[-1]]), 1),
            "gap_length_nm": round(gap_len_nm, 2),
            "zone": zone, "local_cnr": round(mean_gap_cnr, 3),
            "classification": cause,
            "arc_xs": xs[idx], "arc_ys": ys[idx],
            "bbox_xmin": max(0, int(np.floor(xs[idx].min())) - 3),
            "bbox_ymin": max(0, int(np.floor(ys[idx].min())) - 3),
            "bbox_xmax": min(w - 1, int(np.ceil(xs[idx].max())) + 3),
            "bbox_ymax": min(h - 1, int(np.ceil(ys[idx].max())) + 3),
            "membrane": "OM",
            "gap_length_px": round(gap_len_nm / nm_per_px, 2),
        })

    valid_thick = periplasm_thickness_nm[om_present]
    cell_summary = {
        "image": image_name, "split": split, "source": source_tag, "cell_id": cell_idx,
        "touches_tile_border": touches_border,
        "major_axis_nm": round(major_len_nm, 1),
        "minor_axis_nm": round(minor_len_nm, 1),
        "perimeter_nm": round(total_perimeter_nm, 1),
        "membrane_continuity_index": round(max(0.0, 1.0 - missing_length_nm / (total_perimeter_nm + 1e-6)), 4),
        "biological_break_count": valid_break_count,
        "total_raw_gaps": len(break_records),
        "missing_om_length_nm": round(missing_length_nm, 2),
        "polar_breaks": polar_breaks,
        "lateral_breaks": lateral_breaks,
        "periplasm_thick_mean_nm": round(float(valid_thick.mean()), 2) if len(valid_thick) else np.nan,
        "periplasm_thick_std_nm": round(float(valid_thick.std()), 2) if len(valid_thick) else np.nan,
        "periplasm_thick_cv": round(float(valid_thick.std() / (valid_thick.mean() + 1e-6)), 3) if len(valid_thick) else np.nan,
        "curvature_mean_inv_nm": round(float(curvature_nm.mean()), 5),
        "curvature_max_inv_nm": round(float(curvature_nm.max()), 5),
        "mean_envelope_cnr": round(float(local_cnr.mean()), 3),
    }
    return cell_summary, break_records, (xs, ys, periplasm_thickness_nm, om_present, curvature_nm, ~ray_oob.any(axis=1))

IM_STRENGTH_RATIO = 0.4

IM_MIN_GAP_PX = 5

IM_SEARCH_RADIUS = 2

def analyze_inner_membrane(
    gray_img, im_inst, cell_idx,
    image_name, split, source_tag, nm_per_px
):

    h, w = gray_img.shape


    contours = find_contours(im_inst, 0.5)

    if not contours:
        return None, []

    contour = max(contours, key=len)

    if not np.allclose(contour[0], contour[-1]):
        return None, []

    if len(contour) < 30:
        return None, []

    contour = contour[:-1]

    closed = np.vstack([contour, contour[0]])

    distances = np.linalg.norm(
        np.diff(closed, axis=0), axis=1
    )

    arc = np.concatenate([[0], np.cumsum(distances)])

    samples = np.linspace(
        0, arc[-1],
        max(int(arc[-1]), 30),
        endpoint=False
    )

    ys = np.interp(samples, arc, closed[:, 0])
    xs = np.interp(samples, arc, closed[:, 1])

    xs = gaussian_filter1d(xs, 2, mode="wrap")
    ys = gaussian_filter1d(ys, 2, mode="wrap")



    dx = np.roll(xs, -1) - np.roll(xs, 1)
    dy = np.roll(ys, -1) - np.roll(ys, 1)

    norm = np.hypot(dx, dy) + 1e-8

    nx = -dy / norm
    ny = dx / norm



    image = cv2.fastNlMeansDenoising(
        gray_img,
        None,
        h=10,
        templateWindowSize=7,
        searchWindowSize=21
    ).astype(np.float32) / 255.0



    offsets = np.arange(
        -IM_SEARCH_RADIUS,
        IM_SEARCH_RADIUS + 1
    )

    responses = []

    for offset in offsets:

        profiles = np.array([
            map_coordinates(
                image,
                [
                    ys + (offset + r) * ny,
                    xs + (offset + r) * nx
                ],
                order=1,
                mode="nearest"
            )
            for r in range(-3, 4)
        ]).T

        center = profiles[:, 2:5].mean(axis=1)

        background = (
            profiles[:, :2].mean(axis=1)
            + profiles[:, -2:].mean(axis=1)
        ) / 2

        responses.append(background - center)

    responses = np.array(responses)

    if np.median(responses[IM_SEARCH_RADIUS]) >= 0:
        polarity = "Dark"
    else:
        responses = -responses
        polarity = "Bright"

    strength = np.maximum(responses.max(axis=0), 0)

    strength = gaussian_filter1d(
        strength, 2, mode="wrap"
    )



    step_lengths_px = np.hypot(
        np.roll(xs, -1) - xs,
        np.roll(ys, -1) - ys
    )

    perimeter_px = float(step_lengths_px.sum())

    border = (
        (xs < BORDER_MARGIN_PX)
        | (ys < BORDER_MARGIN_PX)
        | (xs >= w - BORDER_MARGIN_PX)
        | (ys >= h - BORDER_MARGIN_PX)
    )

    valid = ~border

    reference = (
        np.percentile(strength[valid], 75)
        if valid.any() else 0
    )

    analyzable = reference > 1e-6

    threshold = IM_STRENGTH_RATIO * reference

    if analyzable:
        gap_mask = strength < threshold
    else:
        gap_mask = np.zeros(len(xs), dtype=bool)

    indices = np.flatnonzero(gap_mask)

    regions = []

    if len(indices):

        regions = list(np.split(
            indices,
            np.where(np.diff(indices) > 1)[0] + 1
        ))

        if (
            len(regions) > 1
            and gap_mask[0]
            and gap_mask[-1]
        ):
            regions = [
                np.concatenate([regions[-1], regions[0]])
            ] + regions[1:-1]


    prop = measure.regionprops(
        im_inst.astype(np.uint8)
    )[0]

    cy, cx = prop.centroid

    axis_x = np.sin(prop.orientation)
    axis_y = np.cos(prop.orientation)

    radial_x = xs - cx
    radial_y = ys - cy

    radial_norm = np.hypot(
        radial_x, radial_y
    ) + 1e-8

    alignment = np.abs(
        radial_x * axis_x + radial_y * axis_y
    ) / radial_norm

    is_polar = alignment >= np.cos(np.deg2rad(30))


    break_records = []

    valid_break_count = 0
    missing_length_px = 0.0
    polar_breaks = 0
    lateral_breaks = 0

    for region in regions:

        gap_length_px = float(
            step_lengths_px[region].sum()
        )

        if gap_length_px < IM_MIN_GAP_PX:
            continue

        gap_x = float(xs[region].mean())
        gap_y = float(ys[region].mean())

        zone = (
            "Polar"
            if is_polar[region].mean() >= 0.5
            else "Lateral"
        )

        relative_strength = float(
            strength[region].mean()
            / (reference + 1e-8)
        )

        if border[region].any():

            classification = "Tiling_Border_Artifact"

        else:

            classification = "Potential_IM_Discontinuity"

            valid_break_count += 1
            missing_length_px += gap_length_px

            if zone == "Polar":
                polar_breaks += 1
            else:
                lateral_breaks += 1

        padding = 3

        break_records.append({

            "image": image_name,
            "split": split,
            "source": source_tag,
            "cell_id": cell_idx,
            "membrane": "IM",

            "gap_id": len(break_records) + 1,

            "gap_x": round(gap_x, 1),
            "gap_y": round(gap_y, 1),

            "start_x": round(float(xs[region[0]]), 1),
            "start_y": round(float(ys[region[0]]), 1),

            "end_x": round(float(xs[region[-1]]), 1),
            "end_y": round(float(ys[region[-1]]), 1),

            "bbox_xmin": max(
                0, int(np.floor(xs[region].min())) - padding
            ),

            "bbox_ymin": max(
                0, int(np.floor(ys[region].min())) - padding
            ),

            "bbox_xmax": min(
                w - 1, int(np.ceil(xs[region].max())) + padding
            ),

            "bbox_ymax": min(
                h - 1, int(np.ceil(ys[region].max())) + padding
            ),

            "gap_length_px": round(gap_length_px, 2),

            "gap_length_nm": round(
                gap_length_px * nm_per_px, 2
            ),

            "zone": zone,

            "relative_strength": round(
                relative_strength, 4
            ),

            "signal_loss_pct": round(
                100 * (1 - relative_strength), 2
            ),

            "classification": classification,

            "arc_xs": xs[region],
            "arc_ys": ys[region]
        })

    valid_perimeter_px = float(
        step_lengths_px[valid].sum()
    )

    continuity = (
        max(
            0.0,
            1 - missing_length_px / valid_perimeter_px
        )
        if analyzable and valid_perimeter_px > 0
        else np.nan
    )

    if not analyzable:
        detected = "Not analyzed"
    elif valid_break_count > 0:
        detected = "Yes"
    else:
        detected = "No"

    cell_summary = {

        "image": image_name,
        "split": split,
        "source": source_tag,
        "cell_id": cell_idx,

        "membrane": "IM",

        "touches_tile_border": bool(border.any()),

        "perimeter_px": round(perimeter_px, 2),

        "perimeter_nm": round(
            perimeter_px * nm_per_px, 2
        ),

        "analyzed_perimeter_pct": round(
            100 * valid_perimeter_px / (perimeter_px + 1e-8), 2
        ),

        "im_break_count": valid_break_count,

        "total_raw_gaps": len(break_records),

        "missing_im_length_px": round(
            missing_length_px, 2
        ),

        "missing_im_length_nm": round(
            missing_length_px * nm_per_px, 2
        ),

        "im_continuity_index": round(continuity, 4),

        "polar_breaks": polar_breaks,
        "lateral_breaks": lateral_breaks,

        "mean_membrane_strength": float(strength.mean()),

        "reference_strength": float(reference),

        "membrane_polarity": polarity,

        "Discontinuity_detected": detected
    }

    return cell_summary, break_records


def assess(gray, masks, name, scale=None):
    """Run both notebook measurements on the same IM components."""
    from .measurements import measurements
    im, om = masks
    labels, count = ndimage.label(im)
    width = gray.shape[1]
    if scale is None:
        scale = NM_PER_PIXEL * 2048 / width
    kernel = max(15, int(45 * width / 2048) | 1)
    cells, events, skipped = [], [], 0
    for idx, size in enumerate(np.bincount(labels.ravel())[1:], 1):
        if size < int(400 * (width / 2048) ** 2):
            skipped += 1
            continue
        inst = (labels == idx).astype(np.uint8)
        local = cv2.dilate(inst, np.ones((kernel, kernel), np.uint8)) & om
        args = (idx, name, "upload", "YOLOv11_Pred", scale)
        a, inner = analyze_inner_membrane(gray, inst, *args)
        b, outer, trace = analyze_bacterium(gray, inst, local, *args)
        im_ok = bool(a and a["Discontinuity_detected"] != "Not analyzed"
                     and a["analyzed_perimeter_pct"] > 0)
        om_ok = bool(b and trace[3].any())
        for arc in inner + outer:
            arc["accepted"] = (im_ok if arc["membrane"] == "IM" else om_ok) and (
                arc["classification"] in {"Potential_IM_Discontinuity",
                                          "Biological_Disruption_or_SegError"})
            events.append(arc)
        cells.append({"Cell": idx,
                      "measurements": measurements(a if im_ok else None, b if om_ok else None,
                                                   trace, inner + outer),
                      "IM coverage %": a["analyzed_perimeter_pct"] if im_ok else None,
                      "IM detected gaps": a["im_break_count"] if im_ok else None,
                      "OM detected gaps": b["biological_break_count"] if om_ok else None,
                      "Near edge": bool((b and b["touches_tile_border"]) or
                                        (a and a["touches_tile_border"]))})
    partial = bool(skipped or any(c["Near edge"] or c["IM coverage %"] != 100
                                  or c["OM detected gaps"] is None for c in cells))
    if any(e["accepted"] for e in events):
        status = "Membrane gaps detected"
    elif not cells or partial or events:
        status = "Inconclusive"
    else:
        status = "No gaps detected"
    return status, cells, events, skipped
