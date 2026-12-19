"""Independent AFM overview segmentation and translation-only footprint checks.

Offline, array-in functions. Segmentation has no path, material or published
area argument. All arrays use native [slow row, fast column] order. Physical
centres, extents and translations use (column, row) in micrometres.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


@dataclass(frozen=True)
class Config:
    """Set and freeze before assessment. Lengths use physical units."""
    mode: str = "joint_if_supplied"  # height, friction, joint, or joint_if_supplied
    plane_order: int = 1             # 0: constant, 1: plane, 2: quadratic
    border_um: float = 0.65
    smooth_um: float = 0.12
    texture_um: float = 0.16
    cleanup_um: float = 0.08
    min_area_um2: float = 0.70
    max_area_fraction: float = 0.45
    depth_floor_nm: float = 0.08
    log_texture_floor: float = 0.12
    threshold_min: float = 1.6
    threshold_max: float = 4.0
    min_signal: float = 2.6
    min_cue: float = 1.5
    max_rival_ratio: float = 0.45
    min_stability_iou: float = 0.65
    perturbation: float = 0.16
    max_hole_um2: float = 0.20
    min_interior_um: float = 0.20
    edge_clearance_um: float = 0.04
    boundary_level: float = 0.50
    min_seed_iou: float = 0.50

    def __post_init__(self):
        if self.mode not in {"height","friction","joint","joint_if_supplied"} or self.plane_order not in (0,1,2):
            raise ValueError("Unsupported channel mode or background order")
        for key, value in asdict(self).items():
            if key in {"mode", "plane_order"}:
                continue
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {key}")
        if min(self.border_um, self.smooth_um, self.texture_um, self.depth_floor_nm,
               self.log_texture_floor, self.min_area_um2, self.threshold_min, self.min_signal) <= 0:
            raise ValueError("Physical scales and detection thresholds must be positive")
        if self.threshold_min > self.threshold_max or self.threshold_max > 8:
            raise ValueError("Thresholds must be ordered and at most 8")
        if not 0 < self.max_area_fraction < 1 or not 0 <= self.perturbation < 1:
            raise ValueError("Invalid support or threshold perturbation")
        if not (0 < self.max_rival_ratio <= 1 and 0 < self.min_stability_iou <= 1):
            raise ValueError("Invalid ambiguity thresholds")
        if not 0 < self.boundary_level < 1/(1+self.perturbation) or not 0 < self.min_seed_iou <= 1:
            raise ValueError("Invalid boundary refinement")


@dataclass(frozen=True)
class Overview:
    accepted: bool
    reason: str
    mask: np.ndarray | None
    area_um2: float | None
    field_um: tuple[float, float]
    shape: tuple[int, int]
    diagnostics: dict
    config: Config

    @property
    def pitch_um(self):
        return (self.field_um[0]/self.shape[1], self.field_um[1]/self.shape[0])

    def summary(self):
        """No pixels. Digest is the SHA-256 of the row-major uint8 mask."""
        return {
            "accepted": self.accepted, "reason": self.reason, "area_um2": self.area_um2,
            "field_um": list(self.field_um), "shape": list(self.shape),
            "pitch_um": list(self.pitch_um), "config": asdict(self.config),
            "mask_sha256": (hashlib.sha256(self.mask.astype("u1").tobytes()).hexdigest()
                            if self.mask is not None else None),
            "diagnostics": dict(self.diagnostics),
        }


def _extent(value):
    size = np.asarray(value, dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Extent must be two positive finite lengths in micrometres")
    return float(size[0]), float(size[1])


def _med_mad(a):
    centre = float(np.median(a))
    return centre, float(1.4826 * np.median(np.abs(a-centre)))


def _flatten(z, ring, order):
    """Robust plane fitted only to the outside band. Never fit to a path."""
    centre, _ = _med_mad(z[ring])
    a = z - centre
    if not order:
        return a
    y, x = np.ogrid[-1:1:complex(z.shape[0]), -1:1:complex(z.shape[1])]
    yi, xi = np.nonzero(ring)
    # Bound the solve independently of image resolution.
    if yi.size > 8192:
        selection = np.linspace(0, yi.size-1, 8192, dtype=int)
        yi, xi = yi[selection], xi[selection]
    sx = x[0, xi]
    sy = y[yi, 0]
    cols = [np.ones_like(sx), sx, sy]
    if order == 2:
        cols += [sx*sx, sx*sy, sy*sy]
    design = np.column_stack(cols)
    sample = a[yi, xi]
    w = np.ones_like(sample)
    for _ in range(5):
        beta = np.linalg.lstsq(design*w[:,None], sample*w, rcond=None)[0]
        residual = sample - design @ beta
        med, spread = _med_mad(residual)
        scale = max(1.5 * spread, np.finfo(float).eps * max(1.0, np.max(np.abs(sample))))
        w = np.sqrt(scale / np.maximum(scale, np.abs(residual-med)))
    a -= beta[0] + beta[1]*x + beta[2]*y
    if order == 2:
        a -= beta[3]*x*x + beta[4]*x*y + beta[5]*y*y
    return a


def _gauss(z, length, pitch):
    return ndi.gaussian_filter(z, (length/pitch[1], length/pitch[0]), mode="reflect")


def _relative(field, ring, floor):
    centre, mad = _med_mad(field[ring])
    return (field - centre) / max(mad, floor)


def _features(height, friction, ring, pitch, config, mode):
    # Expect either a local height depression or a smoother exposed terrace.
    h = _flatten(height, ring, config.plane_order)
    low = _gauss(h, config.smooth_um, pitch)
    rough = _gauss(np.abs(h - _gauss(h, config.smooth_um*0.6, pitch)), config.texture_um, pitch)
    depth = -_relative(low, ring, config.depth_floor_nm)
    log_roughness = np.log(rough + 0.25 * config.depth_floor_nm)
    smooth = -_relative(log_roughness, ring, config.log_texture_floor)
    topo = np.clip(np.maximum(depth, smooth), 0., 8.)
    friction_z = None
    if mode == "height":
        score = topo
    else:
        f = _flatten(friction, ring, config.plane_order)
        # The foreground polarity can differ between materials. Detect either
        # sign, then demand a common signed shift inside the selected patch.
        f0 = max(float(np.max(np.abs(friction))), 1e-100)
        floor = max(1e-10*f0, 0.05*_med_mad(f[ring])[1])
        friction_z = _relative(_gauss(f, config.smooth_um, pitch), ring, floor)
        strength = np.clip(np.abs(friction_z), 0., 8.)
        score = strength if mode == "friction" else (topo + strength)*0.5
    return score, depth, smooth, -rough, friction_z


def _threshold(z, config):
    # Otsu on bounded contrast, constrained so that a featureless image
    # cannot generate a patch just by being split into two quantiles.
    hist, edges = np.histogram(z, bins=128, range=(0., 8.))
    centres = 0.5*(edges[1:] + edges[:-1])
    counts = np.cumsum(hist)[:-1].astype(float)
    cumulative = np.cumsum(hist * centres)
    score = np.zeros_like(counts)
    valid = (counts > 0) & (counts < z.size)
    score[valid] = ((z.size*cumulative[:-1][valid] - counts[valid]*cumulative[-1])**2
                    / (counts[valid]*(z.size-counts[valid])))
    value = edges[int(np.argmax(score)) + 1]
    return float(np.clip(value, config.threshold_min, config.threshold_max))


def _disk(radius, pitch):
    rx, ry = int(radius/pitch[0]), int(radius/pitch[1])
    yy, xx = np.ogrid[-ry:ry+1, -rx:rx+1]
    return (xx*pitch[0])**2 + (yy*pitch[1])**2 <= radius**2


def _candidate(score, threshold, pitch, config):
    cell = pitch[0]*pitch[1]
    mask = score >= threshold
    if config.cleanup_um:
        structure = _disk(config.cleanup_um, pitch)
        # Use distance from field edge below to detect a cropped feature.
        # Closing must not silently erase its evidence of touching a border.
        dy, dx = (s//2+1 for s in structure.shape)
        padded = np.pad(mask, ((dy,dy), (dx,dx)), mode="edge")
        closed = ndi.binary_closing(padded, structure)
        mask = ndi.binary_opening(closed, structure)[dy:-dy,dx:-dx]
    labels, n = ndi.label(mask, structure=np.ones((3,3), bool))
    if not n:
        return None, "no_component", 0.
    areas = np.bincount(labels.ravel())[1:]
    order = np.argsort(-areas, kind="stable")
    largest = areas[order[0]]
    ratio = float(areas[order[1]]/largest) if n > 1 else 0.
    if largest*cell < config.min_area_um2:
        return None, "too_small", ratio
    if ratio >= config.max_rival_ratio:
        return None, "competing_components", ratio
    best = labels == (1+order[0])
    if config.max_hole_um2:
        holes, _ = ndi.label(ndi.binary_fill_holes(best) & ~best)
        use = np.bincount(holes.ravel())*cell <= config.max_hole_um2
        use[0] = False
        best |= use[holes]
    if best.mean() > config.max_area_fraction:
        return None, "background_not_dominant", ratio
    y, x = np.nonzero(best)
    gap = min(x.min()*pitch[0], y.min()*pitch[1],
              (best.shape[1]-1-x.max())*pitch[0], (best.shape[0]-1-y.max())*pitch[1])
    if gap <= config.edge_clearance_um:
        return None, "cropped_or_edge_contact", ratio
    return best, "ok", ratio


def _binary_iou(a, b):
    return float(np.count_nonzero(a & b) / max(1, np.count_nonzero(a | b)))


def _neighbours(mask):
    return ndi.binary_erosion(mask, iterations=1), ndi.binary_dilation(mask, iterations=1)


def _fraction(cue, core, surround):
    """Normalize a *signed* physical contrast with empirical local references."""
    inside = float(np.median(cue[core]))
    outside = float(np.median(cue[surround]))
    if inside == outside:
        return None
    return np.clip((cue-outside)/(inside-outside), -.25, 1.25)


def segment_overview(height_nm, friction=None, field_um=(10.,10.), config=Config()):
    """Derive the reference only from the overview. Never pass a candidate trajectory.

    Provide calibrated height in nm and optionally aligned (trace−retrace)/2.
    Friction units may be arbitrary but must be consistent over the frame.
    Shape is native [row, column], extent is (width, height) in µm.
    """
    h = np.asarray(height_nm, dtype=float)
    if h.ndim != 2 or min(h.shape) < 32 or max(h.shape) > 2048:
        raise ValueError("Expected a 2D overview, 32–2048 samples per axis")
    size = _extent(field_um)
    pitch = (size[0]/h.shape[1], size[1]/h.shape[0])
    if max(config.smooth_um, config.texture_um, config.cleanup_um, config.border_um) > min(size)/4:
        raise ValueError("Configuration exceeds physical field")
    mode = config.mode
    if mode == "joint_if_supplied":
        mode = "joint" if friction is not None else "height"
    diagnostics = {"mode": mode}

    def decline(reason):
        return Overview(False, reason, None, None, size, h.shape, diagnostics, config)

    if not np.isfinite(h).all():
        return decline("nonfinite_height")
    f = None
    if mode != "height":
        if friction is None:
            return decline("missing_friction")
        f = np.asarray(friction, dtype=float)
        if f.shape != h.shape:
            raise ValueError("Friction must be aligned to the same pixel grid")
        if not np.isfinite(f).all():
            return decline("nonfinite_friction")
    yr, xr = np.ogrid[:h.shape[0], :h.shape[1]]
    ring = ((np.minimum(yr, h.shape[0]-1-yr) + 0.5)*pitch[1] <= config.border_um) | (
        (np.minimum(xr, h.shape[1]-1-xr) + 0.5)*pitch[0] <= config.border_um)
    if ring.sum() < 32:
        raise ValueError("Too few samples in background band")
    score, depth, smooth, negative_roughness, friction_z = _features(h, f, ring, pitch, config, mode)
    if not np.isfinite(score).all():
        return decline("invalid_contrast")
    level = _threshold(score, config)
    diagnostics["threshold"] = level
    main, reason, ratio = _candidate(score, level, pitch, config)
    diagnostics["rival_ratio"] = ratio
    if main is None:
        return decline(reason)
    distance = ndi.distance_transform_edt(main, sampling=pitch[::-1])
    core = distance >= config.min_interior_um
    if core.sum() < 9 or core.mean() < main.mean() * .10:
        return decline("no_resolved_interior")
    halo = ndi.distance_transform_edt(~main, sampling=pitch[::-1])
    surround = (halo >= 2*config.smooth_um) & (halo <= 2*config.smooth_um+config.border_um)
    if surround.sum() < 16:
        return decline("no_adjacent_reference")
    zcore = float(np.median(score[core]))
    nearby = float(np.median(score[surround]))
    diagnostics.update(core_contrast=zcore, adjacent_contrast=nearby)
    if zcore < config.min_signal or zcore-nearby < config.min_cue:
        return decline("weak_local_contrast")
    normalized = []
    if mode != "friction":
        dz = float(np.median(depth[core]) - np.median(depth[surround]))
        rz = float(np.median(smooth[core]) - np.median(smooth[surround]))
        diagnostics.update(depth_contrast=dz, smoothness_contrast=rz)
        if max(dz,rz) < config.min_cue:
            return decline("no_height_support")
        # Prefer the level to texture when a resolved depth step is visible.
        # Texture is the backup on uneven or weakly separated height fields.
        use_depth = dz >= config.min_signal or dz >= rz
        diagnostics["height_edge_cue"] = "depth" if use_depth else "texture"
        normalized.append(_fraction(depth if use_depth else negative_roughness, core, surround))
    if friction_z is not None:
        fz = float(np.median(friction_z[core]) - np.median(friction_z[surround]))
        diagnostics["signed_friction_contrast"] = fz
        if abs(fz) < config.min_cue:
            return decline("no_coherent_friction")
        normalized.append(_fraction(friction_z, core, surround))
    if any(cue is None for cue in normalized):
        return decline("indistinct_inner_and_outer_levels")
    # The clipped z scores detect significant contrast but spread outside a
    # sharp physical step. Define the actual edge by the local halfway level.
    fraction = np.mean(normalized, axis=0)
    level = config.boundary_level
    refined, reason, _ = _candidate(fraction, level, pitch, config)
    if refined is None:
        return decline("boundary_"+reason)
    diagnostics["seed_to_boundary_iou"] = _binary_iou(main,refined)
    if diagnostics["seed_to_boundary_iou"] < config.min_seed_iou:
        return decline("unsupported_refinement")
    main = refined
    cell = pitch[0]*pitch[1]
    for name, t in (("lo",level*(1-config.perturbation)), ("hi",level*(1+config.perturbation))):
        alternative, why, _ = _candidate(fraction, t, pitch, config)
        if alternative is None:
            diagnostics[name+"_failure"] = why
            return decline("unstable_component")
        iou = _binary_iou(main, alternative)
        diagnostics[name+"_threshold_iou"] = iou
        diagnostics[name+"_threshold_area_um2"] = float(alternative.sum()*cell)
        if iou < config.min_stability_iou:
            return decline("unstable_boundary")
    eroded, dilated = _neighbours(main)
    diagnostics.update(eroded_area_um2=float(eroded.sum()*cell),
                       dilated_area_um2=float(dilated.sum()*cell))
    main.setflags(write=False)
    return Overview(True, "ok", main, float(main.sum()*cell), size, h.shape, diagnostics, config)


def _strips(centres, field):
    """Disjoint vertical slabs for the exact union, in physical coordinates."""
    low, high = centres - field/2, centres + field/2
    edges = np.unique(np.r_[low[:,0], high[:,0]])
    for left, right in zip(edges[:-1], edges[1:]):
        active = (low[:,0] < right) & (high[:,0] > left)
        spans = sorted(zip(low[active,1], high[active,1]))
        if not spans:
            continue
        first, last = spans[0]
        for a, b in spans[1:]:
            if a <= last:
                last = max(last,b)
            else:
                yield left, right, first, last
                first, last = a, b
        yield left, right, first, last


def _raster_union(strips, lo, dims, pitch):
    """Exact fraction of each regular cell covered by a union of rectangles."""
    dx,dy = pitch
    nx,ny = dims
    x = lo[0] + np.arange(nx+1)*dx
    y = lo[1] + np.arange(ny+1)*dy
    coverage = np.zeros((ny,nx), float)
    for a,b,c,d in strips:
        x0 = max(0, int(np.searchsorted(x,a,side="right"))-1)
        x1 = min(nx, int(np.searchsorted(x,b)))
        y0 = max(0, int(np.searchsorted(y,c,side="right"))-1)
        y1 = min(ny, int(np.searchsorted(y,d)))
        wx = np.minimum(x[x0+1:x1+1],b) - np.maximum(x[x0:x1],a)
        wy = np.minimum(y[y0+1:y1+1],d) - np.maximum(y[y0:y1],c)
        coverage[y0:y1,x0:x1] += np.outer(wy, wx) / (dx*dy)
    return np.clip(coverage, 0., 1.)


def _translated_canvas(observed, coverage, row, col):
    """Keep all predicted pixels, including those outside the measured frame."""
    oy,ox = max(0,-row),max(0,-col)
    py,px = max(0,row),max(0,col)
    h,w = observed.shape
    ph,pw = coverage.shape
    size = (max(oy+h,py+ph), max(ox+w,px+pw))
    a = np.zeros(size, dtype=bool)
    b = np.zeros(size, dtype=float)
    a[oy:oy+h,ox:ox+w] = observed
    b[py:py+ph,px:px+pw] = coverage
    return a,b,(slice(oy,oy+h),slice(ox,ox+w))


def _boundary_metrics(a,b,pitch):
    """Bidirectional distances between edge-pixel centres, with per-side means."""
    aedge = a & ~ndi.binary_erosion(a)
    bedge = b & ~ndi.binary_erosion(b)
    if not aedge.any() or not bedge.any():
        return None,None
    da = ndi.distance_transform_edt(~aedge, sampling=pitch[::-1])[bedge]
    db = ndi.distance_transform_edt(~bedge, sampling=pitch[::-1])[aedge]
    return float((da.mean()+db.mean())*.5), float(max(np.percentile(da,95),np.percentile(db,95)))


def _iou_at(a,b):
    common = float(b[a].sum())
    return float(common / (a.sum()+b.sum()-common))


def score_path(overview: Overview, origins_um, field_um=(2.,2.), *,
               expected_frames=30, separation_um=0.5, ambiguity_iou=0.01):
    """Score one path by max IoU over a global integer overview-grid translation.

    Input origins are field centres along the same physical axes as the mask.
    Area comes from analytic slab integration, not pixel counting. Fractional
    occupancy is used for IoU. Edges use >=50% occupied cells. A distant tie
    retains the area and translation-invariant maximum IoU but withholds the
    ambiguous offset and all location-dependent diagnostics.
    """
    result = {
        "accepted": False, "reason": None, "alignment_ambiguous": None,
        "mask_area_um2": overview.area_um2, "path_area_um2": None,
        "signed_area_error_um2": None, "absolute_area_error_um2": None,
        "iou": None, "translation_um": None, "mean_boundary_distance_um": None,
        "boundary_p95_um": None, "iou_eroded": None, "iou_dilated": None,
        "out_of_view_fraction": None, "distant_iou_gap": None,
    }

    def stop(reason):
        result["reason"] = reason
        return result

    if not overview.accepted or overview.mask is None:
        return stop("overview_"+overview.reason)
    if not math.isfinite(separation_um) or separation_um <= 0 or not 0 <= ambiguity_iou <= 1:
        raise ValueError("Invalid translation ambiguity parameters")
    path = np.asarray(origins_um, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or not 1 <= path.shape[0] <= 512:
        raise ValueError("Expected 1–512 centre pairs in x, y order")
    if expected_frames is not None and path.shape[0] != expected_frames:
        return stop("incomplete_path")
    if not np.isfinite(path).all():
        return stop("unresolved_position")
    width = np.array(_extent(field_um))
    observed = overview.mask
    if observed.shape != overview.shape or observed.dtype != bool or not observed.any():
        return stop("invalid_reference")
    dx,dy = pitch = overview.pitch_um
    if np.any(width < 2*np.array(pitch)):
        return stop("unresolved_field")
    reference = path[0].copy()
    path = path - reference
    if np.any(np.abs(path) > 1e5) or np.any(width > 1e5):
        return stop("invalid_path_scale")
    strips = list(_strips(path, width))
    area = float(math.fsum((b-a)*(d-c) for a,b,c,d in strips))
    cell = dx*dy
    target = float(observed.sum()*cell)
    result.update(path_area_um2=area, signed_area_error_um2=area-target,
                  absolute_area_error_um2=abs(area-target))
    box = np.ptp(path, axis=0) + width
    dims = np.ceil(box / pitch - 1e-10).astype(int)
    if np.any(dims > 2048) or np.prod(dims) > 1_500_000:
        return stop("trajectory_extent_too_large")
    # A common change of origin has no effect on the raster phase.
    lo = (path.min(axis=0) + path.max(axis=0) - dims*pitch) * 0.5
    coverage = _raster_union(strips, lo, dims, pitch)
    if not math.isclose(float(coverage.sum()*cell), area, rel_tol=1e-9, abs_tol=1e-10):
        return stop("area_integrity_failure")
    overlap = fftconvolve(observed.astype(float), coverage[::-1,::-1], mode="full")
    intersection = np.clip(overlap*cell, 0., min(area,target))
    ratios = intersection / (area+target-intersection)
    ri,ci = np.unravel_index(ratios.argmax(), ratios.shape)
    best = float(ratios[ri,ci])
    result["iou"] = best
    # If distinct placements have essentially equal scores, there is no
    # unique localization or defensible localized boundary discrepancy.
    y,x = np.ogrid[:ratios.shape[0],:ratios.shape[1]]
    distant = ((x-ci)*dx)**2 + ((y-ri)*dy)**2 >= separation_um**2
    rival = float(np.max(ratios, where=distant, initial=0.))
    result["distant_iou_gap"] = best-rival
    result["alignment_ambiguous"] = bool(distant.any() and best-rival <= ambiguity_iou)
    if result["alignment_ambiguous"]:
        return stop("translation_ambiguous")
    row, col = int(ri+1-coverage.shape[0]), int(ci+1-coverage.shape[1])
    aligned, full, view = _translated_canvas(observed, coverage, row, col)
    if abs(_iou_at(aligned,full)-best) > 1e-8:
        return stop("alignment_integrity_failure")
    tx = col*dx - 0.5*overview.field_um[0] - lo[0] - reference[0]
    ty = row*dy - 0.5*overview.field_um[1] - lo[1] - reference[1]
    mean_dist, hd95 = _boundary_metrics(aligned,full>=0.5,pitch)
    if mean_dist is None:
        return stop("unresolved_boundary")
    shrunk, grown = _neighbours(aligned)
    result.update(accepted=True, reason="ok", translation_um=[float(tx),float(ty)],
                  mean_boundary_distance_um=mean_dist, boundary_p95_um=hd95,
                  iou_eroded=_iou_at(shrunk, full), iou_dilated=_iou_at(grown, full),
                  out_of_view_fraction=float(np.clip(1-full[view].sum()/coverage.sum(),0.,1.)))
    return result
