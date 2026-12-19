"""What a vesicle looks like in this tomogram, and which predicted objects are unlike it (T019).

Nothing here reads the ground truth or the other predictions. Two anchors, both from one tomogram:
- the image: the strong dark rings found by `cryoet_wall.find_candidates` (cached per tomogram). Their wall profile
  (normalised image across the wall, averaged around the ring) gives the typical vesicle wall of this tomogram;
- the prediction's own objects, for the label's own style (how thick, how round), which the image cannot set.

Per predicted object (26-connected, `MIN_SIZE` voxels or more):
- circles are fitted slice by slice to the label (`_fit_circle`, same limits as `fit_rings`);
- `d_image`: is there a typical vesicle wall near this object? The image profile is read along the object's circles,
  moved by up to 4 voxels and resized by up to 2, and the best match to the typical profile is kept. Distance = RMS
  over the wall offsets of robust z-scores (median, 1.4826 MAD). The reference rings go through the same search
  (leave-one-out), and the cut is their median + 3 MAD.
- `d_label`: does the label sit like a typical vesicle label, on its own image? The largest robust z-score of:
  `offset` (how far the best image circle is from the label's circle, against the reference rings' own search offsets),
  `radius` (against the reference rings' radii), `residual` and `fit_share` (against the prediction's own objects),
  `occupancy` (label profile across the wall, against the prediction's own objects). The cut is a fixed 3. The
  component that gives the maximum is kept as `reason`.
- class: `wrong` when no slice fits a circle, or `d_label` is high while `d_image` is low (a clear vesicle wall is
  there and the label does not follow it); `hard_to_see` when `d_image` is high (the image shows no clear typical wall
  near the object; the label may be right); else `typical`.

Per prediction: `atypical_share`, `wrong_share`, `hard_share`, stored as raw shares, lower is better (DIRECTION -1).

    z = normalise(image)
    ref = reference(z, rings)                 # rings: the cached candidates table
    table = describe(z, mask, ref)            # one row per object
    feats = prediction_features(table)

Constants fixed before the first run on any tomogram (2026-12-17): `CUT_LABEL = 3`, image cut = median + 3 MAD,
`MIN_RINGS = 10`, `MAD_FLOOR`, the search grid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from hack.features.cryoet_wall import CUTOFF, MAX_RESIDUAL, OFFSETS, RADIUS, _fit_circle, objects

FEATURES = ["atypical_share", "wrong_share", "hard_share"]
DIRECTION = {f: -1 for f in FEATURES}

MIN_RINGS = 10  # fewer strong rings than this: no typical wall for the tomogram, features NaN
MIN_OWN = 5  # fewer objects than this in a prediction: the own-object components are skipped
MIN_PIXELS = 40  # a slice of an object needs this many pixels to fit a circle (as fit_rings)
SLICES = 3  # fitted slices of an object used for the image profile (the central ones)
ANGLES = np.linspace(0, 2 * np.pi, 36, endpoint=False)
SHIFTS = np.arange(-4, 5, 2)  # centre moves in y and x, voxels
DRADII = np.arange(-2, 3)  # radius changes, voxels
MAD_FLOOR = {"profile": 0.05, "offset": 1.0, "radius": 1.0, "residual": 0.25, "fit_share": 0.1, "occupancy": 0.05}
CUT_LABEL = 3.0
K_MAD = 3.0

_DY, _DX, _DR = (g.ravel() for g in np.meshgrid(SHIFTS, SHIFTS, DRADII, indexing="ij"))
SEARCH_OFFSET = np.hypot(_DY, _DX) + np.abs(_DR)  # how far each search candidate is from the start circle


def robust(values: np.ndarray, floor: float, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Median and SD-equivalent MAD (1.4826 MAD), the MAD floored."""
    med = np.nanmedian(values, axis=axis)
    mad = 1.4826 * np.nanmedian(np.abs(values - np.expand_dims(med, axis)), axis=axis)
    return med, np.maximum(mad, floor)


# ---------- profiles ----------

def _search_profiles(z: np.ndarray, circles: list[tuple[int, float, float, float]]) -> np.ndarray:
    """Image profile across the wall for every search candidate: (n_candidates, len(OFFSETS)).

    `circles` holds (slice, cx, cy, r); every candidate moves all of them by the same (dy, dx, dr), and the profile is
    the mean over angles and slices.
    """
    out = np.zeros((len(_DY), len(OFFSETS)))
    count = np.zeros_like(out)
    for k, cx, cy, r in circles:
        rr = np.maximum(r + _DR, 1)[:, None, None] + OFFSETS[None, None, :]  # (cand, 1, off)
        ys = cy + _DY[:, None, None] + rr * np.sin(ANGLES)[None, :, None]  # (cand, ang, off)
        xs = cx + _DX[:, None, None] + rr * np.cos(ANGLES)[None, :, None]
        v = ndi.map_coordinates(z[k], [ys.ravel(), xs.ravel()], order=1, cval=np.nan).reshape(ys.shape)
        ok = np.isfinite(v)
        out += np.where(ok, v, 0).sum(1)
        count += ok.sum(1)
    with np.errstate(invalid="ignore"):
        return out / count


def _distance(profiles: np.ndarray, med: np.ndarray, mad: np.ndarray) -> np.ndarray:
    """RMS over offsets of the robust z-scores; profiles (..., off)."""
    return np.sqrt(np.nanmean(((profiles - med) / mad) ** 2, axis=-1))


# ---------- the reference: strong rings of the image ----------

@dataclass
class Reference:
    n_rings: int
    profile_med: np.ndarray | None = None  # typical wall profile across OFFSETS
    profile_mad: np.ndarray | None = None
    cut_image: float = np.nan
    offset: tuple[float, float] = (np.nan, np.nan)  # median, MAD of the rings' own best search offsets
    radius: tuple[float, float] = (np.nan, np.nan)  # median, MAD of the rings' radii
    d_rings: np.ndarray | None = None  # leave-one-out d_image of each ring

    @property
    def ok(self) -> bool:
        return self.profile_med is not None


def reference(z: np.ndarray, rings: pd.DataFrame) -> Reference:
    """Typical wall of this tomogram, from its strong rings (strength >= CUTOFF). Reads no label."""
    strong = rings[rings["strength"] >= CUTOFF]
    if len(strong) < MIN_RINGS:
        return Reference(len(strong))
    cands = []
    for c in strong.itertuples():
        circles = [(k, c.x, c.y, c.radius) for k in range(max(c.z - 1, 0), min(c.z + 2, z.shape[0]))]
        cands.append(_search_profiles(z, circles))
    cands = np.stack(cands)  # (ring, cand, off)
    start = cands[:, (_DY == 0) & (_DX == 0) & (_DR == 0)][:, 0]  # each ring's own profile, no search
    d, offset = np.zeros(len(strong)), np.zeros(len(strong))
    for j in range(len(strong)):
        med, mad = robust(np.delete(start, j, axis=0), MAD_FLOOR["profile"])
        dj = _distance(cands[j], med, mad)
        best = int(np.nanargmin(dj))
        d[j], offset[j] = dj[best], SEARCH_OFFSET[best]
    med, mad = robust(start, MAD_FLOOR["profile"])
    d_med, d_mad = robust(d, 0.0)
    return Reference(
        n_rings=len(strong), profile_med=med, profile_mad=mad, cut_image=float(d_med + K_MAD * d_mad),
        offset=tuple(float(x) for x in robust(offset, MAD_FLOOR["offset"])),
        radius=tuple(float(x) for x in robust(strong["radius"].to_numpy(float), MAD_FLOOR["radius"])),
        d_rings=d,
    )


# ---------- predicted objects ----------

def _fit_object(lab: np.ndarray, i: int, box: tuple[slice, ...]) -> tuple[list, int, list]:
    """Accepted circles (slice, cx, cy, r), number of slices tried, residuals of the accepted ones."""
    accepted, residuals, tried = [], [], 0
    for k, plane in enumerate(lab[box] == i):
        y, x = np.nonzero(plane)
        if len(y) < MIN_PIXELS:
            continue
        tried += 1
        cx, cy, r, res = _fit_circle(x + box[2].start, y + box[1].start)
        if RADIUS[0] < r < RADIUS[1] and res < MAX_RESIDUAL:
            accepted.append((box[0].start + k, cx, cy, r))
            residuals.append(res)
    return accepted, tried, residuals


def _occupancy(lab: np.ndarray, i: int, circles: list) -> np.ndarray:
    """Share of rays labelled with object i at each offset across the wall, mean over the fitted slices."""
    prof = []
    for k, cx, cy, r in circles:
        rr = r + OFFSETS[None]
        at = [cy + rr * np.sin(ANGLES)[:, None], cx + rr * np.cos(ANGLES)[:, None]]
        prof.append((ndi.map_coordinates(lab[k], at, order=0) == i).mean(0))
    return np.mean(prof, axis=0)


def _fallback_circles(lab: np.ndarray, i: int, box: tuple[slice, ...]) -> list:
    """A nominal circle on the central slice for an object no circle fits: centroid and equivalent radius."""
    sub = lab[box] == i
    k = int(np.argmax(sub.sum((1, 2))))
    y, x = np.nonzero(sub[k])
    r = float(np.clip(np.sqrt(len(y) / np.pi), *RADIUS))
    return [(box[0].start + k, x.mean() + box[2].start, y.mean() + box[1].start, r)]


def describe(z: np.ndarray, mask: np.ndarray, ref: Reference) -> pd.DataFrame:
    """One row per object of `mask`: geometry, d_image, d_label, reason and class."""
    lab = objects(mask)
    rows = []
    for i, box in enumerate(ndi.find_objects(lab), 1):
        if box is None:
            continue
        accepted, tried, residuals = _fit_object(lab, i, box)
        fit_fail = not accepted
        circles = accepted if accepted else _fallback_circles(lab, i, box)
        central = sorted(circles, key=lambda c: c[0])
        mid = len(central) // 2
        central = central[max(mid - SLICES // 2, 0):max(mid - SLICES // 2, 0) + SLICES]
        row = {
            "object": i, "size": int((lab[box] == i).sum()),
            "z": float(np.mean([c[0] for c in circles])), "y": float(np.median([c[2] for c in circles])),
            "x": float(np.median([c[1] for c in circles])), "radius": float(np.median([c[3] for c in circles])),
            "fit_fail": fit_fail, "fit_share": len(accepted) / max(tried, 1),
            "residual": float(np.median(residuals)) if residuals else np.nan,
            "occupancy": _occupancy(lab, i, central) if accepted else None,
            "d_image": np.nan, "offset": np.nan,
        }
        if ref.ok:
            d = _distance(_search_profiles(z, central), ref.profile_med, ref.profile_mad)
            if np.isfinite(d).any():
                best = int(np.nanargmin(d))
                row["d_image"], row["offset"] = float(d[best]), float(SEARCH_OFFSET[best])
        rows.append(row)
    table = pd.DataFrame(rows, columns=["object", "size", "z", "y", "x", "radius", "fit_fail", "fit_share",
                                        "residual", "occupancy", "d_image", "offset"])
    return _classify(table, ref)


def _classify(t: pd.DataFrame, ref: Reference) -> pd.DataFrame:
    t = t.copy()
    zs = pd.DataFrame(index=t.index)
    if ref.ok:
        zs["offset"] = (t["offset"] - ref.offset[0]) / ref.offset[1]  # one-sided: further is worse
        zs["radius"] = (t["radius"] - ref.radius[0]).abs() / ref.radius[1]
        zs.loc[t["fit_fail"], "radius"] = np.nan  # a nominal radius says nothing
    fitted = t[~t["fit_fail"]]
    if len(fitted) >= MIN_OWN:
        med, mad = robust(fitted["residual"].to_numpy(), MAD_FLOOR["residual"])
        zs["residual"] = (t["residual"] - med) / mad
        med, mad = robust(t["fit_share"].to_numpy(), MAD_FLOOR["fit_share"])
        zs["fit_share"] = (med - t["fit_share"]) / mad
        occ = np.stack(fitted["occupancy"].to_numpy())
        med, mad = robust(occ, MAD_FLOOR["occupancy"])
        zs["occupancy"] = [np.sqrt(np.mean(((o - med) / mad) ** 2)) if o is not None else np.nan
                           for o in t["occupancy"]]
    zs = zs.astype(float).clip(lower=0)
    has = zs.notna().any(axis=1)
    t["d_label"] = zs.max(axis=1, skipna=True).where(has)
    t["reason"] = zs.fillna(-1).idxmax(axis=1).where(has) if not zs.empty else None
    for c in zs:
        t[f"z_{c}"] = zs[c]
    hard = t["d_image"] > ref.cut_image
    wrong = t["fit_fail"] | ((t["d_label"] > CUT_LABEL) & ~hard)
    t["class"] = np.where(wrong, "wrong", np.where(hard, "hard_to_see", "typical"))
    t.loc[t["fit_fail"], "reason"] = "fit_fail"
    if not ref.ok:  # no typical wall: no image anchor, the classes only rest on fit_fail
        t["class"] = np.where(t["fit_fail"], "wrong", "unknown")
    return t.drop(columns="occupancy")


def prediction_features(table: pd.DataFrame, ref: Reference) -> dict[str, float]:
    """Shares of atypical, wrong and hard-to-see objects (raw shares; DIRECTION says lower is better)."""
    if not ref.ok or table.empty:
        return dict.fromkeys(FEATURES, np.nan)
    c = table["class"]
    return {"atypical_share": float((c != "typical").mean()), "wrong_share": float((c == "wrong").mean()),
            "hard_share": float((c == "hard_to_see").mean())}
