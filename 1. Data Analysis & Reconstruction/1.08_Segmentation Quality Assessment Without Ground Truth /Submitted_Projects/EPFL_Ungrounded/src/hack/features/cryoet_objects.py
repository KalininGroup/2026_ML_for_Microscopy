"""Object-level features of one cryo-ET prediction: vesicles drawn as one, and vesicles left out.

T013 and T015 found that copies with `merge_vesicles` or `remove_vesicle` score like the originals: no feature of
`cryoet_wall` reacts to them. The features here each rest on a physical prior or on the image:
- a synaptic vesicle is 45.4 +/- 2.2 nm wide (Glynn 2025), 29 voxels at 1.584 nm per voxel
  (docs/ORGANISER_ANSWERS.md). An object wider than `WIDE` = 44 voxels (1.5 x the prior, and twice
  `cryoet_wall.RADIUS[1]`, the largest circle `fit_rings` accepts) is not one vesicle: two or more drawn as one, or an
  odd shape, which the GT leaves out anyway (organiser answer);
- a slice through one vesicle is a ring, so one circle fits it; a slice through two vesicles drawn as one does not fit;
- a strong dark ring of the image with no label on it is a vesicle the prediction missed.

Nothing here reads the ground truth or the other predictions. All values are higher when better (shares and
strengths are negated), NaN where they do not apply:
- `oversized_share`: minus the share of label voxels in objects wider than `WIDE`;
- `fit_fail_share`: minus the share of object-slices (of `MIN_PIXELS` or more) where no circle fits
  (radius outside `cryoet_wall.RADIUS`, or spread above `cryoet_wall.MAX_RESIDUAL`);
- `missed_ring_strength`: minus the strength of the strongest ring candidate with no label on it; when every
  candidate has a label, minus `cryoet_wall.MIN_STRENGTH`, the weakest strength the candidates keep;
- `missed_ring_mass`: minus the sum, over uncovered candidates, of their strength above `cryoet_wall.CUTOFF`. Unlike
  the strongest ring, it moves whenever a strong ring loses its label, even if a stronger one was already missed.

    lab, objs, slices = object_table(mask)       # per object and per object-slice; also for error maps (T035)
    feats = object_features(mask, candidates)    # candidates: cryoet_wall.find_candidates, or its cache
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from hack.features.cryoet_wall import CUTOFF, MAX_RESIDUAL, MIN_STRENGTH, RADIUS, _fit_circle, covered, objects

FEATURES = ["oversized_share", "fit_fail_share", "missed_ring_strength", "missed_ring_mass"]

PRIOR = 29  # vesicle width in voxels (45.4 nm / 1.584 nm)
WIDE = 44  # voxels: 1.5 x PRIOR = 2 x RADIUS[1]
MIN_PIXELS = 40  # object-slices with fewer pixels are not fitted, as in cryoet_wall.fit_rings

SLICE_COLUMNS = ["object", "z", "pixels", "cx", "cy", "r", "residual", "width", "fits"]
OBJECT_COLUMNS = ["object", "voxels", "slices", "failed", "width", "oversized"]


def _width(x: np.ndarray, y: np.ndarray) -> float:
    """In-plane width: 2 sqrt(2) x the spread along the main axis, which is the diameter for a ring."""
    cov = np.cov(np.stack([x, y]).astype(float))
    return float(2 * np.sqrt(2) * np.sqrt(max(np.linalg.eigvalsh(cov)[-1], 0)))


def object_table(mask: np.ndarray) -> tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Label the objects (`cryoet_wall.objects`) and describe them.

    Returns `lab`, one row per object (`OBJECT_COLUMNS`: voxels, slices fitted, failed fits, width as the largest over
    its slices, oversized) and one row per object-slice (`SLICE_COLUMNS`)."""
    lab = objects(mask)
    rows = []
    for i, box in enumerate(ndi.find_objects(lab), 1):
        if box is None:
            continue
        for k, plane in enumerate(lab[box] == i):
            y, x = np.nonzero(plane)
            if len(y) < MIN_PIXELS:
                continue
            x, y = x + box[2].start, y + box[1].start
            cx, cy, r, residual = _fit_circle(x, y)
            fits = bool(RADIUS[0] < r < RADIUS[1] and residual < MAX_RESIDUAL)
            rows.append((i, box[0].start + k, len(y), cx, cy, r, residual, _width(x, y), fits))
    slices = pd.DataFrame(rows, columns=SLICE_COLUMNS)

    n = int(lab.max())
    voxels = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    objs = pd.DataFrame({"object": np.arange(1, n + 1), "voxels": voxels})
    per = slices.groupby("object").agg(slices=("fits", "size"), failed=("fits", lambda f: int((~f).sum())),
                                       width=("width", "max"))
    objs = objs.join(per, on="object")
    objs[["slices", "failed"]] = objs[["slices", "failed"]].fillna(0).astype(int)
    objs["oversized"] = objs["width"] > WIDE  # NaN width (no slice fitted) is not oversized
    return lab, objs[OBJECT_COLUMNS], slices


def missed_rings(mask: np.ndarray, candidates: pd.DataFrame) -> dict[str, float]:
    """`missed_ring_strength` and `missed_ring_mass` (both negated)."""
    missed = candidates.loc[~covered(mask, candidates), "strength"].to_numpy()
    return {"missed_ring_strength": -float(missed.max()) if len(missed) else -MIN_STRENGTH,
            "missed_ring_mass": -float(np.clip(missed - CUTOFF, 0, None).sum())}


def object_features(mask: np.ndarray, candidates: pd.DataFrame) -> dict[str, float]:
    """The four features of one prediction, higher is better."""
    _, objs, slices = object_table(mask)
    total = mask.sum()
    oversized = -float(objs.loc[objs["oversized"], "voxels"].sum() / total) if len(objs) else np.nan
    fail = -float((~slices["fits"]).mean()) if len(slices) else np.nan
    return {"oversized_share": oversized, "fit_fail_share": fail} | missed_rings(mask, candidates)
