"""Survey-only ranking and an auditable feature breakdown for each eligible tile."""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.stats import rankdata

from common import BUDGET, TILE
from select_plans import rankings as historical_rankings

CONTROLS = ("local_only", "cu_relief", "cu_zn", "uniform", "no_quadrants", "strong_fill",
            "morphology_only")
DEVELOPMENT_POLICIES = ("blend", "conjunction", "scale_consensus", "blend_no_quality",
                        "blend_no_chemistry_conflict")


def percentile(values):
    count = len(values)
    if not count:
        return np.array([], dtype=float)
    return (rankdata(values, method="average") - .5) / count


def chemistry(cu, zn):
    cu_rank, inverse_zn_rank = percentile(cu), percentile(-np.asarray(zn))
    agreement = (cu_rank + inverse_zn_rank) / 2
    conflict = np.abs(cu_rank - inverse_zn_rank)
    return agreement, conflict


def filtered(array, support, width):
    weights = gaussian_filter(support.astype(float), width, mode="reflect")
    local = gaussian_filter(np.where(support, array, 0.), width, mode="reflect")
    return np.divide(local, weights, out=np.zeros_like(local), where=weights > .10)


def morphology(quadrants, support):
    ne, nw, se, sw = quadrants
    total = ne + nw + se + sw
    good = support & np.isfinite(quadrants).all(axis=0) & (total > 1.e-9)
    if good.sum() < TILE*TILE//2:
        return 0., 0., 0., float(good.mean()), True
    u = np.divide(ne+se-nw-sw, total, out=np.zeros_like(total), where=good)
    v = np.divide(se+sw-ne-nw, total, out=np.zeros_like(total), where=good)
    parity = np.divide(nw+se-ne-sw, total, out=np.zeros_like(total), where=good)
    fine = TILE / 32
    coarse = TILE / 12
    bu = filtered(u, good, fine) - filtered(u, good, coarse)
    bv = filtered(v, good, fine) - filtered(v, good, coarse)
    bp = filtered(parity, good, fine) - filtered(parity, good, coarse)
    strength = float(np.percentile(np.hypot(bu, bv)[good], 75))
    # A true gradient has approximately matching mixed derivatives. The parity
    # channel responds to detector interaction rather than either first-order tilt.
    cross = good[1:-1, 1:-1] & good[2:, 1:-1] & good[:-2, 1:-1] & good[1:-1, 2:] & good[1:-1, :-2]
    if cross.sum() < TILE:
        return strength, 0., 0., float(good.mean()), True
    dy_u = (bu[2:, 1:-1] - bu[:-2, 1:-1]) / 2
    dx_v = (bv[1:-1, 2:] - bv[1:-1, :-2]) / 2
    curl = float(np.percentile(np.abs(dx_v-dy_u)[cross], 75) / max(strength, 1.e-6))
    cross_response = float(np.percentile(np.abs(bp)[good], 75) / max(strength, 1.e-6))
    return strength, curl, cross_response, float(good.mean()), False


def features(arrays, public_tiles):
    # Context comes from the allowed raster channels and the fixed common tile
    # population. Cluster IDs, case names and draw seeds are absent here.
    rows = tuple(public_tiles)
    if not rows:
        return {}, {}
    combined, conflict = chemistry([r["median_cu_au"] for r in rows],
                                   [r["median_zn_au"] for r in rows])
    chemistry_score = combined - .20 * conflict
    supported = arrays.get("survey_support", np.ones_like(arrays["cu"], dtype=bool))
    descriptors = []
    for row in rows:
        region = np.s_[row["y0"]:row["y1"], row["x0"]:row["x1"]]
        q = np.stack([arrays[name][region] for name in ("ne", "nw", "qse", "sw")])
        descriptors.append(morphology(q, supported[region]))
    strength, curl, parity, support, failed = (np.asarray(column) for column in zip(*descriptors))
    strength_pct = percentile(strength)
    height_pct = percentile([r["quadrant_height_iqr_proxy"] for r in rows])
    # High incompatibility reduces how much morphology contributes. It cannot
    # remove a box from the common risk set.
    incompatibility = np.where(failed, 1., .55 * percentile(curl) + .45 * percentile(parity))
    morphology_score = np.where(failed, .5, strength_pct)
    penalty = .12 * morphology_score * incompatibility
    scores = {
        "no_quadrants": chemistry_score,
        "strong_fill": np.array([.5*r["cu_excess"] + .25*r["cu"] + .25*r["relief"] for r in rows]),
        "morphology_only": height_pct,
        "blend": .60*chemistry_score + .40*morphology_score - penalty,
        "conjunction": chemistry_score**.60 * morphology_score**.40 - penalty,
        "scale_consensus": .60*chemistry_score + .20*morphology_score + .20*height_pct - penalty,
        "blend_no_quality": .60*chemistry_score + .40*morphology_score,
        "blend_no_chemistry_conflict": .60*combined + .40*morphology_score - penalty,
    }
    notes = {}
    for i, row in enumerate(rows):
        notes[row["tile"]] = dict(
            chemistry_consensus=float(combined[i]), eds_disagreement=float(conflict[i]),
            chemistry_score=float(chemistry_score[i]), banded_slope=float(strength[i]),
            banded_slope_percentile=float(morphology_score[i]), height_iqr_percentile=float(height_pct[i]),
            relative_curl=float(curl[i]) if not failed[i] else None,
            relative_parity=float(parity[i]) if not failed[i] else None,
            detector_valid_fraction=float(support[i]), detector_geometry_fallback=bool(failed[i]),
            morphology_penalty=float(penalty[i]),
        )
    mapped = {name: {r["tile"]: float(vector[i]) for i, r in enumerate(rows)}
              for name, vector in scores.items()}
    return mapped, notes


def full_plan(scores):
    order = sorted(scores, key=lambda tile: (-scores[tile], tile))
    selected = order[:BUDGET]
    return dict(ranked=order, scores=scores, rejected={},
                slots=selected + [None]*(BUDGET-len(selected)))


def score_survey(arrays, uniform_key, decision=None):
    old = historical_rankings(arrays, uniform_key)
    public_fields = ("tile", "x0", "x1", "y0", "y1", "median_cu_au", "median_zn_au",
                     "quadrant_height_iqr_proxy", "cu_excess", "cu", "relief")
    population = set(old["common_eligible"])
    tiles = [{k: r[k] for k in public_fields} for r in old["original"]["tiles"]
             if r["tile"] in population]
    scores, notes = features(arrays, tiles)
    for method in CONTROLS[4:]:
        old["methods"][method] = full_plan(scores.get(method, {}))
    if decision is None:
        for method in DEVELOPMENT_POLICIES:
            old["methods"][method] = full_plan(scores.get(method, {}))
    else:
        old["methods"]["candidate"] = full_plan(scores.get(decision, {}))
    old["survey_features"] = notes
    return old

