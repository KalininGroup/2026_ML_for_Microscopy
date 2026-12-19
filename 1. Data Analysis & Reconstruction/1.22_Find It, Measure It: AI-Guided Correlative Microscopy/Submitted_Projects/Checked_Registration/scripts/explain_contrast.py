"""Task 1: how much of each channel is composition and how much is relief, per field.

Composition predictors: EDS (brass: Zn share of the Cu+Zn K-alpha counts; wire: the four element
maps); the polymer has no usable EDS contrast, so FIRE stiffness and adhesion stand in (a
mechanical contrast between the phases, not a composition measurement). Relief predictors:
slope, slope magnitude, curvature and band-limited height from the AFM topography. Every number
is scored on spatial blocks left out of the fit (``corrscope.contrast``).

What limits each number is reported with it: the same partition with the AFM-frame predictors
moved by the registration error, and with the second AFM scan as the relief source.

Run:  PYTHONPATH=src python scripts/explain_contrast.py [--stacks data/derived/stacks] [--out outputs/explain_contrast.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from corrscope import contrast, features, provenance, register

SETUP = {
    "brass": {"composition": ["eds_zn_share"], "second_afm": "afm_retrace", "composition_is": "EDS Zn share (ratio, so relief cancels)",
              "targets": ["se", "bsd_sum", "bsd_comp_saved", "bsd_d1", "bsd_d2", "bsd_slope_abs", "bsd_height_saved", "eds_total"]},
    "polymer_fine": {"composition": ["fire_stiffness", "fire_adhesion"], "second_afm": "fire_topography", "composition_is": "FIRE stiffness and adhesion (not EDS)",
                     "targets": ["se", "se_15kV", "bsd_sum", "bsd_comp_saved", "bsd_d1", "bsd_d2", "bsd_slope_abs", "bsd_height_saved", "eds_c", "eds_o", "eds_al", "eds_total"]},
    "polymer_broad": {"composition": ["fire_stiffness", "fire_adhesion"], "second_afm": "afm_retrace", "composition_is": "FIRE stiffness and adhesion (not EDS)",
                      "targets": ["se", "bsd_sum", "bsd_comp_saved", "bsd_d1", "bsd_d2", "bsd_slope_abs", "bsd_height_saved"]},
    "wire20": {"composition": ["eds_cu", "eds_nb", "eds_sn", "eds_ta"], "second_afm": "afm_repeat", "composition_is": "EDS Cu, Nb, Sn, Ta maps",
               "targets": ["se", "afm_phase"]},
}


EXTREME_Z = 4.0        # robust z of the plane-removed AFM height beyond which a pixel counts as extreme
EXTREME_MARGIN_PX = 6  # and this many pixels around it


def moved(maps: list[np.ndarray], dy: int, dx: int) -> list[np.ndarray]:
    return [register.shift_map(m, dy, dx) for m in maps]


def field(name: str, stacks: Path, smooth: float, without_extremes: bool = False) -> dict:
    ch = dict(np.load(stacks / f"{name}.npz"))
    meta = json.loads((stacks / f"{name}.json").read_text())
    setup = SETUP[name]
    excluded = 0.0
    if without_extremes:  # leave out the few places with extreme height (e.g. the inclusion on brass) and their surroundings
        height = contrast.relief_features(ch["afm"])["height"]
        extreme = ndimage.binary_dilation(np.abs(features.robust_z(height)) > EXTREME_Z, iterations=EXTREME_MARGIN_PX)
        excluded = float(extreme[np.isfinite(height)].mean())
        ch = {k: np.where(extreme, np.nan, v) for k, v in ch.items()}
    if smooth > 0:  # bring every channel to the resolution of the coarsest one
        ch = {k: features.smooth_nan(v, smooth) for k, v in ch.items()}
    comp = [ch[c] for c in setup["composition"]]
    relief = list(contrast.relief_features(ch["afm"]).values())
    relief_second = list(contrast.relief_features(ch[setup["second_afm"]]).values())
    error = int(meta["registration_px"]["afm"])
    comp_error = int(meta["registration_px"].get("eds", 0)) if meta["frame"][setup["composition"][0]] == "eds" else 0
    rows = {}
    for target in setup["targets"] + setup["composition"]:
        c = [] if target in setup["composition"] else comp
        row = contrast.partition_layouts(ch[target], c, relief)
        if "r2_both" in row:
            # AFM-frame predictors moved by the registration error in four directions. Composition that
            # sits in the AFM frame (FIRE) moves with the relief; EDS composition is moved separately.
            comp_in_afm_frame = bool(c) and meta["frame"][setup["composition"][0]] == "afm"
            row["only_relief_when_afm_moves"] = None  # a target in the AFM frame itself does not move against the AFM
            if meta["frame"][target] != "afm":
                trials = [contrast.partition_layouts(ch[target], moved(c, dy, dx) if comp_in_afm_frame else c, moved(relief, dy, dx))
                          for dy, dx in ((-error, 0), (error, 0), (0, -error), (0, error))]
                row["only_relief_when_afm_moves"] = [min(t["only_relief"] for t in trials), max(t["only_relief"] for t in trials)]
            if c and comp_error:
                trials = [contrast.partition_layouts(ch[target], moved(c, dy, dx), relief)
                          for dy, dx in ((-comp_error, 0), (comp_error, 0), (0, -comp_error), (0, comp_error))]
                row["only_composition_when_eds_moves"] = [min(t["only_composition"] for t in trials), max(t["only_composition"] for t in trials)]
            second = contrast.partition_layouts(ch[target], c, relief_second)
            row["only_relief_from_second_scan"] = second.get("only_relief")
        rows[target] = row
    return {"pixel_um": meta["pixel_um"], "smoothing_sigma_px": smooth, "share_of_afm_area_excluded_as_extreme": round(excluded, 4), "composition_predictors": setup["composition"],
            "composition_is": setup["composition_is"], "relief_predictors": "slope x, slope y, |slope|, curvature, high-passed height and plane-removed height of afm",
            "second_relief_source": setup["second_afm"], "afm_registration_error_px": error, "channels": rows}


def wire60(stacks: Path) -> dict:
    """The whole 60 um wire field has no AFM: only the composition part of SE can be stated."""
    ch = dict(np.load(stacks / "wire60.npz"))
    comp = [ch[c] for c in ("eds_cu", "eds_nb", "eds_sn", "eds_ta")]
    valid = np.isfinite(ch["se"]) & np.all([np.isfinite(c) for c in comp], axis=0)
    fold, edge = contrast.block_folds(valid)
    return {"se_explained_by_eds_held_out_r2": round(contrast.held_out_r2(comp, ch["se"], fold, edge, valid), 4), "pixels": int(valid.sum())}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stacks", type=Path, default=Path("data/derived/stacks"))
    parser.add_argument("--out", type=Path, default=Path("outputs/explain_contrast.json"))
    args = parser.parse_args()
    result: dict = {}
    for name in SETUP:
        result[name] = field(name, args.stacks, 0.0)
        result[f"{name}_without_extremes"] = field(name, args.stacks, 0.0, without_extremes=True)
    result["brass_at_eds_resolution"] = field("brass", args.stacks, 2.0)  # EDS pixel = 4 stack pixels
    result["brass_at_eds_resolution_without_extremes"] = field("brass", args.stacks, 2.0, without_extremes=True)
    result["wire60_whole_field"] = wire60(args.stacks)
    result["provenance"] = provenance.collect({"script": "scripts/explain_contrast.py", "stacks": str(args.stacks)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    for name, res in result.items():
        if "channels" not in res:
            print(name, json.dumps(res) if name != "provenance" else "")
            continue
        print(f"\n{name}  (composition: {res['composition_is']}; pixel {res['pixel_um']} um; smoothing {res['smoothing_sigma_px']} px; "
              f"excluded as extreme {res['share_of_afm_area_excluded_as_extreme']})")
        print(f"{'channel':17s} {'pixels':>6s} {'comp':>6s} {'relief':>6s} {'both':>6s} {'only_c':>6s} {'only_r':>6s} | only_r over layouts | fit: comp relief both "
              "| only_r if AFM moves / 2nd scan | only_c if EDS moves")
        for target, r in res["channels"].items():
            if "r2_both" not in r:
                print(f"{target:17s} {r['pixels']:6d}  {r.get('note')}")
                continue
            print(f"{target:17s} {r['pixels']:6d} {r['r2_composition']:6.3f} {r['r2_relief']:6.3f} {r['r2_both']:6.3f} {r['only_composition']:6.3f} "
                  f"{r['only_relief']:6.3f} | {r['only_relief_range']} | {r['fit_r2_composition']:6.3f} {r['fit_r2_relief']:6.3f} {r['fit_r2_both']:6.3f} "
                  f"| {r['only_relief_when_afm_moves']} / {r['only_relief_from_second_scan']} | {r.get('only_composition_when_eds_moves', '')}")


if __name__ == "__main__":
    main()
