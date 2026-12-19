"""Experimental designs and identifiability analysis for challenge 2.4.

A *setting* is a command state. An *acquisition* is an image taken at that state;
the distinction matters because Fisher's 37/69/87 reference settings do not imply
that every observable can be measured from one real image.

Reference designs exactly reproduce ``identifiability.default_design``. Optional
specimen-out, high-tension and hysteresis acquisitions are proposals to validate,
not part of the organisers' reference analysis.
"""
from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np

from mlm3.column_oracle.identifiability import default_design, fisher

# Public control ranges and element names, exactly as stated in the official
# challenge statement (titan_column_L1/README.md).  They are duplicated here
# on purpose: the production code must not import the oracle's internal
# module, only the public API of the official harness (info, elements,
# nominal, hidden_parameters, set_lens, set_deflector, set_specimen,
# set_ht_offset, reset, acquire, state) and the organisers' own identifiability
# helpers.
LENS_RANGE = (0.0, 2.0)                  # lens excitation, relative to the nominal design
DEFLECTOR_RANGE = 10.0                   # deflector command units, +/- 10
HT_OFFSET_RANGE_V = 20.0                 # high-tension offset, +/- 20 V
LENSES_ALL = (
    "c1_lens", "c2_lens", "c3_lens", "mini_condenser", "objective_lens",
    "diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2",
)
DEFLECTORS_ALL = (
    "gun_deflector", "beam_deflector_upper", "beam_deflector_lower",
    "image_deflector_upper", "image_deflector_lower",
)
# What is hidden at each level (public challenge description).
LEVELS = {
    "L1": {"lenses": ("diffraction_lens", "intermediate_lens",
                      "projector_lens_1", "projector_lens_2"),
           "deflectors": ("image_deflector_upper", "image_deflector_lower")},
    "L2": {"lenses": ("c3_lens", "mini_condenser", "objective_lens",
                      "diffraction_lens", "intermediate_lens",
                      "projector_lens_1", "projector_lens_2"),
           "deflectors": ("beam_deflector_upper", "beam_deflector_lower",
                          "image_deflector_upper", "image_deflector_lower")},
    "L3": {"lenses": LENSES_ALL, "deflectors": DEFLECTORS_ALL},
}

HERE = Path(__file__).resolve().parent
REFERENCE_DIR = HERE / "reference"
OUTPUT_DIR = HERE / "outputs"
BINNINGS = {1, 2, 4, 8, 16}


def reference_design(level: str, rich: bool = True) -> list[dict]:
    """Return an independent copy of the official minimal or rich design."""
    _check_level(level)
    return copy.deepcopy(default_design(level, rich=rich))


def _commands(lens: dict | None = None, deflector: dict | None = None) -> dict:
    return {"lens": lens or {}, "deflector": deflector or {}}


def _label(commands: dict) -> str:
    lens = ", ".join(f"{n}={v:g}" for n, v in commands["lens"].items())
    defs = ", ".join(f"{n}=({v[0]:g},{v[1]:g})" for n, v in commands["deflector"].items())
    return "; ".join(x for x in (lens, defs) if x) or "nominal"


def _shot(setting_id: str, index: int, specimen: bool, ht: float,
          exposure_s: float, binning: int, purpose: str) -> dict:
    return {
        "id": f"{setting_id}-a{index}",
        "specimen": specimen,
        "ht_offset_V": float(ht),
        "exposure_s": float(exposure_s),
        "binning": int(binning),
        "purpose": purpose,
    }


def _hysteresis_settings(level: str, exposure_s: float, binning: int,
                         specimen_out: bool) -> list[dict]:
    """Two final acquisitions per lens, differing only in that lens' direction.

    Before each pair all lenses are driven 0.9 -> 1.0, so every lens starts in
    the increasing-field state. The target then follows 0.9 -> 1.0 or
    1.1 -> 1.0. Intermediate path states issue no acquisitions.
    """
    settings = []
    for i, target in enumerate(LEVELS[level]["lenses"]):
        for direction, intermediate in ((1, 0.9), (-1, 1.1)):
            sid = f"{level}-hyst-{target}-{direction:+d}"
            path = [
                _commands({n: 0.9 for n in LENSES_ALL}),
                _commands({n: 1.0 for n in LENSES_ALL}),
                _commands({target: intermediate}),
            ]
            shots = [_shot(sid, 0, True, 0.0, exposure_s, binning, "hysteresis_probe")]
            if specimen_out:
                shots.append(_shot(sid, 1, False, 0.0, exposure_s, binning, "hysteresis_beam"))
            settings.append({
                "id": sid,
                "kind": "hysteresis_probe",
                "label": f"{target}: {intermediate:g} -> 1.0; direction {direction:+d}",
                "reset_before": True,
                "path": path,
                "commands": _commands({target: 1.0}),
                "metadata": {"target_lens": target, "final_direction": direction},
                "acquisitions": shots,
            })
    return settings


def build_plan(level: str, rich: bool = True, specimen_out: bool = False,
               ht_probe: bool = False, hysteresis_pairs: bool = False,
               exposure_s: float = 0.01, binning: int = 4) -> dict:
    """Build a serialisable acquisition plan without contacting an oracle."""
    _check_level(level)
    if hysteresis_pairs and level != "L3":
        raise ValueError("hysteresis pairs only apply to L3")
    if exposure_s <= 0 or binning not in BINNINGS:
        raise ValueError("exposure_s must be positive and binning must be 1, 2, 4, 8 or 16")

    settings = []
    for i, commands in enumerate(reference_design(level, rich)):
        sid = f"{level}-ref-{i:03d}"
        shots = [_shot(sid, 0, True, 0.0, exposure_s, binning, "reference_grating")]
        if specimen_out:
            shots.append(_shot(sid, 1, False, 0.0, exposure_s, binning, "reference_beam"))
        if ht_probe and i == 0:
            for ht in (-HT_OFFSET_RANGE_V, HT_OFFSET_RANGE_V):
                shots.append(_shot(sid, len(shots), True, ht, exposure_s, binning, "ht_chromatic_probe"))
        settings.append({
            "id": sid,
            "kind": "reference",
            "label": _label(commands),
            "reset_before": True,
            "path": [],
            "commands": commands,
            "metadata": {"reference_index": i},
            "acquisitions": shots,
        })

    if hysteresis_pairs:
        settings.extend(_hysteresis_settings(level, exposure_s, binning, specimen_out))

    plan = {
        "schema_version": 1,
        "level": level,
        "base_design": "rich" if rich else "minimal",
        "options": {
            "specimen_out": specimen_out,
            "ht_probe": ht_probe,
            "hysteresis_pairs": hysteresis_pairs,
        },
        "acquisition_defaults": {"exposure_s": float(exposure_s), "binning": int(binning)},
        "n_reference_settings": len(reference_design(level, rich)),
        "settings": settings,
    }
    plan["n_settings"] = len(settings)
    plan["n_acquisitions"] = sum(len(s["acquisitions"]) for s in settings)
    validate_plan(plan)
    return plan


def prepare_setting(column: Any, setting: dict) -> None:
    """Apply a setting's public commands, including its non-acquired history.

    This function never acquires an image and never accesses hidden truth.
    """
    if setting.get("reset_before", True):
        column.reset()
    for commands in [*setting.get("path", []), setting["commands"]]:
        for name, value in commands.get("lens", {}).items():
            column.set_lens(name, value)
        for name, (x, y) in commands.get("deflector", {}).items():
            column.set_deflector(name, x, y)


def fisher_commands(plan: dict) -> list[dict]:
    """Return only reference commands accepted by ``identifiability.fisher``."""
    return [copy.deepcopy(s["commands"]) for s in plan["settings"] if s["kind"] == "reference"]


def load_reference_analysis(level: str) -> dict:
    _check_level(level)
    return json.loads((REFERENCE_DIR / f"identifiability_{level}.json").read_text())


def reference_verdicts(level: str) -> dict[str, str]:
    """Return the bundled well/coarse/not map for the official rich design."""
    return {row["parameter"]: row["verdict"] for row in load_reference_analysis(level)["rows"]}


def analysis_summary(analysis: dict) -> dict:
    rows = analysis["rows"]
    ratios = [float(r["ratio"]) for r in rows]
    return {
        "n_settings": analysis["n_settings"],
        "n_parameters": len(rows),
        "verdicts": dict(Counter(r["verdict"] for r in rows)),
        "median_ratio": median(ratios),
        "max_ratio": max(ratios),
    }


def run_analysis(level: str, rich: bool = True, verbose: bool = False) -> dict:
    """Recompute Fisher for an official design; no images or truth are used."""
    return fisher(level, design=reference_design(level, rich), verbose=verbose)


def save_json(data: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_json_default) + "\n")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def _check_level(level: str) -> None:
    if level not in LEVELS:
        raise ValueError(f"level must be one of {', '.join(LEVELS)}")


def _validate_commands(commands: dict) -> None:
    for name, value in commands.get("lens", {}).items():
        if name not in LENSES_ALL or not LENS_RANGE[0] <= value <= LENS_RANGE[1]:
            raise ValueError(f"invalid lens command: {name}={value}")
    for name, values in commands.get("deflector", {}).items():
        if name not in DEFLECTORS_ALL or len(values) != 2 or any(abs(v) > DEFLECTOR_RANGE for v in values):
            raise ValueError(f"invalid deflector command: {name}={values}")


def validate_plan(plan: dict) -> None:
    """Validate schema essentials and every public command in a plan."""
    _check_level(plan["level"])
    ids = set()
    for setting in plan["settings"]:
        if setting["id"] in ids:
            raise ValueError(f"duplicate setting id: {setting['id']}")
        ids.add(setting["id"])
        _validate_commands(setting["commands"])
        for commands in setting.get("path", []):
            _validate_commands(commands)
        if setting["kind"] == "hysteresis_probe" and plan["level"] != "L3":
            raise ValueError("hysteresis probe outside L3")
        for shot in setting["acquisitions"]:
            if shot["id"] in ids:
                raise ValueError(f"duplicate acquisition id: {shot['id']}")
            ids.add(shot["id"])
            if abs(shot["ht_offset_V"]) > HT_OFFSET_RANGE_V:
                raise ValueError("HT offset outside public range")
            if shot["exposure_s"] <= 0 or shot["binning"] not in BINNINGS:
                raise ValueError("invalid acquisition parameters")
    expected = sum(len(s["acquisitions"]) for s in plan["settings"])
    if plan["n_settings"] != len(plan["settings"]) or plan["n_acquisitions"] != expected:
        raise ValueError("plan counts do not match its contents")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", required=True, choices=LEVELS)
    parser.add_argument("--minimal", action="store_true", help="use the minimal reference design")
    parser.add_argument("--specimen-out", action="store_true", help="add a specimen-out image per setting")
    parser.add_argument("--ht-probe", action="store_true", help="add +/-20 V acquisitions at nominal")
    parser.add_argument("--hysteresis-pairs", action="store_true", help="L3: add controlled direction pairs")
    parser.add_argument("--exposure", type=float, default=0.01)
    parser.add_argument("--binning", type=int, default=4, choices=sorted(BINNINGS))
    parser.add_argument("--fisher", action="store_true", help="recompute Fisher for the selected design")
    parser.add_argument("--compare-designs", action="store_true", help="recompute minimal and rich Fisher")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--analysis-output", type=Path)
    args = parser.parse_args(argv)

    rich = not args.minimal
    variant = "rich" if rich else "minimal"
    output = args.output or OUTPUT_DIR / f"design_{args.level}_{variant}.json"
    plan = build_plan(args.level, rich, args.specimen_out, args.ht_probe,
                      args.hysteresis_pairs, args.exposure, args.binning)
    save_json(plan, output)

    reference = load_reference_analysis(args.level)
    print(f"Plan: {plan['n_reference_settings']} reference settings, "
          f"{plan['n_settings']} total settings, {plan['n_acquisitions']} acquisitions")
    print(f"Bundled rich Fisher reference: {analysis_summary(reference)}")
    print(f"Saved plan: {output}")

    if args.fisher or args.compare_designs:
        variants = (False, True) if args.compare_designs else (rich,)
        analyses = {}
        for is_rich in variants:
            name = "rich" if is_rich else "minimal"
            print(f"Computing Fisher: {name} ...", flush=True)
            analyses[name] = run_analysis(args.level, is_rich, verbose=True)
            print(f"{name}: {analysis_summary(analyses[name])}")
        result = {"level": args.level, "analyses": analyses,
                  "summaries": {k: analysis_summary(v) for k, v in analyses.items()}}
        analysis_output = args.analysis_output or OUTPUT_DIR / f"fisher_{args.level}.json"
        save_json(result, analysis_output)
        print(f"Saved analysis: {analysis_output}")


if __name__ == "__main__":
    main()
