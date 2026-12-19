"""Calibrate the measurement operator against the public nominal column.

``measure.py`` turns a camera image into observables (centroid, grating period,
direction).  Those numbers are *not* the same as the forward model's
``observables()``: the period we read is an average over the three grating
periods that fit in the illuminated disc, the centroid is an image centroid
rather than the chief ray, and so on.  The difference is a bias that depends on
the column, not on the hidden parameters alone.

This script estimates that bias the only legitimate way: it simulates an image
with the **public nominal model** at every setting of a run, pushes it through
the very same ``measure.py`` code, and records what the estimator reports.  The
fit then uses

    residual(setting) = measured_raw(setting) - simulated_nominal(setting)

so the measurement operator cancels to first order in the hidden parameters.
Nothing here reads hidden truth: only ``NominalModel`` (the public forward
model) and our own images are used, so the same file works on the evaluation
server.

Example:

    source activate.sh
    python calibrate.py --run outputs/run_L1_seed3 \\
        --output outputs/calibration_L1_seed3.json
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from mlm3.column_oracle.identifiability import NominalModel

import measure

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
SCHEMA_VERSION = 1
DEFAULT_SEEDS = (104729, 130363, 155921)


# --------------------------------------------------------------------- helpers


def apply_commands(model: NominalModel, commands: dict) -> None:
    model.reset()
    for name, value in (commands.get("lens") or {}).items():
        model.set_lens(name, value)
    for name, value in (commands.get("deflector") or {}).items():
        model.set_deflector(name, *value)


def model_observables(model: NominalModel, commands: dict,
                      ht_offset_V: float = 0.0) -> dict[str, float]:
    """The forward model's own definition of the observables of a setting."""
    apply_commands(model, commands)
    model.specimen_in = True
    model.ht_offset_V = float(ht_offset_V)
    y, _ = model.observables()
    return {
        "log_magnification": float(y[9]),
        "rotation_rad": float(y[10]),
        "beam_cam_m": [float(y[4]), float(y[5])],
        "log_radius_spec": float(y[6]),
        "log_convergence": float(y[7]),
        "log_spot_cam": float(y[8]),
        "defocus": float(y[11]),
    }


def image_observables(image: np.ndarray, pixel_size_m: float, *,
                      ensemble: bool = False) -> dict[str, Any] | None:
    """What ``measure.py`` reports for one image (same code as the real run)."""
    beam = measure.beam_centroid(image, pixel_size_m)
    if beam is None:
        return None
    lattice = measure.measure_lattice(image, pixel_size_m, ensemble=ensemble)
    if not lattice.get("ok"):
        return None
    period_px = lattice["period_m"] / pixel_size_m
    radius = measure.envelope_radius(image, pixel_size_m, period_px)
    return {
        "log_magnification": math.log(lattice["magnification"]),
        "angle_deg": lattice["angle_deg"],
        "beam_cam_m": beam["beam_cam_m"],
        "envelope_radius_m": radius,
        "counts": float(beam["counts"]),
        "flags": list(lattice.get("flags", [])),
    }


def median_dicts(items: list[dict]) -> dict:
    """Element-wise median of a list of flat dictionaries (lists of str kept as-is)."""
    out: dict[str, Any] = {}
    for key in items[0]:
        values = [d[key] for d in items if d.get(key) is not None]
        if not values:
            out[key] = None
            continue
        non_empty = [v for v in values if v]
        probe = non_empty[0] if non_empty else values[0]
        if isinstance(values[0], str):
            out[key] = values[0]
        elif isinstance(probe, list) and probe and isinstance(probe[0], str):
            seen: list[str] = []
            for v in values:
                for item in v:
                    if item not in seen:
                        seen.append(item)
            out[key] = seen
        elif isinstance(values[0], list):
            width = len(max(values, key=len))
            out[key] = [float(np.median([v[i] for v in values if len(v) > i]))
                        for i in range(width)]
        else:
            out[key] = float(np.median(values))
    return out


def unwrap_simulated_angles(settings: list[dict],
                             reference_deg: float | None = None) -> None:
    """Put simulated angles on the same 90-degree branch as the real run.

    When the real first valid angle is available, it is the mandatory branch
    reference.  This remains true even if the first simulated setting failed
    to calibrate.  Without that reference, the first valid simulation is used
    as a fallback for standalone calibration.
    """
    valid = [(i, float(item["simulated"]["angle_deg"]))
             for i, item in enumerate(settings)
             if item.get("simulated", {}).get("angle_deg") is not None]
    if not valid:
        return
    if reference_deg is None:
        unwrapped = measure.unwrap_angles([angle for _, angle in valid])
    else:
        unwrapped = [measure.unwrap_angle_about(angle, float(reference_deg))
                     for _, angle in valid]
    for (index, _), angle in zip(valid, unwrapped):
        simulated = settings[index]["simulated"]
        simulated["angle_deg"] = float(angle)
        flags = list(simulated.get("flags") or [])
        if abs(measure.canonical_angle(float(angle))) > 40.0:
            if "near_branch" not in flags:
                flags.append("near_branch")
        simulated["flags"] = flags


# ---------------------------------------------------------------------- main


def calibrate(run_dir: Path, *, seeds: tuple[int, ...] = DEFAULT_SEEDS,
              level: str | None = None, quiet: bool = False,
              params: dict[tuple[str, str], float] | None = None,
              angle_reference_deg: float | None = None,
              ensemble: bool = False) -> dict[str, Any]:
    """Simulate every setting of a run and run ``measure.py`` on the images.

    ``params`` moves the hidden parameters of the public model away from their
    nominal values (used by the fit to recalibrate at its current guess).  The
    call also drops the transfer maps that ``ColumnOracle.__init__`` caches
    before ``NominalModel`` replaces the hidden values, which would otherwise
    make the nominal setting simulate a different column.

    ``ensemble`` selects the extraction operator applied to the *simulated*
    images.  It has to match the operator that produced the real observables
    document, otherwise the de-biasing in ``fit.build_target`` subtracts a
    different operator's bias and leaves a systematic offset in the target.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text())
    level = level or manifest.get("level") or "L1"
    model = NominalModel(level)
    model.set_params(dict(params or {}))
    model.specimen_in = True

    settings = []
    for i, record in enumerate(manifest.get("images", [])):
        commands = record.get("commands", {})
        model.ht_offset_V = float(record.get("ht_offset_V") or 0.0)
        y_model = model_observables(model, commands)

        runs = []
        for k, seed in enumerate(seeds):
            out = model.acquire(exposure_s=float(record.get("exposure_s") or 0.01),
                                binning=int(record.get("binning") or 4),
                                seed=seed + 97 * i)
            got = image_observables(out["image"].astype(float), out["pixel_size_m"],
                                    ensemble=ensemble)
            if got is not None:
                runs.append(got)
        if not runs:
            if not quiet:
                print(f"{record.get('shot_id')}: calibration failed")
            continue
        m_sim = median_dicts(runs)
        settings.append({
            "shot_id": record.get("shot_id"),
            "setting_id": record.get("setting_id"),
            "label": record.get("label"),
            "commands": commands,
            "n_sim": len(runs),
            "model": y_model,
            "simulated": m_sim,
        })
        if not quiet:
            dm = m_sim["log_magnification"] - y_model["log_magnification"]
            print(f"{record.get('shot_id')}: M_sim={math.exp(m_sim['log_magnification']):7.1f} "
                  f"M_model={math.exp(y_model['log_magnification']):7.1f} "
                  f"bias={100 * (math.exp(dm) - 1):+6.2f}%  "
                  f"flags={m_sim['flags']}")

    unwrap_simulated_angles(settings, angle_reference_deg)

    return {
        "schema_version": SCHEMA_VERSION,
        "run": str(run_dir.resolve()),
        "level": level,
        "seed": manifest.get("seed"),
        "plan_digest": manifest.get("plan_digest"),
        "calibration_seeds": list(seeds),
        "extraction_mode": "ensemble_12" if ensemble else "fast_single",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_settings": len(settings),
        "settings": settings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_SEEDS),
                        help="number of simulated images per setting")
    parser.add_argument("--ensemble", action="store_true",
                        help="extract with the 12-variant ensemble operator "
                             "(must match the real observables document)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    seeds = DEFAULT_SEEDS[: max(1, args.seeds)]
    document = calibrate(args.run, seeds=seeds, quiet=args.quiet,
                         ensemble=args.ensemble)
    output = args.output or OUTPUT_DIR / f"calibration_{args.run.name}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")
    print(f"Settings calibrated: {document['n_settings']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
