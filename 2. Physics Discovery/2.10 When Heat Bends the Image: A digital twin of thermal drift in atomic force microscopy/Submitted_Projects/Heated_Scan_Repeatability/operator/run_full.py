"""Offline scan report and a calibration-gated check of repeat-scan thermal carryover."""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TWIN = ROOT / "background" / "twin"
CYCLES = ROOT / "cycles"
MARKER = ROOT / "marker-reader"
sys.path.insert(0, str(HERE))
if __name__ == "__main__":
    sys.dont_write_bytecode = True

import forms16 as forms
from forms16 import require


def _module(key, file):
    require(file.is_file() and not file.is_symlink(),
            f"Missing local component {file.name}. Keep the entire application folder together.")
    spec = importlib.util.spec_from_file_location(key, file)
    require(spec is not None and spec.loader is not None, f"Cannot import {file.name}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[key] = module
    spec.loader.exec_module(module)
    return module


def _dependencies():
    """Import the original solver and proof routines using the staged layout."""
    require(__debug__, "Keep Python assertions enabled")
    report = _module("_afm_report", TWIN / "run.py")
    core = report.twin
    require(Path(core.__file__).resolve().parent == (TWIN/"replay"/"software").resolve(),
            "Unexpected twin module location")
    report.check_replay()
    reset = _module("_afm_reset", CYCLES / "reset_bound.py")
    robust = _module("_afm_robust", CYCLES / "robust_bound.py")
    return report, reset, robust


def _geometry(twin, heater, check_only):
    """Use the archived parser, fixed surface pitch, and actual first sample time."""
    data = twin.bytes_at(heater, 32_000)
    program = twin.programme(data)
    end = int(program[-1, 0])
    raster = twin.INPUT / "raster.csv"
    require(check_only or end >= 256,
            "A full scan needs at least 256 seconds of heater history. "
            "Use --check-only to check an earlier program endpoint.")
    # The check concerns the next standard raster. A shorter, preceding
    # heating episode is valid input to a check without a forward scan.
    times = twin.trajectory(twin.bytes_at(raster, 8_000_000), 256, 16.)
    first = float(times.min())
    require(times.shape == (128, 128) and abs(first-96.0041015625) < 1.e-10,
            "The staged raster does not match the supported 128 by 128 timing")
    return end, first, twin.digest(data)


def _factors(twin, reset, robust, model, sites, first):
    net = twin.apparatus()
    rates, modes, _ = twin.modes(net)
    names = list(twin.CORNERS)
    ids = [twin.CORNERS[k] for k in sites]
    lags = twin.LAG[[names.index(k) for k in sites]]
    if model == "nominal":
        proof = reset.stage_sensor_factors(net, rates, modes, ids, lags, first)
        slow = rates[0]
    elif model == "box5":
        proof = robust.robust_factors(net, rates, modes, ids, lags, first,
                                      mechanical=.05, source_fraction=.05,
                                      rate_range=(.95, 1.05))
        slow = proof["slow_rate_per_s"]
    else:
        raise ValueError("Unknown calibration class")
    gains = tuple(float(g) for g in proof["upper_nm_per_K"])
    require(len(gains) == len(sites) and all(math.isfinite(g) and g > 0 for g in gains)
            and math.isfinite(slow) and slow > 0, "The selected model has no finite usable bound")
    return gains, tuple(map(float, lags)), float(slow)


def _checks(args, base, series, gains, lags, slow, reset):
    """Replay 1 Hz decisions only after the final programmed ambient knot.

    Each selected probe is evaluated by the original monitor. The minimum is
    allowed only with simultaneous one-sided error coverage across all ticks.
    """
    end = base["heater_end_s"]
    error = args.error_mK / 1000.
    previous = [None]*len(series.sites)
    origin = [None]*len(series.sites)
    for tick, rises in zip(series.times, series.rise_K, strict=True):
        if tick < end:
            continue
        for i, (name, gain, lag, rise) in enumerate(zip(series.sites, gains, lags, rises, strict=True)):
            direct = gain*(rise+error)
            bound = reset.update_stage_bound([gain], [rise], error, previous_nm=previous[i],
                                             slow_rate=slow, elapsed_s=1.)
            require(math.isfinite(bound) and math.isfinite(direct),
                    f"No finite bound for {name} at {tick} s")
            if previous[i] is None or bound == direct:
                origin[i] = tick
            previous[i] = bound
            met = bound <= args.tolerance_nm
            yield dict(time_s=tick, wait_s=tick-end, sensor=name, lag_s=lag,
                       rise_K=rise, upper_K=rise+error, gain_nm_per_K=gain,
                       limit_K=args.tolerance_nm/gain, direct_nm=direct,
                       bound_nm=float(bound), source_s=origin[i], meets_tolerance=met)


def decision(args, report, reset, robust, series, end, first, heater_hash):
    """Produce one current recommendation, including specific reasons to decline."""
    reasons = forms.blockers(args, series, end)
    if series and not args.example and series.digest == hashlib.sha256(
            (forms.EXAMPLES/"readings.csv").read_bytes()).hexdigest():
        reasons.append("The bundled thermometer file is synthetic. Use --example to explore it.")
    info = dict(format="repeat-check-1", model=args.model, basis=args.basis,
                measured_sites=list(series.sites) if series else [],
                synthetic_example=args.example,
                calibration_confirmed=bool(args.confirm_calibration and not args.example),
                tolerance_nm=args.tolerance_nm, total_error_mK=args.error_mK,
                heater_end_s=end, first_exposure_after_restart_s=first,
                heater_sha256=heater_hash, readings_sha256=series.digest if series else None,
                last_observation_s=series.times[-1] if series else None,
                first_observed_s=None, minimum_bound_nm=None, witness=None, sensors=[],
                reasons=reasons, status="WITHHOLD",
                recommendation="Withhold the reset recommendation. Resolve the stated limits first.",
                target="Maximum model XYZ carryover at matched exposures versus a cold start.",
                scope="Offline only. No instrument action or hardware safety certification.")
    if reasons:
        return info, []
    gains, lags, slow = _factors(report.twin, reset, robust, args.model, series.sites, first)
    history = list(_checks(args, info, series, gains, lags, slow, reset))
    current = history[-len(series.sites):]
    best = min(current, key=lambda row: row["bound_nm"])
    eligible = next((row["time_s"] for row in history if row["meets_tolerance"]), None)
    info.update(minimum_bound_nm=best["bound_nm"], first_observed_s=eligible,
                extra_wait_observed_s=best["wait_s"], witness=best["sensor"],
                witness_tick_s=best["source_s"], sensors=current, slow_rate_per_s=slow)
    if best["meets_tolerance"]:
        info.update(status="MODEL_SUPPORTS_RESET",
                    recommendation="The declared model supports a repeat at the last measured tick. "
                                   "Check that the same configuration and timing still apply.")
    else:
        info["reasons"].append("No supplied corner bound meets the requested XYZ tolerance.")
        info["recommendation"] = ("Withhold the repeat. Keep the stage at ambient and evaluate "
                                   "another complete 1 Hz measurement.")
    if args.example:
        info["status"] = "EXAMPLE_ONLY"
        outcome = "met" if best["meets_tolerance"] else "did not meet"
        info["recommendation"] = (f"The synthetic CSV {outcome} the requested bound. "
                                   "These values cannot authorize an instrument restart.")
    return info, history


def _create_scan(report, args, dest, sites, heater_hash):
    """Call the original scan launcher once and leave its output tree untouched."""
    twin = report.twin
    request = argparse.Namespace(
        mode="scan", out=dest, programme=args.heater,
        surface=twin.INPUT/"surface.npy", raster=twin.INPUT/"raster.csv",
        pitch_nm=16., sensors=list(sites) or list(twin.CORNERS))
    with contextlib.redirect_stdout(io.StringIO()):
        report.create(request)
    twin.verify(dest, "COMPLETE.sha256")
    twin.verify(dest/"numeric", "numeric.sha256")
    setup = json.loads((dest/"numeric"/"setup.json").read_text(encoding="utf-8"))
    require(setup["inputs"]["programme"] == heater_hash,
            "The heater program changed during report generation")


def execute(args):
    from report16 import write_report
    report, reset, robust = _dependencies()
    core = report.twin
    folder = None
    if args.out:
        folder = core.safe_output(args.out)
        require(not folder.is_relative_to((TWIN/"replay").resolve()), "Choose a folder outside the archive")
    end, first, heater_hash = _geometry(core, args.heater, args.check_only)
    series = forms.read_series(args.temperatures, args.basis) if args.temperatures else None
    info, history = decision(args, report, reset, robust, series, end, first, heater_hash)
    info["nominal_scan_report"] = not args.check_only
    info["sources"] = {
        "operator": core.stamp(HERE/"run_full.py"), "forms": core.stamp(HERE/"forms16.py"),
        "report": core.stamp(HERE/"report16.py"), "twin": core.stamp(TWIN/"run.py"),
        "physics": core.stamp(TWIN/"replay"/"software"/"physics.py"),
        "reset": core.stamp(CYCLES/"reset_bound.py"), "box": core.stamp(CYCLES/"robust_bound.py"),
    }
    if folder:
        folder.mkdir(mode=0o700)
        outputs = ["index.html", "decision.json"]
        if not args.check_only:
            _create_scan(report, args, folder/"scan", info["measured_sites"], heater_hash)
            outputs.append("scan/COMPLETE.sha256")
        write_report(folder, info, history)
        if history:
            outputs.append("sensor-checks.csv")
        core.manifest(folder, "COMPLETE.sha256", outputs)
        core.verify(folder, "COMPLETE.sha256")
    return info


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    os.umask(0o077)
    if argv[:1] == ["marker"]:
        if not (MARKER/"__main__.py").is_file():
            print("Marker reader unavailable. Keep the complete package together.", file=sys.stderr)
            return 2
        os.execv(sys.executable, [sys.executable, "-B", str(MARKER), *argv[1:]])
    args = forms.options(argv)
    try:
        info = execute(args)
        if args.json:
            print(json.dumps(info, indent=2, allow_nan=False))
        else:
            from report16 import display
            display(info, bool(args.out))
        return 3 if info["status"] == "WITHHOLD" else 0
    except (ValueError, OSError, RuntimeError, ArithmeticError, KeyError, TypeError,
            ImportError, csv.Error, EOFError, AssertionError) as exc:
        message = ((exc.strerror or "File error") if isinstance(exc, OSError) else str(exc))
        if args.json:
            print(json.dumps(dict(status="REFUSED", reason=message)))
        else:
            print("REFUSED.", message, file=sys.stderr)
            print("Treat a folder without COMPLETE.sha256 as incomplete.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
