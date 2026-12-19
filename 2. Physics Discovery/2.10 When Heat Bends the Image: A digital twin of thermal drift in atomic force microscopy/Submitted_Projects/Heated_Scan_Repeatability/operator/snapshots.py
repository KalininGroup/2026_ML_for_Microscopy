"""20S. Plan and replay sparse SE+NE reports for one matched 1 nm repeat.

The full heater program must be fixed before heating begins. The selected
sensors continue filtering at 1 Hz. No unreported temperatures are needed.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "snapshots"
EXAMPLE = HERE / "snapshot-example" / "east_A.csv"
SAMPLE_SHA = "30da9bc3fa880a92d9efcec69879bf428167f9467b563b9fa714eba9f4f72b29"
HEATER_SHA = "dcb9f958feb3942ea01d60fe5e85108885a5ee78cafb42c19ab747143c88dd25"
COLUMNS = ("time_s", "SE_K", "NE_K")
STOP = ("Withhold after a heater deviation, missed report, filter reset or reheating. "
        "Both probes must update internally every second. No hardware action is taken.")
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for name in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR", "NUMBA"):
        os.environ[name+"_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
sys.path.insert(0, str(HERE))
import observed
from forms16 import allowance, number, require


class Hold(ValueError):
    """A required assumption or scheduled report is missing."""


@lru_cache(maxsize=1)
def _sources():
    require(__debug__, "Keep Python assertions enabled")
    directory = SOURCE.resolve()
    names = ("snapshot20", "simple19", "rescan15", "kernel18", "physics",
             "reset_bound", "robust_bound")
    require(all((directory/(k+".py")).is_file() for k in names), "Incomplete sibling snapshots folder")
    sys.path.insert(0, str(directory))
    try:
        import snapshot20, simple19, rescan15
    finally:
        sys.path.pop(0)
    for name in names:
        module = sys.modules.get(name)
        require(module is not None and Path(module.__file__).resolve() == directory/(name+".py"),
                f"Wrong source for {name}. Start a fresh process with the packaged modules.")
    require(tuple(rescan15.ph.CORNERS) == ("SW", "SE", "NW", "NE")
            and tuple(rescan15.ph.LAG) == (1.2, 1.9, 2.6, 3.3)
            and rescan15.START == observed.FIRST_S == 96.0041015625 and rescan15.END == 1800,
            "The sensor ordering, lag or frame has changed")
    return snapshot20, simple19, rescan15


@lru_cache(maxsize=1)
def _setup():
    _, simple19, rescan15 = _sources()
    return simple19.prepare(rescan15.setup())


def plan(heater):
    """Create the complete public acquisition schedule without any sensor data."""
    knots, digest = observed._heater(heater)
    end = knots[-1][0]
    require(end <= 1024, "The 20S table supports heater histories of at most 1,024 s")
    snapshot20, _, _ = _sources()
    epochs = tuple(int(t) for t in snapshot20.epochs(knots, "anchor"))
    require(epochs and 0 < epochs[0] and end in epochs and epochs[-1] <= end+1800
            and all(a < b for a,b in zip(epochs, epochs[1:])), "Invalid public clock")
    return knots, dict(policy="anchor_SE+NE", heater_sha256=digest, heater_end_s=end,
                       absolute_times_s=[0, *epochs], scalar_values_if_all_sent=2*(1+len(epochs)),
                       channels=["SE", "NE"], internal_update_hz=1, warning=STOP)


def _reports(path, due, example):
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= 64*1024,
            "Use a regular, nonempty report CSV up to 64 KiB")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    require((digest == SAMPLE_SHA) if example else (digest != SAMPLE_SHA),
            "Use --example for the original saved cycle A only")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    require(next(reader, []) == list(COLUMNS), "Expected exactly time_s,SE_K,NE_K")
    readings = []
    for tick in due:
        row = next(reader, None)
        if row is None or len(row) != 3 or not all(x.strip() for x in row):
            raise Hold(f"Missing a required SE or NE reading at absolute second {tick}")
        if observed._tick(row[0]) != tick:
            raise Hold(f"Reports out of order or incomplete. Expected absolute second {tick}")
        readings.append((number(row[1]), number(row[2])))
    if not example:
        require(next(reader, None) is None, "Remove unreported times and future rows")
    return readings[0], readings[1:], digest


def _opportunity(w, end, epochs):
    if w is None:
        return None
    start = end+w
    # Exactly two scalar values per transmitted epoch, plus two cold readings.
    count = 2*(1+sum(t <= start for t in epochs))
    return dict(wait_s=w, restart_s=start, first_exposure_s=start+observed.FIRST_S,
                paid_pair_wall_s=start+256, reported_temperatures=count)


def assess(heater=None, reports=None, *, wait_s=None, error_mK=None,
           confirm_calibration=False, confirm_frame=False, confirm_origin=False,
           confirm_history=False, confirm_filters=False, confirm_program=False,
           example=False, expected_sha256=None):
    """Read a single decision packet at elapsed wait W and forecast to the next due row."""
    if example:
        require(not heater and not reports and not any((confirm_calibration, confirm_frame,
                confirm_history, confirm_filters, confirm_program, confirm_origin)),
                "The saved example cannot use custom files or confirmations")
        heater, reports = observed.EXAMPLE/"heater_A.csv", EXAMPLE
        wait_s = 360 if wait_s is None else wait_s
        error_mK = 1. if error_mK is None else error_mK
        require(type(wait_s) is int and 0 <= wait_s <= 360, "Example waits cover 0 through 360 s")
        expected_sha256 = HEATER_SHA
    else:
        missing = observed._approval(error_mK, confirm_calibration, confirm_frame, confirm_history)
        if confirm_origin is not True:
            missing.append("shared origin and fixed heater response and mechanical loads")
        if confirm_filters is not True:
            missing.append("continuous 1 Hz updates on both calibrated eastern channels")
        if confirm_program is not True:
            missing.append("program and schedule known before heating and followed exactly")
        if not heater or not reports or wait_s is None:
            missing.append("heater, reports and actual current wait")
        if missing:
            return observed.withheld("Missing " + ", ".join(missing))
    require(type(wait_s) is int and 0 <= wait_s <= 1800, "Supply an integer elapsed wait in 0..1800")
    require(not isinstance(error_mK, bool), "Supply a simultaneous sensor error in mK")
    e = allowance(error_mK)/1000.
    knots, schedule = plan(heater)
    if expected_sha256 is not None and expected_sha256 != schedule["heater_sha256"]:
        return observed.withheld("Heater file differs from the prior schedule. Verify the whole history.")
    end = schedule["heater_end_s"]
    epochs = schedule["absolute_times_s"][1:]
    due = [t for t in epochs if t <= end+wait_s]
    next_time = next((t for t in epochs if t > end+wait_s), None)
    horizon = 1800 if next_time is None else next_time-end-1
    try:
        cold, y, digest = _reports(reports, [0, *due], example)
    except Hold as err:
        return observed.withheld(str(err))
    if any(not math.isfinite(x-b) or x-b < -e for row in y for x,b in zip(row, cold)):
        return observed.withheld("A reported rise is incompatible with the cold reading and error bound.")

    import numpy as np
    snapshot20, _, _ = _sources()
    # The only temperature arrays passed to the predictor have TWO columns.
    # Between reports the envelope uses measured rows through the current tick.
    curve = snapshot20.predict(_setup(), np.asarray(knots, float), np.asarray(due, int),
                               np.asarray(y, float), np.asarray(cold, float), e,
                               channels=(1, 3), plan="anchor", last=horizon)
    require(curve.shape == (horizon+1,), "Unexpected forecast length")
    bad = np.flatnonzero(~np.isfinite(curve) | (curve < 0.))
    if bad.size:
        return observed.withheld(f"Inconsistent reports or invalid bound at wait {int(bad[0])} s. "
                                 "Do not select another policy to override this conflict.")
    earlier = next((t for t in range(wait_s+1) if curve[t] <= 1.), None)
    future = next((t for t in range(wait_s, horizon+1) if curve[t] <= 1.), None)
    supported = bool(curve[wait_s] <= 1.)
    if example:
        result = observed.withheld("Saved simulation only. No instrument authorization.", "EXAMPLE_ONLY")
    elif supported:
        result = dict(status="MODEL_SUPPORTS_REPEAT", action_flag=True,
                      independent_check_required=True, hardware_command=False,
                      reason="One matched repeat meets the 1 nm model criterion at this tick.")
    elif future is not None:
        result = observed.withheld(f"Remain at ambient. Check again at wait {future} s.")
    elif next_time is not None:
        result = observed.withheld(f"No supporting tick before the next required report at {next_time} s.")
    else:
        result = observed.withheld("No supporting tick through the 1,800 s limit.")
    result.update(policy=schedule["policy"], current_wait_s=wait_s, heater_end_s=end,
                  current_time_s=end+wait_s, current_bound_nm=float(curve[wait_s]),
                  current_model_support=supported, error_mK=e*1000., tolerance_nm=1.,
                  received_temperatures=2*(1+len(due)), reported_times_s=[0, *due],
                  first_historical=_opportunity(earlier, end, epochs),
                  first_supported_from_now=_opportunity(future, end, epochs),
                  next_required_time_s=next_time, forecast_through_wait_s=horizon,
                  heater_sha256=schedule["heater_sha256"], reports_sha256=digest,
                  warning=STOP, example=example)
    return result


def display(result):
    if "absolute_times_s" in result:
        print("SE + NE   •   public anchor schedule")
        print("Heater SHA-256", result["heater_sha256"])
        print("Seconds from heating start, including the cold baseline")
        print(", ".join(map(str, result["absolute_times_s"])))
        print(f"Program ends at {result['heater_end_s']} s. "
              f"Up to {result['scalar_values_if_all_sent']} temperature values if all reports are due.")
        return
    print(result["status"], " • ", result["reason"])
    if "current_bound_nm" not in result:
        return
    print(f"At wait {result['current_wait_s']} s the bound is {result['current_bound_nm']:.8g} nm. "
          f"Target 1 nm. Allowance {result['error_mK']:g} mK.")
    print(f"Received {result['received_temperatures']} scalar temperatures, including both cold readings.")
    for key, title in (("first_historical","First historical support"),
                       ("first_supported_from_now","First support from now")):
        slot = result[key]
        if slot is None:
            print(title, " •  none in this window")
        else:
            print(f"{title}  •  wait {slot['wait_s']} s, {slot['reported_temperatures']} values, "
                  f"first exposure {slot['first_exposure_s']:.6f} s, pair ends {slot['paid_pair_wall_s']} s.")
    print(f"Forecast stops at wait {result['forecast_through_wait_s']} s. "
          f"Current action flag {str(result['action_flag']).lower()}.")
    if result["next_required_time_s"] is not None:
        print(f"Next required transmission at absolute second {result['next_required_time_s']}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--example", action="store_true", help="public cycle A, simulation only")
    group.add_argument("--heater", type=Path, help="precommitted time_s,stage_rise_K CSV")
    parser.add_argument("--schedule", action="store_true", help="print required epochs before heating")
    parser.add_argument("--export", type=Path, help="write a new blank report CSV when planning")
    parser.add_argument("--reports", type=Path, help="only released time_s,SE_K,NE_K rows")
    parser.add_argument("--wait-s", type=int, help="actual whole seconds after the final heater knot")
    parser.add_argument("--expected-sha256", help="heater digest recorded at planning time")
    parser.add_argument("--error-mK", "--error-mk", dest="error_mK", type=allowance,
                        help="simultaneous absolute error after cold subtraction in mK")
    for name, note in (("program","complete program fixed before heating and followed exactly"),
                       ("calibration","verified apparatus and 5 percent parameter limits"),
                       ("frame","matched next 256 s raster and XYZ frame"),
                       ("history","equilibrium, stage-only heating and continuous cooling"),
                       ("origin","fixed sensor offsets, timing, source gains and mechanical map"),
                       ("filters","calibrated SE and NE filters updating every second")):
        parser.add_argument("--confirm-"+name, action="store_true", help=note)
    parser.add_argument("--json", action="store_true", help="machine-readable schedule or decision")
    args = parser.parse_args(argv)
    try:
        if args.schedule or args.export:
            if args.reports or args.wait_s is not None:
                parser.error("Plan before heating, without measurements or a selected decision time")
            heater = observed.EXAMPLE/"heater_A.csv" if args.example else args.heater
            _, result = plan(heater)
            if args.export:
                with args.export.open("x", encoding="utf-8", newline="") as out:
                    writer = csv.writer(out, lineterminator="\n")
                    writer.writerow(COLUMNS)
                    writer.writerows((t,"","") for t in result["absolute_times_s"])
                result["template_written"] = True
        else:
            opts = {k:v for k,v in vars(args).items() if k not in ("schedule","export","json")}
            result = assess(**opts)
    except (ValueError, OSError, RuntimeError, TypeError, ArithmeticError, KeyError,
            IndexError, ImportError, AttributeError, AssertionError, csv.Error) as exc:
        reason = (exc.strerror or "File error") if isinstance(exc, OSError) else str(exc)
        result = observed.withheld(reason or "Invalid input or unsupported calibration", "REFUSED")
    result.setdefault("warning", STOP)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        display(result)
        print(STOP)
    return {"WITHHOLD":3, "REFUSED":2}.get(result.get("status"), 0)


if __name__ == "__main__":
    raise SystemExit(main())
