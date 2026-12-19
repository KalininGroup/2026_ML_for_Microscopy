"""Optional 18N signed cooling check. Uses the original controller on a released prefix.

The comparison is conditional on four calibrated thermometers, their known
1 Hz histories and the same fixed thermal source and mechanical map throughout.
There is no hardware command, training, calibration search or simulator here.
"""
from __future__ import annotations

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
NOISE = HERE.parent / "noise"
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR", "NUMBA"):
        os.environ[lib+"_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
sys.path.insert(0, str(HERE))
import observed
from forms16 import allowance, require


LIMIT_NM = 1.
REPEAT_S = 256
FIRST_S = 96.0041015625
LAST_S = 255.7958984375
CHANNELS = ("SW", "SE", "NW", "NE")
METHODS = {
    "combined": "18N combined",
    "union_control": "Without shared-lag",
    "observer16": "16C",
    "screen18": "Screened forward",
    "command18": "Signed command",
    "shared_lag": "Shared-lag bound",
    "HF": "Heater + probes",
    "four": "Four probes",
}
DEPENDENCIES = ("controller18", "guard16", "lag18", "kernel18", "physics",
                "reset_bound", "robust_bound", "rescan15")
EXAMPLE_HEATER = "dcb9f958feb3942ea01d60fe5e85108885a5ee78cafb42c19ab747143c88dd25"
EXAMPLE_THERM = "24d6ca816ab62c612ce1e479b3cf83e98759c18a04150d2039b2579a8ef1560a"


@lru_cache(maxsize=1)
def _setup():
    """Load only the portable public numerical modules from the sibling directory."""
    require(__debug__, "Keep Python assertions enabled")
    directory = NOISE.resolve()
    for key in DEPENDENCIES:
        path = directory / (key+".py")
        require(path.is_file() and not path.is_symlink(), f"Missing local noise/{key}.py")
    sys.path.insert(0, str(directory))
    try:
        import controller18
        import rescan15
    finally:
        sys.path.pop(0)
    hashes = {}
    for key in DEPENDENCIES:
        module = sys.modules.get(key)
        path = directory / (key+".py")
        require(module is not None and Path(module.__file__).resolve() == path,
                f"Wrong source for {key}. Use a fresh process with the packaged noise directory")
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    model = sys.modules["physics"]
    require(tuple(model.CORNERS) == CHANNELS and tuple(model.CORNERS.values()) == (0,8,27,35)
            and tuple(model.LAG) == (1.2,1.9,2.6,3.3), "Unexpected sensor topology or lag")
    require(observed.FIRST_S == rescan15.START == FIRST_S
            and observed.MAX_WAIT == rescan15.END == 1800, "Wrong exposure or waiting clock")
    times = rescan15.TIMES
    require(times.shape == (16384,) and
            all(t == 96. + 1.25*(i//128) + 1.05*((i % 128)+.5)/128.
                for i,t in enumerate(times)), "Expected the original matched 256 s raster")
    setup = controller18.prepare(rescan15.setup())
    return controller18, setup, hashes


def _price(end, wait):
    """Account for known elapsed time only. Never impute an unobserved crossing."""
    if wait is None:
        return None
    start = end+wait
    return dict(wait_s=wait, restart_s=start, first_exposure_s=start+FIRST_S,
                last_exposure_s=start+LAST_S, paid_pair_wall_s=start+REPEAT_S,
                cooling_ticks=wait+1, cooling_measurements=4*(wait+1))


def _summarize(packet, curves, bad, example):
    """Use one common conflict mask for every comparator and the full rule."""
    n = packet.through_s+1
    require(set(curves) == set(METHODS) and bad.shape == (n,) and bad.dtype.kind == "b"
            and all(v.shape == (n,) for v in curves.values()),
            "Expected one complete curve per rule and a conflict flag for every tick")
    start_conflict = None
    first = dict.fromkeys(METHODS)
    history = []
    for tick in range(n):
        if bool(bad[tick]) and start_conflict is None:
            start_conflict = tick
        row = dict(wait_s=tick, time_s=packet.end_s+tick, conflict=start_conflict is not None)
        for key in METHODS:
            if row["conflict"]:
                row[key] = None
                continue
            value = float(curves[key][tick])
            require(math.isfinite(value) and value >= 0., "Invalid motion bound. Withhold this decision")
            row[key] = value
            if value <= LIMIT_NM and first[key] is None:
                first[key] = tick
        if not row["conflict"]:
            require(row["combined"] <= row["union_control"] <= row["observer16"]
                    and row["union_control"] <= row["screen18"]
                    and row["union_control"] <= row["command18"]
                    and row["combined"] <= row["shared_lag"],
                    "Inconsistent controller outputs")
        row["action_flag"] = bool(not example and not row["conflict"] and row["combined"] <= LIMIT_NM)
        history.append(row)
    latest = history[-1]
    if start_conflict is not None:
        out = observed.withheld(f"Model conflict at wait {start_conflict} s. All later recommendations blocked")
    elif example:
        out = observed.withheld("Archived simulation only. No instrument recommendation.", "EXAMPLE_ONLY")
    elif latest["action_flag"]:
        out = dict(status="MODEL_SUPPORTS_REPEAT", action_flag=True,
                   independent_check_required=True, hardware_command=False,
                   reason="One matched repeat meets the 1 nm model condition at the latest sample.")
    else:
        out = observed.withheld("The bound exceeds 1 nm. Keep monitoring at ambient and check another tick.")
    opportunities = {k:_price(packet.end_s,w) for k,w in first.items()}
    compared = {}
    for key in METHODS:
        if key == "combined":
            continue
        delta = None
        if start_conflict is None and first[key] is not None and first["combined"] is not None:
            delta = first[key]-first["combined"]
        compared[key] = delta
    out.update(
        protocol="18N", tolerance_nm=LIMIT_NM, error_mK=1000.*packet.error_K,
        basis=packet.basis, example=example, heater_end_s=packet.end_s,
        through_wait_s=packet.through_s, most_recent_tick=latest,
        first_conflict_wait_s=start_conflict, first_observed_opportunities=opportunities,
        observed_wait_difference_s=compared,
        changes_union_at_current_tick=bool(not latest["conflict"] and
                                          latest["combined"] <= LIMIT_NM < latest["union_control"]),
        heater_sha256=packet.heater_sha256, consumed_temperature_sha256=packet.prefix_sha256,
        unit="All method columns are XYZ upper bounds in nm.",
        scope="One subsequent 256 s matched repeat. No observed throughput or instrument action.",
    )
    return out, history


def assess(heater=None, temperatures=None, *, basis="rise", error_mK=None, through_s=None,
           confirm_calibration=False, confirm_frame=False, confirm_history=False,
           confirm_origin=False, example=False):
    """Read exactly the selected 16C-compatible prefix and return evidence plus history."""
    if example:
        require(heater is None and temperatures is None and basis == "rise"
                and not any((confirm_calibration, confirm_frame, confirm_history, confirm_origin)),
                "The example cannot use custom data or instrument confirmations")
        heater = observed.EXAMPLE / "heater_A.csv"
        temperatures = observed.EXAMPLE / "corners_A.csv"
        error_mK = 1. if error_mK is None else error_mK
    else:
        missing = observed._approval(error_mK, confirm_calibration, confirm_frame, confirm_history)
        if confirm_origin is not True:
            missing.append("fixed common origin, stage transfer and mechanical loads")
        if not heater or not temperatures:
            missing.append("both input files")
        if missing:
            return observed.withheld("Missing " + ", ".join(missing)), []
    packet = observed.prepare_arrays(heater, temperatures, error_mK=error_mK, basis=basis,
                                     through_s=through_s)
    require(packet.readings.shape == (1+packet.through_s, 4)
            and 0 <= packet.through_s <= 1800, "Incomplete four-probe history")
    if example:
        require(packet.heater_sha256 == EXAMPLE_HEATER and
                (packet.through_s < 360 or packet.prefix_sha256 == EXAMPLE_THERM),
                "Unexpected archived example. Restore the original files")
    elif packet.end_s == 256 and packet.through_s <= 360:
        sample = observed._temperature_prefix(observed.EXAMPLE/"corners_A.csv", 256, packet.through_s)
        if packet.prefix_sha256 == hashlib.sha256(sample).hexdigest():
            return observed.withheld("This is the archived simulation. Use --example"), []
    controller18, setup, hashes = _setup()
    # The controller returns all chronological prefix decisions in one pass.
    # Its final argument is a simultaneous absolute allowance in kelvins.
    curves, bad = controller18.bounds(setup, packet.knots, packet.readings,
                                      packet.baseline, packet.error_K)
    report, history = _summarize(packet, curves, bad, example)
    report["numerical_source_sha256"] = hashes
    return report, history


def display(result):
    print("18N  •  Matched repeat at 1 nm  • ", result["status"])
    print(result["reason"])
    if "most_recent_tick" in result:
        current = result["most_recent_tick"]
        print(f"Last observation {current['time_s']} s. Extra ambient wait "
              f"{current['wait_s']} s. Simultaneous error {result['error_mK']:g} mK.")
        print("Rule                 Current nm  Wait s   First pixel s   Pair end s   Difference s")
        for key, name in METHODS.items():
            value = current[key]
            bound = "invalid" if value is None else format(value, ".8g")
            crossing = result["first_observed_opportunities"][key]
            if crossing is None:
                wait, pixel, end = "—", "—", "—"
            else:
                wait = str(crossing["wait_s"])
                pixel = f"{crossing['first_exposure_s']:.6f}"
                end = str(crossing["paid_pair_wall_s"])
            delta = result["observed_wait_difference_s"].get(key)
            change = "—" if delta is None else format(delta, "+d")
            print(f"{name:<20}{bound:>11}{wait:>8}{pixel:>16}{end:>13}{change:>15}")
        print("Difference is the other wait minus 18N. Dashes indicate no paired comparison.")
        if result["first_conflict_wait_s"] is not None:
            print("Earlier values are historical only. A conflict blocks all later recommendations.")
        else:
            print("18N changes this tick versus the control union:",
                  "yes" if result["changes_union_at_current_tick"] else "no")
    print("Conditional action flag:", str(result["action_flag"]).lower())
    print("Offline model only. Check instrument readiness independently.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", action="store_true", help="archived cycle A, demonstration only")
    mode.add_argument("--heater", type=Path, help="completed stage program CSV")
    cli.add_argument("--temperatures", type=Path, help="four 1 Hz channels with stage history")
    cli.add_argument("--basis", choices=("rise", "cold-row"), default="rise",
                     help="cold-subtracted K, or complete absolute K history starting at equilibrium")
    cli.add_argument("--error-mK", "--error-mk", dest="error_mK", type=allowance,
                     help="simultaneous absolute error after cold subtraction, in mK")
    cli.add_argument("--through-s", type=int, help="last included whole second after heater program end")
    cli.add_argument("--confirm-calibration", action="store_true", help="verify the specified 5 percent box")
    cli.add_argument("--confirm-frame", action="store_true", help="verify the next matched 256 s frame")
    cli.add_argument("--confirm-history", action="store_true", help="verify cold start, lag filters and no reheating")
    cli.add_argument("--confirm-origin", action="store_true", help="verify common origin, fixed source and loads")
    cli.add_argument("--timeline", type=Path, help="new CSV of chronological prefix bounds")
    cli.add_argument("--json", action="store_true", help="print complete structured summary")
    args = cli.parse_args(argv)
    try:
        if args.timeline:
            require(not args.timeline.exists() and not args.timeline.is_symlink(),
                    "Choose a new timeline filename")
        data = {k:v for k,v in vars(args).items() if k not in ("json","timeline")}
        result, history = assess(**data)
        if args.timeline and history:
            with args.timeline.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
    except (ValueError, TypeError, ArithmeticError, AssertionError, OSError, KeyError,
            RuntimeError, ImportError, csv.Error, AttributeError, IndexError) as error:
        reason = (error.strerror or "File error") if isinstance(error, OSError) else str(error)
        result = observed.withheld(reason or "Invalid input or unavailable model", "REFUSED")
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        display(result)
    return {"REFUSED":2, "WITHHOLD":3}.get(result["status"],0)


if __name__ == "__main__":
    raise SystemExit(main())
