"""Offline Study 19C full-history check for one matched AFM repeat.

Requires the completed heater command and every 1 Hz four-probe row from
cold equilibrium through the selected wait. No online control or trial I/O.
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
HEATING = HERE.parent / "heating"
EXAMPLE = HERE / "full-history-example" / "corners_A.csv"
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR", "NUMBA"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(HERE))
import observed
import forms16
from forms16 import allowance, require

MAX_PROGRAM = 1024  # simple19.prepare() uses this horizon, shorter than the 18N limit.
MAX_WAIT = 1800
FIRST = 96.0041015625
LAST = 255.7958984375
REPEAT = 256
LIMIT = 1.0
SITES = ("SW", "SE", "NW", "NE")
EXAMPLE_HEATER = "dcb9f958feb3942ea01d60fe5e85108885a5ee78cafb42c19ab747143c88dd25"
EXAMPLE_FULL = "ce73d6d2a5ba676acddda518c7a21140a65ea3222c8fdc5e0003074933cee287"
EXAMPLE_END = "0ea14c5b7265e99b608b399d0955037ecb04fe9bf089c54a423b77a9691ae8f0"
METHODS = {
    "complete": "19C combined",
    "control": "Without joint contrasts",
    "before": "18N cooling",
    "direct": "Joint branch alone",
    "command": "Heater command",
    "absolute": "Absolute envelope",
    "ratios": "Temporal contrasts",
    "root": "Shared first mode",
    "single": "Single-reading limit",
}
CONTROLS = ("before", "command", "absolute", "ratios", "root", "single")
# Digests of the unmodified inference sources from the 19C design.
SOURCE_SHA256 = {
    "controller19": "77bdc684aa4a93610a00831a911aa434db33cc07ef22baa93fd9b603c7ab96a8",
    "controller18": "4d6dd98774fee1bca548781bdf02be460cf361acd555c90403b10d05a5f69bd7",
    "simple19": "0835fe2631ebde4d1a4591f93c50576ecc11b3491a159b83371e23714a485556",
    "lag19": "505d9a3bac8166500471d9143e334bcbf5a4b97a489599e1c3ced5e07cdbf6fa",
    "lag18": "91703ebb4c3d8800a8042715acb8cc75cb81a9337ea74ea375964a3f62aae456",
    "kernel18": "c2ce468fe1b82f72ec27cb5aae3df2d81e7452925bb7449c88bd1cfd23d6a436",
    "subset19": "5342172718b4953f881c9f37185b71c582afa51db48e0843e79f784edbaa37c7",
    "eight19": "867d6d5c66c82bc5c1539e324213c628a98599d86a64ef50d3bf6b29b9603bf9",
    "guard16": "6ab1de04c24f8808cb11fd447c29a6f1ad45edff06fdf239ec2ed91d070cb3ef",
    "physics": "b66611555451791438435b9296057d39589304064bbcb4d626d7bb6471269b27",
    "reset_bound": "4af400ab7f92d314007ea695a1704a3e3420de89b8177ef82e86445bebed02d2",
    "robust_bound": "ae6a7d413560017bfc890fbe1e9ec607542414303dff734954ca0cb59c59c1dd",
    "rescan15": "e6ad38aeacf3b9780623b1b8d2210f8dbed390b180ad21b49a030524e379ec1c",
}


def prepare_arrays(heater, temperatures, *, error_mK, basis="rise", through_s=None):
    """Parse the whole released prefix, retaining every heating observation."""
    require(error_mK is not None and not isinstance(error_mK, bool),
            "Provide the simultaneous error after baseline subtraction in mK")
    e = allowance(error_mK) / 1000.
    knots, heater_hash = observed._heater(heater)
    end = knots[-1][0]
    require(end <= MAX_PROGRAM, "19C supports heater commands through at most 1024 s")
    # Reuse the bounded line reader, but do not use observed.prepare_arrays:
    # that adapter intentionally discards the pre-shutdown thermometer rows.
    raw = observed._temperature_prefix(temperatures, end, through_s)
    series = forms16.parse_series(raw, basis)
    require(series.sites == SITES and series.stage_K is not None,
            "Need the stage command and four channels in SW, SE, NW, NE order")
    require(series.times[0] == 0, "Start at cold tick 0. Cooling-only files cannot be used")
    wait = series.times[-1] - end
    require(0 <= wait <= MAX_WAIT and (through_s is None or through_s == wait),
            "Need the full released history through the requested ambient wait (0..1800 s)")
    require(series.times == tuple(range(end + wait + 1)),
            "Need exactly one simultaneous row per second from cold tick zero")

    import numpy as np
    p = np.asarray(knots, dtype=float)
    stage = np.asarray(series.stage_K, dtype=float)
    require(stage[0] == 0. and np.all(stage >= 0.) and np.all(stage[end:] == 0.),
            "The stage must stay unheated from the final knot. Discard this history after reheating")
    planned = np.interp(series.times[:end], p[:, 0], p[:, 1])
    require(np.allclose(planned, stage[:end], atol=1e-9, rtol=0.),
            "Stage log disagrees with the complete piecewise-linear heater command")
    y = np.asarray(series.rise_K, dtype=float)
    require(y.shape == (end + wait + 1, 4) and np.isfinite(y).all(),
            "Need four finite readings at every 1 Hz tick")
    require(np.all(np.abs(y[0]) <= e) and np.all(y >= -e),
            "Cold baseline or nonnegative probe rise conflicts with the simultaneous allowance")
    # parse_series already subtracts the cold row in absolute-K mode.
    b = np.zeros(4)
    for arr in (p, y, b):
        arr.setflags(write=False)
    return observed.Prefix(p, y, b, e, end, wait, heater_hash, series.digest, basis)


def _example_checks(packet):
    """Check only the portion of the demonstration that has actually been consumed."""
    require(packet.heater_sha256 == EXAMPLE_HEATER and packet.end_s == 256
            and packet.through_s <= 360, "Restore the supplied cycle A example and its clock")
    if packet.through_s == 360:
        require(packet.prefix_sha256 == EXAMPLE_FULL, "Cycle A thermometer file changed")
        return
    # The original 16C example supplies the unchanged post-programme rows.
    start = observed._temperature_prefix(EXAMPLE, 256, 0)
    require(hashlib.sha256(start).hexdigest() == EXAMPLE_END, "Cycle A heating prefix changed")
    tail = observed._temperature_prefix(observed.EXAMPLE / "corners_A.csv", 256, packet.through_s)
    reconstructed = start + b"".join(tail.splitlines(keepends=True)[2:])
    require(hashlib.sha256(reconstructed).hexdigest() == packet.prefix_sha256,
            "Cycle A cooling rows differ from the recorded example")


def _copied_example(packet):
    """Reject the known synthetic heating record even when its file is renamed."""
    if packet.end_s != 256:
        return False
    import numpy as np
    raw = observed._temperature_prefix(EXAMPLE, 256, 0)
    require(hashlib.sha256(raw).hexdigest() == EXAMPLE_END, "Restore the cycle A example")
    sample = forms16.parse_series(raw, "rise")
    return bool(np.allclose(packet.readings[:257], sample.rise_K, rtol=0., atol=1e-10))


@lru_cache(maxsize=1)
def _setup():
    """Load only the pinned deployment modules from the adjacent heating folder."""
    require(__debug__, "Run without -O or -OO")
    root = HEATING.resolve()
    for key, expected in SOURCE_SHA256.items():
        path = root / (key + ".py")
        require(path.is_file() and not path.is_symlink()
                and hashlib.sha256(path.read_bytes()).hexdigest() == expected,
                f"Restore the original heating/{key}.py and its line endings")
    sys.path.insert(0, str(root))
    try:
        import controller19 as ctl
        import rescan15 as a
    finally:
        sys.path.pop(0)
    for key in SOURCE_SHA256:
        module = sys.modules.get(key)
        require(module is not None and Path(module.__file__).resolve() == root / (key + ".py"),
                f"Unexpected {key} module. Run from a fresh Python process")
    model = sys.modules["physics"]
    require(tuple(model.CORNERS) == SITES and tuple(model.CORNERS.values()) == (0, 8, 27, 35)
            and tuple(model.LAG) == (1.2, 1.9, 2.6, 3.3), "Unexpected thermometer layout or lags")
    require(a.START == FIRST and a.END == MAX_WAIT and a.LIM == LIMIT
            and a.TIMES.shape == (16384,) and a.TIMES[-1] == LAST,
            "Unexpected repeat raster, tolerance or maximum wait")
    setup = ctl.prepare(a.setup())
    require(setup.simple.core.maximum == MAX_PROGRAM, "Unexpected command horizon")
    return ctl, setup


def _price(end, wait, method):
    if wait is None:
        return None
    start = end + wait
    return dict(wait_s=wait, restart_s=start, first_exposure_s=start + FIRST,
                last_exposure_s=start + LAST, paid_pair_wall_s=start + REPEAT,
                full_history_ticks=start + 1,
                charged_measurements=0 if method == "command" else 4 * (start + 1))


def _summarize(packet, curves, conflict, example):
    n = packet.through_s + 1
    require(set(curves) == set(METHODS) and conflict.shape == (n,) and conflict.dtype.kind == "b"
            and all(values.shape == (n,) for values in curves.values()),
            "Expected one bound per method for each ambient wait tick")
    first = dict.fromkeys(METHODS)
    blocked = None
    history = []
    for w in range(n):
        if blocked is None and conflict[w]:
            blocked = w
        t = packet.end_s + w
        row = dict(wait_s=w, time_s=t, full_history_measurements=4 * (t + 1),
                   conflict=blocked is not None)
        for name in METHODS:
            if blocked is not None:
                row[name] = None
                continue
            value = float(curves[name][w])
            require(math.isfinite(value) and value >= 0., "Invalid motion bound")
            if first[name] is None and value <= LIMIT:
                first[name] = w
            row[name] = value
        if blocked is None:
            require(row["control"] == min(row[name] for name in CONTROLS)
                    and row["complete"] == min(row["control"], row["direct"]),
                    "Unexpected combination of thermal bounds")
        row["model_meets_limit"] = blocked is None and row["complete"] <= LIMIT
        history.append(row)
    now = history[-1]
    if blocked is not None:
        result = observed.withheld(f"Model conflict at wait {blocked} s. All later decisions blocked.")
    elif example:
        result = observed.withheld("Illustrative cycle A only. No instrument recommendation.",
                                   "EXAMPLE_ONLY")
    elif now["model_meets_limit"]:
        result = dict(status="MODEL_SUPPORTS_REPEAT", action_flag=True, hardware_command=False,
                      independent_check_required=True,
                      reason="One matched repeat meets the model condition at the latest tick.")
    elif packet.through_s == MAX_WAIT:
        result = observed.withheld("The 1 nm condition is unmet at the 1800 s wait cap.")
    else:
        result = observed.withheld("The current bound exceeds 1 nm. Check again at a fresh ambient tick.")
    opportunities = {name: _price(packet.end_s, w, name) for name, w in first.items()}
    differences = {
        key: w - first["complete"] if blocked is None and w is not None
             and first["complete"] is not None else None
        for key, w in first.items() if key != "complete"
    }
    result.update(protocol="19C", example=example, basis=packet.basis,
                  tolerance_nm=LIMIT, error_mK=1000. * packet.error_K,
                  heater_end_s=packet.end_s, through_wait_s=packet.through_s,
                  full_history_ticks=len(packet.readings),
                  full_history_measurements=4*len(packet.readings),
                  first_conflict_wait_s=blocked, most_recent_tick=now,
                  first_observed_opportunities=opportunities,
                  observed_wait_difference_s=differences,
                  changes_control_at_current_tick=bool(blocked is None and
                      now["complete"] <= LIMIT < now["control"]),
                  heater_sha256=packet.heater_sha256, consumed_temperature_sha256=packet.prefix_sha256,
                  numerical_source_sha256=SOURCE_SHA256.copy(),
                  scope="Offline bound on XYZ carryover in one matched 256 s cycle. No hardware action.")
    return result, history


def assess(heater=None, temperatures=None, *, error_mK=None, through_s=None, basis="rise",
           confirm_calibration=False, confirm_frame=False, confirm_history=False,
           confirm_origin=False, example=False):
    """Return one advisory and the per-tick record. No acquisition or hardware access."""
    confirmations = (confirm_calibration, confirm_frame, confirm_history, confirm_origin)
    if example:
        require(heater is None and temperatures is None and basis == "rise" and not any(confirmations),
                "Keep the demonstration separate from measurements and confirmations")
        heater = observed.EXAMPLE / "heater_A.csv"
        temperatures = EXAMPLE
        error_mK = 1.0 if error_mK is None else error_mK
    else:
        missing = observed._approval(error_mK, confirm_calibration, confirm_frame, confirm_history)
        if confirm_origin is not True:
            missing.append("common origin and fixed thermal and mechanical response")
        if not heater or not temperatures:
            missing.append("both local CSV files")
        if missing:
            return observed.withheld("Missing " + ", ".join(missing)), []

    packet = prepare_arrays(heater, temperatures, error_mK=error_mK, basis=basis, through_s=through_s)
    if example:
        _example_checks(packet)
    elif _copied_example(packet):
        return observed.withheld("Recognized the supplied synthetic heating trace. Use --example."), []

    ctl, setup = _setup()
    # Pass the complete cold-start prefix, never a copy beginning at shutdown.
    curves, conflict = ctl.full(setup, packet.knots, packet.readings, packet.baseline, packet.error_K)
    return _summarize(packet, curves, conflict, example)


def display(out):
    print("19C | Four probes from cold start | 1 nm XYZ |", out["status"])
    print(out["reason"])
    if "most_recent_tick" in out:
        row = out["most_recent_tick"]
        print(f"Heater program ends at {out['heater_end_s']} s. Latest time {row['time_s']} s, "
              f"extra wait {row['wait_s']} s.")
        print(f"{out['full_history_ticks']} simultaneous ticks, {out['full_history_measurements']:,} "
              f"scalar readings. Total error allowance {out['error_mK']:g} mK.")
        print("Rule                    Current nm  First wait s  First pixel s  Pair end s  Difference s")
        for key, label in METHODS.items():
            v = row[key]
            value = "invalid" if v is None else f"{v:.8g}"
            crossing = out["first_observed_opportunities"][key]
            wait, pixel, end = ("-", "-", "-") if crossing is None else (
                str(crossing["wait_s"]), f"{crossing['first_exposure_s']:.6f}",
                str(crossing["paid_pair_wall_s"]))
            delta = out["observed_wait_difference_s"].get(key)
            diff = "-" if delta is None else f"{delta:+d}"
            print(f"{label:<23}{value:>11}{wait:>14}{pixel:>15}{end:>12}{diff:>14}")
        print("Difference = other first wait minus 19C first wait. A dash means no comparison.")
        if out["first_conflict_wait_s"] is not None:
            print("Earlier crossings are historical only. A conflict blocks further advice.")
        else:
            print("1 nm condition met at latest tick:", "yes" if row["model_meets_limit"] else "no")
            print("Joint contrasts change the control decision at this tick:",
                  "yes" if out["changes_control_at_current_tick"] else "no")
    print("Conditional action flag:", str(out["action_flag"]).lower())
    print("Offline model only. Independently check the instrument. No hardware command.")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", action="store_true", help="saved cycle A, demonstration only")
    mode.add_argument("--heater", type=Path, help="completed nonnegative stage program from tick 0")
    cli.add_argument("--temperatures", type=Path, help="stage and four readings at every tick from zero")
    cli.add_argument("--basis", choices=("rise", "cold-row"), default="rise",
                     help="cold-subtracted rise in K, or positive absolute K starting at equilibrium")
    cli.add_argument("--error-mK", "--error-mk", dest="error_mK", type=allowance,
                     help="simultaneous absolute error on all cold-subtracted readings, mK")
    cli.add_argument("--through-s", type=int, help="last included whole second after program end, 0..1800")
    cli.add_argument("--confirm-calibration", action="store_true", help="verify the 5 percent model box")
    cli.add_argument("--confirm-frame", action="store_true", help="verify the matched 256 s frame")
    cli.add_argument("--confirm-history", action="store_true", help="verify cold start, lags and no reheating")
    cli.add_argument("--confirm-origin", action="store_true", help="verify common origin and fixed loads")
    cli.add_argument("--timeline", type=Path, help="write a new CSV of bounds for waits 0..W")
    cli.add_argument("--json", action="store_true", help="show the structured summary")
    args = cli.parse_args(argv)
    try:
        if args.timeline:
            require(not args.timeline.exists() and not args.timeline.is_symlink(),
                    "Choose a new timeline filename")
        out, rows = assess(**{k: v for k, v in vars(args).items() if k not in ("json", "timeline")})
        if args.timeline and rows:
            with args.timeline.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
    except (ValueError, TypeError, ArithmeticError, AssertionError, OSError, KeyError,
            RuntimeError, ImportError, csv.Error, AttributeError, IndexError, MemoryError) as exc:
        reason = (exc.strerror or "File error") if isinstance(exc, OSError) else str(exc)
        out = observed.withheld(reason or "Invalid history or unavailable model", "REFUSED")
    if args.json:
        print(json.dumps(out, allow_nan=False, indent=2))
    else:
        display(out)
    return {"WITHHOLD": 3, "REFUSED": 2}.get(out["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
