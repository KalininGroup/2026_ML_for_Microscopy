"""Offline 19S check of one matched 1 nm repeat with sparse temperature reports."""
from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODULES = HERE.parent / "channels"
EXAMPLES = HERE / "channel-example"
AGES = (0, 5, 15, 35, 65, 110, 180, 280)
PICKS = {"NE": (3,), "SE+NE": (1, 3)}
DEMO = {
    "NE": "13bf4b93dbe251cbcfc58f71b84f63aa7d73c71d7f3aead384fa07912458a12b",
    "SE+NE": "4be75cae195e3890db274984519f763f64959ec919180fa0b87686f7b2f506c8",
}
STOP = ("Withhold after any reheating, filter reset, missed report or clock change. "
        "Internal filters must keep updating at 1 Hz between reports.")
LIMIT = ("Only transmitted values are reduced. Both plans missed the modeled "
         "short-delay criterion at 3 mK.")
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR", "NUMBA"):
        os.environ[lib+"_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
sys.path.insert(0, str(HERE))
import observed
from forms16 import allowance, number, require


class MissingReport(ValueError):
    """No scheduled decision can replace a lost measurement."""


def _unique(pairs):
    require(len(pairs) == len(dict(pairs)), "Duplicate JSON key")
    return dict(pairs)


def _reading(row, label, expected, names):
    require(type(row) is dict and set(row) == {label, *names},
            "Supply only the selected channels and the exact timestamp field")
    require(type(row[label]) is int and row[label] == expected, f"Expected {label} = {expected}")
    values = [row[name] for name in names]
    require(all(type(x) in (float, int) and math.isfinite(x) for x in values),
            "Each selected channel requires a finite reading in K")
    return values


def reports(path, end, error_K, *, example=False):
    """Never load an absent channel or fill a missed report."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink() and path.stat().st_size <= 16_384,
            "Expected a regular JSON file of at most 16 KiB")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique,
                      parse_float=number, parse_constant=number)
    if isinstance(data, dict) and (not data.get("cold") or not data.get("reports")):
        raise MissingReport("Missing the measured cold baseline or the wait-zero report")
    require(type(data) is dict and set(data) == {"policy", "heater_end_s", "as_of_wait_s", "cold", "reports"},
            "Expected exactly policy, heater_end_s, as_of_wait_s, cold and reports")
    key = data["policy"]
    require(isinstance(key, str) and key in PICKS, "Choose NE or SE+NE before collecting data")
    require((digest == DEMO[key]) if example else (digest not in DEMO.values()),
            "Use --example for the original demonstration files only")
    require(type(data["heater_end_s"]) is int and data["heater_end_s"] == end,
            "Heater end disagrees with the reported time origin")
    now = data["as_of_wait_s"]
    require(type(now) is int and 0 <= now <= 1800, "Use whole waits 0 through 1800")
    fields = [s+"_K" for s in key.split("+")]
    baseline = _reading(data["cold"], "time_s", 0, fields)
    due = [s for s in AGES if s <= now]
    rows = data["reports"]
    if type(rows) is list and len(rows) < len(due):
        raise MissingReport(f"Missing scheduled observations. Required wait seconds are {due}")
    require(type(rows) is list and len(rows) == len(due),
            f"Expected exactly these elapsed reports in order: {due}")
    y = [_reading(row, "wait_s", t, fields) for t, row in zip(due, rows, strict=True)]
    for row in y:
        require(all(math.isfinite(x-b) and x-b >= -error_K for x,b in zip(row,baseline,strict=True)),
                "A report conflicts with the cold datum or error allowance")
    return key, now, baseline, y, digest


@lru_cache(maxsize=1)
def _setup():
    require(__debug__, "Keep Python assertions enabled")
    folder = MODULES.resolve()
    names = ("subset19", "lag18", "kernel18", "rescan15", "physics", "reset_bound", "robust_bound")
    require(all((folder/(n+".py")).is_file() for n in names), "Incomplete sibling channels directory")
    sys.path.insert(0, str(folder))
    try:
        import subset19, lag18, kernel18, rescan15
    finally:
        sys.path.pop(0)
    for name in names:
        loaded = sys.modules.get(name)
        require(loaded is not None and Path(loaded.__file__).resolve() == folder/(name+".py"),
                f"Wrong source for {name}. Use a fresh process with the packaged modules")
    require(tuple(subset19.AGES) == AGES and all(subset19.PLANS[k] == v for k,v in PICKS.items()),
            "Unexpected reporting plan")
    require(rescan15.START == kernel18.FIRST == observed.FIRST_S == 96.0041015625
            and rescan15.END == 1800 and tuple(lag18._LAG) == (1.2, 1.9, 2.6, 3.3),
            "Wrong raster, lag or wait limits")
    m = rescan15.setup()
    return subset19, kernel18, lag18.prepare(m), kernel18.prepare(m)


def _opportunity(t, end, count):
    if t is None:
        return None
    return dict(wait_s=t, restart_s=end+t, first_exposure_s=end+t+observed.FIRST_S,
                paid_pair_wall_s=end+t+256,
                scalar_reports_including_cold=count*(1+sum(w <= t for w in AGES)))


def _evaluate(knots, key, now, baseline, y, e, example):
    import numpy as np
    sub, kernel, lag, forward = _setup()
    next_due = next((s for s in AGES if s > now), None)
    # End immediately before another report would be required. This permits
    # between-report prediction without inventing a measurement at a later tick.
    horizon = 1800 if next_due is None else next_due-1
    p = np.asarray(knots, float)
    ix = sub.PLANS[key]
    public = sub.schedule(lag, p)
    guard, simple, bad = sub.predict(lag, public, ix, np.asarray(y, float),
                                     np.asarray(baseline, float), e, last=horizon)
    command = kernel.command(forward, p)[:horizon+1]
    require(all(a.shape == (horizon+1,) for a in (guard, simple, bad, command)), "Wrong output clock")
    if np.any(bad):
        return observed.withheld(f"Model conflict at wait {int(np.flatnonzero(bad)[0])} s. "
                                 "Withhold even if the command-only bound appears sufficient")
    # Same protected policy and elementary comparator as the frozen channel test.
    curves = {key: np.minimum(command, guard), "simple_"+key: np.minimum(command, simple),
              "command": command}
    end = int(knots[-1][0])
    summaries = {}
    for name, curve in curves.items():
        require(np.isfinite(curve).all() and np.all(curve >= 0.), "No finite usable upper bound")
        first = next((w for w in range(now+1) if curve[w] <= 1.), None)
        future = next((w for w in range(now, horizon+1) if curve[w] <= 1.), None)
        count = 0 if name == "command" else len(ix)
        summaries[name] = dict(current_nm=float(curve[now]),
                               first_historical=_opportunity(first, end, count),
                               first_supported_from_now=_opportunity(future, end, count))
    supported = summaries[key]["current_nm"] <= 1.
    forecast = summaries[key]["first_supported_from_now"]
    if example:
        out = observed.withheld("Recorded simulation only. No instrument authorization.", "EXAMPLE_ONLY")
    elif supported:
        out = dict(status="MODEL_SUPPORTS_REPEAT", action_flag=True, hardware_command=False,
                   independent_check_required=True, reason="One matched repeat is supported at this tick.")
    elif forecast is not None:
        out = observed.withheld(f"Continue at ambient. Recheck at wait {forecast['wait_s']} s.")
    elif next_due is not None:
        out = observed.withheld(f"No supported tick before the next required report at {next_due} s.")
    else:
        out = observed.withheld("No supported tick in the remaining 1,800 s decision window.")
    out.update(policy=key, as_of_wait_s=now, next_required_wait_s=next_due,
               forecast_through_wait_s=horizon, bounds=summaries, current_model_support=supported,
               received_scalars=len(ix)*(1+len(y)), tolerance_nm=1., heater_end_s=end)
    return out


def assess(heater=None, report_file=None, *, error_mK=None, confirm_calibration=False,
           confirm_frame=False, confirm_history=False, confirm_origin=False,
           confirm_filters=False, demo_policy=None):
    """Use only the preselected policy's measurements. Return an advisory, never a command."""
    demo = demo_policy is not None
    confirmations = (confirm_calibration, confirm_frame, confirm_history, confirm_origin, confirm_filters)
    if demo:
        require(demo_policy in PICKS and not any(confirmations) and not heater and not report_file,
                "The example cannot mix instrument data or confirmations")
        heater = observed.EXAMPLE/"heater_A.csv"
        report_file = EXAMPLES/(demo_policy+".json")
        error_mK = 1. if error_mK is None else error_mK
    else:
        missing = observed._approval(error_mK, confirm_calibration, confirm_frame, confirm_history)
        if confirm_origin is not True:
            missing.append("fixed shared origin, heater gains and mechanical loads")
        if confirm_filters is not True:
            missing.append("known sensor geometry and continuous internal 1 Hz filter updates")
        if not heater or not report_file:
            missing.append("heater and selected report files")
        if missing:
            return observed.withheld("Missing " + ", ".join(missing))
    require(not isinstance(error_mK, bool), "Specify a numeric simultaneous error in mK")
    err = allowance(error_mK)/1000.
    knots, heater_sha = observed._heater(heater)
    if demo:
        require(heater_sha == "dcb9f958feb3942ea01d60fe5e85108885a5ee78cafb42c19ab747143c88dd25",
                "Restore the archived cycle A heater")
    try:
        key, now, cold, y, digest = reports(report_file, knots[-1][0], err, example=demo)
    except MissingReport as error:
        return observed.withheld(str(error))
    require(not demo or key == demo_policy, "Wrong example channel selection")
    answer = _evaluate(knots, key, now, cold, y, err, demo)
    answer.update(policy=key, error_mK=1000.*err, example=demo, heater_sha256=heater_sha,
                  report_sha256=digest, stop_conditions=STOP)
    return answer


def display(result):
    print(result["status"], " • ", result.get("policy", "19S"))
    print(result["reason"])
    if "bounds" not in result:
        return
    print(f"Wait {result['as_of_wait_s']} s. {result['received_scalars']} scalar values including cold. "
          f"Simultaneous allowance {result['error_mK']:g} mK.")
    print("Rule             Bound nm    First seen    From now    Full pair")
    for key, method in result["bounds"].items():
        first, next_slot = method["first_historical"], method["first_supported_from_now"]
        then = f"{first['wait_s']} s" if first else "—"
        now = f"{next_slot['wait_s']} s" if next_slot else "—"
        pair = f"{next_slot['paid_pair_wall_s']} s" if next_slot else "—"
        print(f"{key:<14}{method['current_nm']:>11.6g}{then:>14}{now:>12}{pair:>13}")
    print(f"Forecast stops at wait {result['forecast_through_wait_s']} s. "
          f"Conditional action flag {str(result['action_flag']).lower()}.")
    if result["next_required_wait_s"] is not None:
        print(f"New report required at wait {result['next_required_wait_s']} s before proceeding.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", action="store_true", help="replay archived cycle A for both channel choices")
    mode.add_argument("--heater", type=Path, help="operator heater CSV")
    parser.add_argument("--reports", type=Path, dest="report_file", help="only scheduled JSON readings")
    parser.add_argument("--policy", choices=tuple(PICKS), help="restrict --example to a single plan")
    parser.add_argument("--error-mK", "--error-mk", dest="error_mK", type=allowance,
                        help="simultaneous absolute error in mK after cold subtraction")
    parser.add_argument("--confirm-calibration", action="store_true", help="verify the stated 5 percent box")
    parser.add_argument("--confirm-frame", action="store_true", help="verify the matched 256 s scan")
    parser.add_argument("--confirm-history", action="store_true", help="confirm equilibrium and no reheating")
    parser.add_argument("--confirm-origin", action="store_true", help="confirm shared time origin and fixed loads")
    parser.add_argument("--confirm-filters", action="store_true", help="verify 1 Hz updates even when silent")
    parser.add_argument("--json", action="store_true", help="print structured decisions")
    args = parser.parse_args(argv)
    if args.policy and not args.example:
        parser.error("The actual channel plan must be declared in the JSON file")
    choices = ([args.policy] if args.policy else list(PICKS)) if args.example else [None]
    inputs = {k:v for k,v in vars(args).items() if k not in ("example", "policy", "json")}
    try:
        results = [assess(demo_policy=key, **inputs) for key in choices]
    except (OSError, ValueError, RuntimeError, ArithmeticError, TypeError, ImportError, csv.Error,
            KeyError, AssertionError, AttributeError, IndexError) as exc:
        reason = (exc.strerror or "File error") if isinstance(exc, OSError) else str(exc)
        results = [observed.withheld(reason or "Invalid input or unavailable model", "REFUSED")]
    if args.json:
        print(json.dumps(dict(decisions=results, warning=STOP, applicability=LIMIT), indent=2, allow_nan=False))
    else:
        for row in results:
            display(row)
        print(STOP)
        print(LIMIT)
        print("Forecasts are conditional. Verify the current tick independently. No hardware action is taken.")
    return max({"REFUSED":2, "WITHHOLD":3}.get(r["status"], 0) for r in results)


if __name__ == "__main__":
    raise SystemExit(main())
