"""Offline four-corner cooling check for one repeat in the 16C calibration box.

Only recorded sensor history through the selected tick enters the observer.
The portable cooling modules supply all model calculations. No hardware I/O.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
EXAMPLE = HERE / "observed-example"
COOLING = HERE.parent / "cooling"
MAX_WAIT = 1800
FIRST_S = 96.0041015625
SITES = ("SW", "SE", "NW", "NE")
HEADER = ("time_s", "stage_rise_K", "SW_K", "SE_K", "NW_K", "NE_K")
ALERT = ("Offline model only. Use a fresh complete tick and independently verify "
         "instrument readiness. This software cannot authorize hardware operation.")
if __name__ == "__main__":
    sys.dont_write_bytecode = True
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR", "NUMBA"):
        os.environ[lib+"_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

sys.path.insert(0, str(HERE))
import forms16 as forms
from forms16 import require


@dataclass(frozen=True)
class Prefix:
    """Read-only arrays. Cooling readings are cold-referenced K in SW, SE, NW, NE order."""
    knots: object
    readings: object
    baseline: object
    error_K: float
    end_s: int
    through_s: int
    heater_sha256: str
    prefix_sha256: str
    basis: str


def _tick(text):
    try:
        q = Decimal(text)
        require(q.is_finite() and 0 <= q <= 2048+MAX_WAIT and int(q) == q,
                "Use nonnegative whole seconds on the common clock")
        return int(q)
    except (InvalidOperation, OverflowError):
        raise ValueError("Invalid whole-second timestamp") from None


def _heater(path):
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Expected a regular heater CSV")
    with path.open("rb") as f:
        raw = f.read(32_001)
    require(0 < len(raw) <= 32_000, "Invalid heater file size")
    rows = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    require(next(rows, None) == ["time_s", "stage_rise_K"], "Expected time_s,stage_rise_K")
    knots = []
    for row in rows:
        require(len(row) == 2 and len(knots) < 128, "Expected 2 columns and at most 128 heater knots")
        t, rise = _tick(row[0]), forms.number(row[1])
        require(t <= 2048 and (not knots or t > knots[-1][0]), "Heater time must increase through at most 2048 s")
        require(0 <= rise <= 30, "Use nonnegative stage-only rise up to 30 K")
        knots.append((t, rise))
    require(len(knots) >= 3 and knots[0] == (0, 0.) and knots[-1][1] == 0.
            and any(v > 0 for _, v in knots), "Expected heating from equilibrium back to zero stage rise")
    return knots, hashlib.sha256(raw).hexdigest()


def _temperature_prefix(path, end_s, through_s):
    """Read no later row, including a malformed future row. One CSV record per line."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Expected a regular temperature CSV")
    if through_s is not None:
        require(type(through_s) is int and 0 <= through_s <= MAX_WAIT, "Choose an extra wait from 0 to 1800 s")
    with path.open("rb") as stream:
        header = stream.readline(1025)
        fields = next(csv.reader([header.decode("utf-8-sig")], strict=True), [])
        require(tuple(fields) == HEADER, "Expected exactly "+",".join(HEADER))
        lines = [header]
        start = None
        while True:
            if start is not None and through_s is not None and len(lines)-1 == end_s+through_s-start+1:
                break
            line = stream.readline(1025)
            if not line:
                break
            require(len(line) <= 1024 and line.strip(), "Missing or oversized thermometer line")
            if start is None:
                values = next(csv.reader([line.decode("utf-8")], strict=True))
                start = _tick(values[0])
                require(start in (0, end_s), "Temperatures must start at cold tick 0 or the exact final heater tick")
            require(len(lines)-1 <= end_s+MAX_WAIT-start, "More than 1800 extra seconds supplied")
            lines.append(line)
    return b"".join(lines)


def prepare_arrays(heater, temperatures, *, error_mK, basis="rise", through_s=None):
    """Parse and freeze one observed prefix. No forward or hidden-state solver.

    Time is absolute seconds from the first heater knot. through_s is extra
    ambient time after the final knot, including the requested endpoint. The
    two bases are documented in OBSERVED.md. No offset is removed twice.
    """
    import numpy as np

    require(not isinstance(error_mK, bool) and error_mK is not None,
            "Supply the actual simultaneous error allowance in mK")
    err = forms.allowance(error_mK)/1000.
    knots, source_hash = _heater(heater)
    end = knots[-1][0]
    raw = _temperature_prefix(temperatures, end, through_s)
    series = forms.parse_series(raw, basis)
    require(series.sites == SITES and series.stage_K is not None,
            "All four ordered channels and the stage log are required")
    w = series.times[-1]-end
    require(0 <= w <= MAX_WAIT and (through_s is None or w == through_s),
            "Need a released reading from the final heater tick through the requested wait")
    start = end-series.times[0]
    require(start >= 0 and series.times[start] == end, "Missing the first cooling tick")
    k = np.asarray(knots, dtype=float)
    log = np.asarray(series.stage_K, dtype=float)
    require(np.all(log >= 0.) and np.all(log[start:] == 0.),
            "The stage must remain unheated. Discard this prefix after any new heating")
    if start:
        commanded = np.interp(series.times[:start], k[:, 0], k[:, 1])
        require(np.allclose(commanded, log[:start], atol=1.e-9, rtol=0.),
                "Pre-cooling stage log disagrees with the supplied command")
    values = np.asarray(series.rise_K, dtype=float)
    require(np.isfinite(values).all() and not np.any(values < -err),
            "A channel is inconsistent with a nonnegative temperature rise and the declared error")
    if series.times[0] == 0:
        require(np.all(np.abs(values[0]) <= err), "Cold reference conflicts with the stated error")
    y = np.array(values[start:], dtype=float, copy=True)
    require(y.shape == (w+1, 4), "Incomplete four-channel 1 Hz prefix")
    # In cold-row mode the exact recorded cold sample was already subtracted
    # by forms16. Rise mode requires the same operation before data export.
    baseline = np.zeros(4)
    for a in (k, y, baseline):
        a.setflags(write=False)
    return Prefix(k, y, baseline, err, end, w, source_hash, series.digest, basis)


@lru_cache(maxsize=1)
def _setup():
    """Use the staged public model only. Import no study launcher or grader."""
    require(__debug__, "Keep Python assertions enabled")
    import numpy as np
    directory = COOLING.resolve()
    for name in ("rescan15", "physics", "guard16", "robust_bound", "reset_bound"):
        require((directory/(name+".py")).is_file(), f"Missing cooling/{name}.py")
    sys.path.insert(0, str(directory))
    try:
        import rescan15, guard16, physics, robust_bound, reset_bound
    finally:
        sys.path.pop(0)
    for module in (rescan15, guard16, physics, robust_bound, reset_bound):
        require(Path(module.__file__).resolve().parent == directory,
                f"Another module shadows cooling/{module.__name__}.py. Use a fresh process")
    require(tuple(physics.CORNERS) == SITES and tuple(physics.CORNERS.values()) == (0,8,27,35)
            and tuple(physics.LAG) == (1.2,1.9,2.6,3.3), "Incompatible nominal sensors")
    require((guard16.R_MIN, guard16.R_MAX, guard16.RHO) == (.95, 1.05, .05)
            and guard16.FIRST == rescan15.START == FIRST_S
            and rescan15.END == MAX_WAIT, "Unsupported calibration box or first exposure")
    raster = (96.+1.25*np.arange(128)[:,None]+1.05*(np.arange(128)+.5)/128.).ravel()
    require(np.array_equal(raster, rescan15.TIMES), "The reference raster clock has changed")
    m = rescan15.setup()
    g = guard16.prepare(m, first_time_s=FIRST_S, max_wait=MAX_WAIT)
    return rescan15, guard16, m, g


def _curves(prefix):
    """Selected physical branch from 16C. All observations stop at wait W."""
    import numpy as np
    a, modal, m, g = _setup()
    p, y, b, err = prefix.knots, prefix.readings, prefix.baseline, prefix.error_K
    n = len(y)
    require(y.shape == (prefix.through_s+1, 4) and 1 <= n <= MAX_WAIT+1,
            "Invalid prepared prefix length")
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        detail = modal.predict(g, p, y, b, error_K=err, details=True)
        carry = g.carry[:n]
        # Match 16C guarded(): use the same allowance for four, HF and the
        # modal observer. The command bound receives no thermometer samples.
        four = carry*np.minimum.accumulate(np.min((y-b+err)*m["box"], axis=1)/carry)
        command = a.command(dict(m, env=m["env"][:n]), p)
        hf = np.minimum(four, command)
        observer = np.minimum(detail["guard"], hf)
    require(all(curve.shape == (n,) for curve in (four, command, hf, observer)),
            "Bound length differs from the released prefix")
    conflict = np.asarray(detail["conflict"], dtype=bool)
    require(conflict.shape == (n,), "Invalid conflict mask")
    return {"observer16_nm": observer, "HF_nm": hf, "four_nm": four, "command_nm": command}, conflict


def _approval(error_mK, confirm_calibration, confirm_frame, confirm_history):
    missing = []
    if confirm_calibration is not True:
        missing.append("verified 5% apparatus and source calibration")
    if confirm_frame is not True:
        missing.append("matched frame, forcing and exposure clock")
    if confirm_history is not True:
        missing.append("initial equilibrium, cold reference and uninterrupted 1 Hz history")
    if error_mK is None:
        missing.append("simultaneous total post-subtraction error in mK")
    return missing


def withheld(reason, status="WITHHOLD"):
    return dict(status=status, reason=str(reason), action_flag=False,
                independent_check_required=True, hardware_command=False)


def assess(heater, temperatures, *, error_mK=None, basis="rise", through_s=None,
           tolerance_nm=1., confirm_calibration=False, confirm_frame=False,
           confirm_history=False, example=False):
    """Return current evidence and chronological comparison. No actuation."""
    missing = _approval(error_mK, confirm_calibration, confirm_frame, confirm_history)
    if missing and not example:
        return withheld("Missing " + ", ".join(missing)), []
    if example:
        heater, temperatures = EXAMPLE/"heater_A.csv", EXAMPLE/"corners_A.csv"
        error_mK = 1. if error_mK is None else error_mK
        basis = "rise"
    tol = forms.positive(tolerance_nm)
    sample = prepare_arrays(heater, temperatures, error_mK=error_mK, basis=basis, through_s=through_s)
    if not example and sample.end_s == 256 and sample.through_s <= 360:
        archived = _temperature_prefix(EXAMPLE/"corners_A.csv", 256, sample.through_s)
        if sample.prefix_sha256 == hashlib.sha256(archived).hexdigest():
            return withheld("The example file is simulated. Run it with --example"), []
    curves, conflict = _curves(sample)
    history = []
    first = dict.fromkeys(curves)
    first_conflict = None
    for tick in range(sample.through_s+1):
        if conflict[tick] and first_conflict is None:
            first_conflict = tick
        row = dict(wait_s=tick, time_s=sample.end_s+tick, conflict=first_conflict is not None)
        for name, curve in curves.items():
            bound = float(curve[tick])
            if first_conflict is None:
                require(math.isfinite(bound) and bound >= 0., "Invalid physical bound")
                row[name] = bound
                if first[name] is None and bound <= tol:
                    first[name] = tick
            else:
                row[name] = None
        row["action_flag"] = bool(not example and not row["conflict"] and row["observer16_nm"] <= tol)
        history.append(row)
    now = history[-1]
    if first_conflict is not None:
        out = withheld(f"Model conflict at wait {first_conflict} s. Do not restart from these readings")
    elif example:
        out = withheld("Recorded simulation only. No physical decision.", "EXAMPLE_ONLY")
    elif now["action_flag"]:
        out = dict(status="MODEL_SUPPORTS_REPEAT", action_flag=True,
                   independent_check_required=True, hardware_command=False,
                   reason="The declared model supports one matched repeat at the latest supplied tick.")
    else:
        out = withheld("Upper bound exceeds tolerance. Continue ambient monitoring and supply a new tick.")
    different = bool(not now["conflict"] and now["observer16_nm"] <= tol < now["HF_nm"])
    out.update(model="16C fixed 5% box", tolerance_nm=tol, total_error_mK=float(error_mK),
               basis=sample.basis, heater_end_s=sample.end_s, through_wait_s=sample.through_s,
               first_exposure_s=FIRST_S, latest=now, first_met_wait_s=first,
               observer_changes_decision=different, first_conflict_wait_s=first_conflict,
               example=example, heater_sha256=sample.heater_sha256,
               consumed_temperature_sha256=sample.prefix_sha256, scope=ALERT)
    return out, history


def _options(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", action="store_true", help="archived public A thermometer prefix")
    mode.add_argument("--heater", type=Path, help="completed nonnegative stage history")
    parser.add_argument("--temperatures", type=Path, help="four ordered 1 Hz corner channels")
    parser.add_argument("--basis", choices=("rise", "cold-row"), default="rise",
                        help="cold-subtracted K, or absolute K from cold tick zero")
    parser.add_argument("--error-mK", "--error-mk", dest="error_mK", type=forms.allowance,
                        help="simultaneous absolute error after baseline subtraction, in mK")
    parser.add_argument("--through-s", type=int, help="stop at this extra whole second, inclusive")
    parser.add_argument("--tolerance-nm", type=forms.positive, default=1., help="XYZ tolerance, default 1 nm")
    parser.add_argument("--confirm-calibration", action="store_true", help="verify the exact 16C calibration box")
    parser.add_argument("--confirm-frame", action="store_true", help="verify matched XYZ and exposure frame")
    parser.add_argument("--confirm-history", action="store_true", help="verify equilibrium, lag and history")
    parser.add_argument("--timeline", type=Path, help="write per-tick checks to a new CSV")
    parser.add_argument("--json", action="store_true", help="print machine-readable decision")
    args = parser.parse_args(argv)
    if args.example:
        if (args.temperatures or args.basis != "rise" or args.confirm_calibration
                or args.confirm_frame or args.confirm_history):
            parser.error("The archived example cannot use instrument confirmations or custom readings")
    elif not args.temperatures:
        parser.error("Supply --temperatures together with --heater")
    return args


def display(record):
    print(record["status"], " •  Offline matched repeat")
    print(record["reason"])
    if "latest" in record:
        row = record["latest"]
        print(f"At {row['time_s']} s, {row['wait_s']} s past program end. "
              f"XYZ target {record['tolerance_nm']:g} nm, error {record['total_error_mK']:g} mK.")
        print("Bound             Current nm   First wait meeting target")
        for name, title in (("observer16_nm","16C combined"), ("HF_nm","HF"),
                            ("four_nm","Four probes"), ("command_nm","Heater alone")):
            value = "invalid" if row[name] is None else format(row[name], ".9g")
            t = record["first_met_wait_s"][name]
            crossing = "none observed" if t is None else str(t)+" s"
            print(f"{title:<16} {value:>12}   {crossing}")
        print("16C changes this tick versus HF:", "yes" if record["observer_changes_decision"] else "no")
    print("Conditional action flag:", str(record["action_flag"]).lower())
    print(ALERT)


def main(argv=None):
    args = _options(argv)
    try:
        if args.timeline:
            require(not args.timeline.exists() and not args.timeline.is_symlink(),
                    "Choose a new timeline filename")
        options = {k: v for k, v in vars(args).items() if k not in ("json", "timeline")}
        result, history = assess(**options)
        if args.timeline and history:
            with args.timeline.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(history[0]))
                writer.writeheader()
                writer.writerows(history)
    except (ValueError, TypeError, ArithmeticError, KeyError, RuntimeError, OSError,
            AssertionError, csv.Error, ImportError) as error:
        reason = (error.strerror or "File error") if isinstance(error, OSError) else str(error)
        result = withheld(reason or "Invalid input or incompatible model", "REFUSED")
    if args.json:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        display(result)
    return {"WITHHOLD": 3, "REFUSED": 2}.get(result["status"], 0)


if __name__ == "__main__":
    raise SystemExit(main())
