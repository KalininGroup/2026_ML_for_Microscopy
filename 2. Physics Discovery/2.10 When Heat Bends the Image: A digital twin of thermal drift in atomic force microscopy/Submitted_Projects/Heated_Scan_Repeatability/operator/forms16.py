"""Strict local inputs for the operator screen. No numerical model imports."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
import argparse
import csv
import hashlib
import io
import math


SITES = ("SW", "SE", "NW", "NE")
HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"
MODELS = ("nominal", "box5")
MAX_BYTES = 2 * 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def number(text):
    """Reject nonfinite and underflowed readings, also in command line options."""
    try:
        decimal = Decimal(text)
        value = float(decimal)
    except (InvalidOperation, ValueError, TypeError, OverflowError):
        raise ValueError("A measurement or option is not numeric") from None
    require(math.isfinite(value) and (value != 0 or decimal == 0),
            "A measurement or option is nonfinite or outside double precision")
    return value


def positive(text):
    x = number(text)
    require(x > 0, "Tolerance must be positive")
    return x


def allowance(text):
    x = number(text)
    require(x >= 0 and (x == 0 or x/1000 > 0), "Use a nonnegative total error in mK")
    return x


def parser():
    p = argparse.ArgumentParser(
        description="Offline stage scan and repeat-minus-cold XYZ check. No hardware connection.",
        epilog="For the separate reference monitor use: run_full.py marker --demo",
        allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--example", action="store_true", help="use supplied synthetic CSV fixtures")
    source.add_argument("--heater", type=Path, help="time_s,stage_rise_K file for the forward model")
    p.add_argument("--temperatures", type=Path, help="one to four measured 1 Hz corner channels in one CSV")
    p.add_argument("--basis", choices=("rise", "cold-row"), default="rise",
                   help="bias-corrected rises in K, or absolute K with cold baseline in row zero")
    p.add_argument("--model", choices=MODELS, help="nominal or specified 5 percent box for the reset screen")
    p.add_argument("--tolerance-nm", type=positive, default=1.,
                   help="maximum XYZ carryover in nm, default 1")
    p.add_argument("--error-mK", "--error-mk", dest="error_mK", type=allowance,
                   help="simultaneous total upper error in mK including baseline and measurement errors")
    p.add_argument("--confirm-calibration", action="store_true",
                   help="attest the selected calibration, history and error assumptions listed in README.md")
    p.add_argument("--check-only", action="store_true", help="skip the forward model and its plots")
    p.add_argument("--out", type=Path, help="a new report directory, required unless using --check-only")
    p.add_argument("--json", action="store_true", help="print the machine-readable decision")
    return p


def options(argv):
    p = parser()
    args = p.parse_args(argv)
    if not args.out and not args.check_only:
        p.error("Set --out to a new directory or choose --check-only")
    if args.example:
        if args.temperatures or args.confirm_calibration or args.basis != "rise":
            p.error("The example uses only its supplied synthetic rise file and cannot assert calibration")
        args.heater = EXAMPLES / "heater.csv"
        args.temperatures = EXAMPLES / "readings.csv"
        args.model = args.model or "box5"
        args.error_mK = 3. if args.error_mK is None else args.error_mK
    return args


@dataclass(frozen=True)
class Readings:
    sites: tuple[str, ...]
    times: tuple[int, ...]
    rise_K: tuple[tuple[float, ...], ...]
    stage_K: tuple[float, ...] | None
    digest: str


def read_series(path, basis):
    """Read without averaging, filling gaps, inferring sensor names or re-zeroing."""
    path = Path(path)
    require(path.is_file() and not path.is_symlink(), "Use a regular thermometer CSV")
    with path.open("rb") as f:
        raw = f.read(MAX_BYTES+1)
    return parse_series(raw, basis)


def parse_series(raw, basis):
    require(basis in ("rise", "cold-row"), "Choose rise or cold-row for the temperature basis")
    require(0 < len(raw) <= MAX_BYTES, "Thermometer CSV must be nonempty and at most 2 MiB")
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next(reader, [])
    require(header and header[0] == "time_s", "First thermometer field must be time_s")
    stage = header[1:2] == ["stage_rise_K"]
    offset = 2 if stage else 1
    columns = header[offset:]
    require(1 <= len(columns) <= 4 and len(set(columns)) == len(columns)
            and all(c in {s+"_K" for s in SITES} for c in columns),
            "Choose 1–4 distinct columns from SW_K, SE_K, NW_K and NE_K")
    ticks, values, stage_K = [], [], []
    for row in reader:
        require(len(row) == len(header) and all(x.strip() for x in row),
                f"Missing or extra field at thermometer line {reader.line_num}")
        try:
            t = Decimal(row[0])
            require(t.is_finite() and 0 <= t <= 2**52 and t == int(t),
                    "time_s requires a nonnegative whole second")
            t = int(t)
            require(not ticks or t == ticks[-1]+1, "Use consecutive 1 Hz observations without gaps")
            if stage:
                stage_K.append(number(row[1]))
            readings = tuple(number(x) for x in row[offset:])
            if basis == "cold-row":
                require(all(x > 0 for x in readings), "Cold-row mode requires absolute Kelvin readings")
            ticks.append(t)
            values.append(readings)
        except (InvalidOperation, ValueError, OverflowError) as exc:
            raise ValueError(f"Invalid thermometer line {reader.line_num}. {exc}") from None
    require(ticks, "The thermometer CSV needs at least one observation")
    if basis == "cold-row":
        require(ticks[0] == 0, "Unheated baseline must be recorded at t = 0")
        baseline = values[0]
        values = [tuple(y-b for y, b in zip(row, baseline, strict=True)) for row in values]
    return Readings(tuple(x[:-2] for x in columns), tuple(ticks), tuple(values),
                    tuple(stage_K) if stage else None, hashlib.sha256(raw).hexdigest())


def blockers(args, series, end_s):
    """No release if the physical calibration or required history is missing."""
    reasons = []
    if not args.example and not args.confirm_calibration:
        reasons.append("No verified apparatus and history declaration. Review the calibration checklist.")
    if not args.model:
        reasons.append("No supported apparatus model selected.")
    if args.error_mK is None:
        reasons.append("No simultaneous upper error allowance was supplied.")
    if series is None:
        reasons.append("No independent corner measurements were supplied. Simulated probes cannot replace them.")
        return reasons
    if series.times[-1] < end_s:
        reasons.append("No complete thermometer tick at or after the end of the heater program.")
    if series.stage_K is not None:
        for t, u in zip(series.times, series.stage_K, strict=True):
            if u < 0. or ((t == 0 or t >= end_s) and u != 0.):
                reasons.append(f"Stage history is incompatible at {t} s. Discard carried bounds after reheating.")
                break
    if args.error_mK is not None:
        e = args.error_mK/1000.
        for t, row in zip(series.times, series.rise_K, strict=True):
            for site, y in zip(series.sites, row, strict=True):
                if (not math.isfinite(y+e)) or y+e < 0 or (t == 0 and abs(y) > e):
                    reasons.append(f"{site} is inconsistent with the cold baseline or nonnegative rise at {t} s.")
                    return reasons
    return reasons
