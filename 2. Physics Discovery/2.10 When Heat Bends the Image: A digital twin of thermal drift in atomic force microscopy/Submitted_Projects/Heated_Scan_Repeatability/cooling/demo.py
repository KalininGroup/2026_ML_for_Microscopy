"""Replay fixed Study 16C histories and audit a single repeat scan offline.

No new history, fit, calibration or hardware command. The decision function
receives only the nominal model, completed command and thermometer readings.
The separate evaluator has access to the hidden simulated apparatus.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE / "study"
ROOT_DIGEST = "46c6dd515b96ab3119fbc53d6671cd2cd7c647f8c7162565c66537ab998bc257"
PANELS = {"test": (2560, 4096), "shift": (6656, 512)}
LIMIT = 1.0
CAP = 1800
TOL_NM = 1e-8  # Comparison with archived floats only. Never relax the release test.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_file(path, expected):
    require(path.is_file() and not path.is_symlink() and path.resolve() == path,
            f"Missing or linked file {path.name}")
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == expected, f"Checksum mismatch for {path.name}")
    return raw



# Exact exceptions for local execution records and administrative text.
_DISTRIBUTION = {
  "launch.py": [
    "82a90363a1a8411927244fd884eb41b88db3fc3c80bf8c18e6b9c28d8973395a",
    None
  ],
  "run.sh": [
    "a4e0c80c8bafb1696bd46dc131746f321e82fe6f3043d718ddbe399846a8ccbe",
    None
  ],
  "study/budget.json": [
    "64435f4bc01863ec6d8b7b4531053b4f1fb2580a9228f5ec9a7238f3b7d4c252",
    None
  ],
  "study/grant.json": [
    "14c4ed040dc7c1d81101ed197347860900eb706e860ff03441eece80c7817568",
    None
  ],
  "study/progress.log": [
    "2f054d1117b29c0901ba2c7ee0e43cc04787b7dce871e8436211baf5ab9ba483",
    None
  ]
}

def exported_record(path, expected):
    from hashlib import sha256
    base = Path(__file__).resolve().parents[0]
    key = path.resolve().relative_to(base).as_posix()
    if key not in _DISTRIBUTION:
        return False
    original, published = _DISTRIBUTION[key]
    if original != expected:
        raise ValueError("Unexpected historical digest for " + key)
    if published is None:
        if path.exists() or path.is_symlink():
            raise ValueError("Unexpected administrative file " + key)
    elif sha256(path.read_bytes()).hexdigest() != published:
        raise ValueError("Changed public text " + key)
    return True

def manifest(path, expected, base=None):
    """The signed manifests used here contain only direct children."""
    base = base or path.parent
    entries = {}
    for line in check_file(path, expected).decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        require(name and name == Path(name).name and name not in entries, "Invalid manifest row")
        if not exported_record(base / name, digest):
            check_file(base / name, digest)
        entries[name] = digest
    return entries


def verify_archive():
    # Verify bytes first. Outcome rows are interpreted only after decisions.
    top = manifest(STUDY / "complete.sha256", ROOT_DIGEST)
    design = manifest(STUDY / "design.sha256", top["design.sha256"], HERE)
    check_file(HERE / "design.sha256", top["design.sha256"])
    for module in ("rescan15", "physics", "guard16", "floor16", "reset_bound", "robust_bound"):
        require(module + ".py" in design, f"Missing design entry for {module}")
    trial = manifest(STUDY / "trial.sha256", top["trial.sha256"])
    for group in ("locked", "test-actions", "shift-actions"):
        filename = group + ".sha256"
        manifest(STUDY / filename, trial[filename])


def load_modules():
    # Verify the supplied sources before importing the numerical helpers.
    global np, rescan, modal, floor16
    sys.dont_write_bytecode = True
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    import numpy as np
    sys.path.insert(0, str(HERE))
    try:
        import rescan15 as rescan
        import guard16 as modal
        import floor16
    finally:
        sys.path.pop(0)
    for name in ("rescan15", "physics", "guard16", "floor16", "reset_bound", "robust_bound"):
        require(Path(sys.modules[name].__file__).resolve() == HERE / (name + ".py"),
                f"Unexpected import for {name}")
    require(rescan.END == CAP and rescan.LIM == LIMIT and len(rescan.TIMES) == 16384,
            "Incompatible scan clock or tolerance")


@dataclass(frozen=True)
class Release:
    observer_s: int
    HF_s: int
    observer_bound_nm: float
    preceding_observer_bound_nm: float | None
    HF_at_observer_nm: float
    HF_bound_nm: float


# ---- Decision side. No apparatus realization, trial ID or archive lookup. ----
def bounds(model, guard, program, readings, cold, error_K):
    """One causal value per supplied second, including the program-end sample."""
    count = len(readings)
    detail = modal.predict(guard, program, readings, cold, error_K=error_K, details=True)
    carry = guard.carry[:count]
    sensor = np.min((readings - cold + error_K) * model["box"], axis=1)
    four = carry * np.minimum.accumulate(sensor / carry)
    command = rescan.command(dict(model, env=model["env"][:count]), program)
    hf = np.minimum(four, command)
    observer = np.where(detail["conflict"], np.inf, np.minimum(detail["guard"], hf))
    return observer, hf, detail["conflict"]


def decide(model, guard, program, readings, cold, error_K=0.0):
    """Vectorized scan, then replay each branch on its own truncated prefix."""
    obs, hf, conflict = bounds(model, guard, program, readings, cold, error_K)
    w, h = rescan.first(obs, LIMIT), rescan.first(hf, LIMIT)
    require(0 <= w <= h <= CAP, "No valid pair of uncapped release times")
    require(not conflict[:h+1].any(), "Model conflict before release")
    # The vectorized candidates are checked again without any later readings.
    short = bounds(model, guard, program, readings[:w+1].copy(), cold, error_K)
    long = short if w == h else bounds(model, guard, program, readings[:h+1].copy(), cold, error_K)
    require(rescan.first(short[0], LIMIT) == w and rescan.first(long[1], LIMIT) == h,
            "A truncated history changed a release")
    require(not short[2].any() and not long[2].any(), "Inconsistent prefix")
    return Release(w, h, float(short[0][w]), float(short[0][w-1]) if w else None,
                   float(short[1][w]), float(long[1][h]))


# ---- Evaluator only. Neither the floor nor the realized pass time is observable. ----
def close(x, y, label):
    require(math.isclose(float(x), float(y), rel_tol=0., abs_tol=TOL_NM),
            f"{label} disagrees ({x} vs {y})")


def mechanical_witness(model, program, rates, apparatus):
    """Verify the explicit adverse corner at the second before robust passage."""
    forcing = model["n"].S * np.r_[apparatus["source"], [1.] * 4]
    coeff = apparatus["rate"] * (model["U"].T @ forcing) * rescan.terminal(program, rates)
    floor = floor16.mechanical_floor(model, rates, coeff, details=False)
    w, previous = floor["first_safe_s"], floor["witness_wait_s"]
    require(0 < w <= CAP and previous == w - 1 and not floor["overflow"],
            "Missing uncapped floor or preceding witness")
    lower, upper = floor["witness_lower_nm"], floor["certified_upper_nm"]
    require(lower > LIMIT and upper <= LIMIT, "Inconclusive mechanical boundary")
    stamp = floor["witness_time_s"]
    pixel = int(np.searchsorted(rescan.TIMES, stamp))
    require(pixel < len(rescan.TIMES) and rescan.TIMES[pixel] == stamp, "Invalid witness pixel")
    signs = np.asarray(floor["witness_signs"], dtype=int)
    require(signs.shape == (6, 3) and np.all(np.abs(signs) == 1), "Invalid mechanical corner")
    # Each signed coefficient can move independently by 5% of its magnitude.
    state = np.exp(-rates * (previous + stamp)) * coeff
    load = (state @ model["U"].T) @ model["D"]
    A = model["A"]
    xyz = load @ (A + .05 * np.abs(A) * signs)
    value = float(np.linalg.norm(xyz))
    support = float(np.linalg.norm(np.abs(load @ A) + .05 * (np.abs(load) @ np.abs(A))))
    close(value, support, "Corner versus independent axis support")
    require(value > LIMIT and value + TOL_NM >= lower, "Witness does not clear 1 nm")
    return dict(first_safe_s=int(w), certified_upper_nm=float(upper),
                witness_wait_s=int(previous), witness_time_in_raster_cycle_s=float(stamp),
                pixel_yx=list(divmod(pixel, 128)), witness_signs=signs.tolist(),
                witness_xyz_nm=xyz.tolist(), witness_norm_nm=value, witness_lower_nm=float(lower))


def grade(model, program, rates, realized, apparatus, actions):
    """Evaluate realized motion and the mechanical box after both decisions."""
    tail = np.exp(-(CAP + rescan.START) * rates) @ np.linalg.norm(realized, axis=1)
    require(tail < LIMIT - 1e-7, "Tail beyond the recorded clock is unresolved")
    peaks, monotone = rescan.actual(rates, realized)
    oracle = rescan.first_safe(peaks)
    witness = mechanical_witness(model, program, rates, apparatus)
    w = witness["first_safe_s"]
    require(0 <= oracle <= w <= actions.observer_s <= actions.HF_s <= CAP,
            "Uncapped pass, floor or release order disagrees")
    def peak(wait):
        return float(peaks[wait]) if monotone else rescan.exact(rates, realized, wait)
    errors = {name: peak(wait) for name, wait in (
        ("observer", actions.observer_s), ("HF", actions.HF_s),
        ("mechanics_floor", w), ("oracle", oracle))}
    require(errors["observer"] <= actions.observer_bound_nm + TOL_NM
            and errors["HF"] <= actions.HF_bound_nm + TOL_NM
            and max(errors.values()) <= LIMIT, "Realized displacement failed a release check")
    return dict(realized_first_safe_s=int(oracle), mechanics=witness,
                realized_peak_nm=errors, monotone_norm=bool(monotone))


def replay(record, model, guard, shift):
    # The archive stores fixed apparatus parameters, not thermometer arrays.
    # Reconstruct readings without a random draw. Rates and motions stay here.
    program = np.asarray(record["profile"], dtype=float)
    rates, realized, y, cold = rescan.readout(record, model)
    release = decide(model, guard, program, y, cold)
    noisy = None
    if shift:
        # The registered shift diagnostic has a known 1 mK simultaneous bound.
        noise = .001 * np.sin(.037 * rescan.TICKS[:, None] + np.arange(4) + record["i"])
        noisy = decide(model, guard, program, y + noise, cold, .001)
    evaluation = grade(model, program, rates, realized, record, release)
    return dict(index=record["i"], duration_s=int(program[-1, 0]),
                decision=asdict(release), evaluator=evaluation,
                bounded_1mK_decision=None if noisy is None else asdict(noisy))


def csv_rows(tag, name):
    with (STUDY / f"{tag}-{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_records(tag, results):
    """Read the saved answers only after every requested decision is frozen."""
    start, size = PANELS[tag]
    waits = csv_rows(tag, "waits")
    audit = csv_rows(tag, "audit")
    require(len(waits) == len(audit) == size, "Incomplete panel")
    with np.load(STUDY / f"{tag}-results.npz", allow_pickle=False) as stored:
        cols = {str(name): j for j, name in enumerate(stored["names"])}
        matrix, errors = stored["wait"], stored["errors_nm"]
        bad, durations = stored["invalid"], stored["duration_s"]
    for result in results:
        i = result["index"]
        j = i - start
        row, choices = audit[j], waits[j]
        q, e = result["decision"], result["evaluator"]
        box = e["mechanics"]
        require(int(row["i"]) == int(choices["i"]) == i
                and int(row["duration_s"]) == result["duration_s"]
                and int(row["oracle"]) == e["realized_first_safe_s"]
                and int(row["box"]) == box["first_safe_s"]
                and int(row["conflicts"]) == 0, f"History {i}: archived audit differs")
        close(box["certified_upper_nm"], row["box_upper"], f"History {i} upper bound")
        close(box["witness_lower_nm"], row["preceding_witness"], f"History {i} lower bound")
        times = dict(observer=q["observer_s"], HF=q["HF_s"], mechanics_floor=box["first_safe_s"],
                     oracle=e["realized_first_safe_s"])
        noisy = result["bounded_1mK_decision"]
        if noisy:
            times.update(noise_observer=noisy["observer_s"], noise_HF=noisy["HF_s"])
        for name, wait in times.items():
            col = cols[name]
            require(wait == int(choices[name]) == int(matrix[j, col]) and not bad[j, col]
                    and int(durations[j, col]) == result["duration_s"] + wait + 256,
                    f"History {i}: archived {name} wait, status or cost differs")
            if name in e["realized_peak_nm"]:
                close(e["realized_peak_nm"][name], errors[j, col], f"History {i} {name} peak")


def summarize(tag, results, complete):
    n = len(results)
    def mean(xs):
        return math.fsum(xs) / n
    observer = [r["decision"]["observer_s"] for r in results]
    hf = [r["decision"]["HF_s"] for r in results]
    floor = [r["evaluator"]["mechanics"]["first_safe_s"] for r in results]
    oracle = [r["evaluator"]["realized_first_safe_s"] for r in results]
    groups = {"observer": observer, "HF": hf, "mechanics_floor": floor, "oracle": oracle}
    if tag == "shift":
        for key in ("observer", "HF"):
            groups["noise_" + key] = [r["bounded_1mK_decision"][key + "_s"] for r in results]
    average = {name: mean(waits) for name, waits in groups.items()}
    rates = {name: 3600 * n / sum(r["duration_s"] + w + 256 for r, w in zip(results, waits))
             for name, waits in groups.items()}
    at_floor = sum(x == y for x, y in zip(observer, floor))
    if complete:
        require(n == PANELS[tag][1], "Incomplete batch")
        archived = {r["method"]: r for r in csv_rows(tag, "outcomes")}
        for name, value in average.items():
            r = archived[name]
            require(int(r["n"]) == n and int(r["deferred"]) == int(r["fail"]) == 0
                    and math.isclose(float(r["mean_wait_s"]), value, abs_tol=1e-10)
                    and math.isclose(float(r["valid_per_hr"]), rates[name], abs_tol=1e-10),
                    f"{tag}: {name} aggregate mismatch")
        require(at_floor == n, f"{tag}: some recorded waits missed the mechanical floor")
    return dict(panel=tag, histories=n, observer_at_floor=at_floor, mean_wait_s=average,
                mean_saved_vs_HF_s=average["HF"] - average["observer"],
                observer_earlier_than_HF=sum(x < y for x, y in zip(observer, hf)),
                simulated_valid_first_repeats_per_hour=rates)


def selected_records(tag, wanted):
    offset, count = PANELS[tag]
    with (STUDY / f"{tag}-inputs.jsonl").open(encoding="utf-8") as f:
        for j, line in enumerate(f):
            i = offset + j
            if wanted is not None and i not in wanted:
                continue
            record = json.loads(line)
            require(record["i"] == i and j < count, f"Unexpected {tag} input index")
            yield record


def describe(record):
    e, a = record["evaluator"], record["decision"]
    m = e["mechanics"]
    print(f"\nHistory {record['index']} | {record['duration_s']} s completed heater program")
    print("Wait from the end of the program, in whole seconds")
    print(f"  Observer     {a['observer_s']:4d} s   bound {a['observer_bound_nm']:.9f} nm")
    print(f"  HF           {a['HF_s']:4d} s   bound {a['HF_bound_nm']:.9f} nm")
    print(f"  Saved        {a['HF_s'] - a['observer_s']:4d} s   HF at observer release "
          f"{a['HF_at_observer_nm']:.9f} nm")
    if record["bounded_1mK_decision"]:
        other = record["bounded_1mK_decision"]
        print(f"  1 mK diagnostic: observer {other['observer_s']} s, HF {other['HF_s']} s")
    print("Evaluator only | information unavailable at decision time")
    print(f"  Realized apparatus first passing wait    {e['realized_first_safe_s']} s")
    print(f"  First wait protecting all allowed loads  {m['first_safe_s']} s")
    print(f"  Bound at that wait and later             {m['certified_upper_nm']:.9f} nm")
    print(f"  At {m['witness_wait_s']} s a permitted load corner exceeds 1 nm at pixel "
          f"{tuple(m['pixel_yx'])}, {m['witness_time_in_raster_cycle_s']:.10f} s into the repeat.")
    print(f"  Witness norm {m['witness_norm_nm']:.9f} nm, certified lower bound "
          f"{m['witness_lower_nm']:.9f} nm")
    print("  Corner signs per load (XYZ): " +
          " ".join("".join("+" if value > 0 else "-" for value in row)
                   for row in m["witness_signs"]))


def arguments():
    p = argparse.ArgumentParser(description="Replay archived 16C simulated decisions and witnesses.")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--index", "--case", type=int, action="append", metavar="ID",
                       help="archived ID 2560..7167, repeatable (default 2560)")
    which.add_argument("--row", type=int, action="append", metavar="N",
                       help="zero-based row 0..4607 across test then shift, repeatable")
    which.add_argument("--all", action="store_true", help="verify all 4,608 histories, grouped by panel")
    p.add_argument("--json", action="store_true", help="machine-readable output, summaries only for --all")
    args = p.parse_args()
    ids = [2560+j for j in args.row] if args.row else (args.index or [2560])
    if len(ids) != len(set(ids)) or not all(2560 <= i < 7168 for i in ids):
        p.error("Supply distinct archive IDs 2560..7167 or distinct rows 0..4607")
    return args, (None if args.all else set(ids))


def main():
    args, wanted = arguments()
    require(__debug__, "Run without -O or -OO")
    verify_archive()
    load_modules()
    model = rescan.setup()
    guard = modal.prepare(model)
    panels = []
    chosen = []
    for tag, (start, count) in PANELS.items():
        target = count if wanted is None else sum(start <= i < start+count for i in wanted)
        if not target:
            continue
        results = []
        for record in selected_records(tag, wanted):
            try:
                results.append(replay(record, model, guard, tag == "shift"))
            except (ArithmeticError, ValueError, AssertionError) as exc:
                raise ValueError(f"{tag} history {record['i']}: {exc}") from exc
            if args.all and len(results) % 512 == 0:
                print(f"{tag}: reconstructed {len(results)}/{target}", file=sys.stderr, flush=True)
        require(len(results) == target, f"{tag}: missing requested history")
        verify_records(tag, results)
        panels.append(summarize(tag, results, args.all))
        if not args.all:
            chosen.extend(results)
    if args.json:
        print(json.dumps(dict(verified=True, simulation_only=True, hardware_command=False,
                              study_sha256=ROOT_DIGEST, panels=panels, cases=chosen),
                         indent=2, allow_nan=False))
    else:
        print("16C | Archived simulation only | one 256 s repeat | 1 nm XYZ limit")
        for record in chosen:
            describe(record)
        for panel in panels:
            s, n = panel["mean_wait_s"], panel["histories"]
            print(f"\n{panel['panel']} | {n:,} histories | observer at mechanical floor "
                  f"{panel['observer_at_floor']:,}/{n:,}")
            print(f"Mean wait: observer {s['observer']:.6f} s, HF {s['HF']:.6f} s, "
                  f"saving {panel['mean_saved_vs_HF_s']:.6f} s")
            if "noise_observer" in s:
                print(f"Separate 1 mK diagnostic: observer {s['noise_observer']:.6f} s, "
                      f"HF {s['noise_HF']:.6f} s")
        print("PASS selected waits, bounds, witnesses and archived outcomes. No hardware action.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ArithmeticError, AssertionError, ValueError, KeyError, TypeError,
            IndexError, ImportError, RuntimeError, csv.Error) as exc:
        sys.exit(f"Replay stopped. {exc}")
