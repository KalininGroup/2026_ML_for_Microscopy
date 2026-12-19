"""Fast offline evaluation of a detector on the cached train/val scans.

Two ways to get predictions:
  --detector team.my_detector:MyDetector   run a detector on cache/rows (seconds)
  --pred runs\\mine                        read an official run: runs\\mine_train + runs\\mine_val

Scoring uses the organisers' own functions (evaluation.metrics): tau from the 40
pooled train+val clean scans (calibrate_threshold), then score_scans on val.
Same functions on the same numbers give the same results as score.py.

Extra diagnostics the official scorer does not print: the five highest clean
peaks (they set tau), per-class outcomes, the costliest misses, and warnings
when tau is near 1 (p_deg saturating).

This tool does NOT run the causality audit. Anything you keep still goes
through the official score.py run -> calibrate -> score before it is logged.

Usage (PowerShell, from the challenge folder):
  .\\setup_env.cmd python tools\\offline_eval.py --pred runs\\mine
  .\\setup_env.cmd python tools\\offline_eval.py --detector team.my_detector:MyDetector
  ... --config "{\\"DRIFT\\": 2.0}"   passed as the detector's second argument
  ... --save my_try                   keeps p_deg in runs_offline\\my_try.npz

From a notebook:
  sys.path.insert(0, str(ROOT / 'tools')); import offline_eval as oe
  preds = oe.run_detector('team.my_detector:MyDetector')
  result = oe.evaluate(preds); oe.print_summary(result)
"""

import argparse
import importlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from evaluation import harness, metrics          # the organisers' scoring code

CACHE = ROOT / "cache" / "rows"
SPLITS = ("train", "val")
HIDDEN_ON_TEST = ("sample_source", "sample_category")   # removed in the blind test
CLASS_NAMES = ["clean", "blunting", "fracture", "double_tip", "debris"]


# ---------------------------------------------------------------- inputs --

def load_index():
    """Labels of all 200 cached scans, in manifest order (from dump_rows.py)."""
    path = CACHE / "index.json"
    if not path.exists():
        raise SystemExit("cache/rows/index.json missing: run tools\\dump_rows.py first")
    return json.loads(path.read_text())


def scan_infos():
    """scan_info exactly as the harness builds it, minus the fields the blind
    test removes, so a detector that depends on them fails here, not on the test."""
    infos = {}
    for split in SPLITS:
        for entry in json.loads((ROOT / "data" / "gated" / split / "manifest.json").read_text()):
            info = harness.public_info(entry, (entry["n_lines"], entry["n_columns"]))
            for key in HIDDEN_ON_TEST:
                info.pop(key, None)
            infos[entry["scan_id"]] = info
    return infos


def load_factory(spec):
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError("detector must look like package.module:ClassName")
    return getattr(importlib.import_module(module), name)


# ------------------------------------------------------------- running --

def run_one(job):
    """Stream one cached scan through a fresh detector, line 0 to the last,
    each line as a read-only copy, checked with the harness's own validator."""
    spec, config, scan_id, info = job
    factory = load_factory(spec)
    with np.load(CACHE / f"{scan_id}.npz") as data:
        trace, retrace = data["trace"], data["retrace"]
    detector = factory(info) if config is None else factory(info, config)
    n = trace.shape[0]
    p_deg = np.empty(n, dtype=np.float64)
    final = None
    for y in range(n):
        row_t, row_r = trace[y].copy(), retrace[y].copy()
        row_t.flags.writeable = False
        row_r.flags.writeable = False
        p, probs = harness._checked_step(detector.step(y, row_t, row_r), y)
        p_deg[y] = p
        final = probs
    return scan_id, p_deg, np.asarray(final, dtype=np.float64)


def run_detector(spec, config=None, workers=4, scan_ids=None):
    """Run a detector on every cached scan; return {scan_id: (p_deg, final_class_probs)}."""
    infos = scan_infos()
    ids = scan_ids or [e["scan_id"] for e in load_index()]
    jobs = [(spec, config, s, infos[s]) for s in ids]
    if workers <= 1:
        results = map(run_one, jobs)
    else:
        pool = ProcessPoolExecutor(max_workers=workers)
        results = pool.map(run_one, jobs, chunksize=4)
    preds = {scan_id: (p, final) for scan_id, p, final in results}
    if workers > 1:
        pool.shutdown()
    return preds


def load_official(prefix):
    """Read an official score.py run: <prefix>_train and <prefix>_val folders."""
    preds = {}
    for split in SPLITS:
        folder = Path(f"{prefix}_{split}")
        if not folder.is_dir():
            raise SystemExit(f"missing folder {folder}")
        for path in sorted(folder.glob("*.npz")):
            with np.load(path) as data:
                preds[path.stem] = (data["p_deg"].astype(np.float64),
                                    data["class_probs"][-1].astype(np.float64))
    return preds


# ------------------------------------------------------------- scoring --

def evaluate(preds, report_split="val"):
    """tau from all 40 clean scans, then the official metrics on report_split."""
    index = load_index()
    missing = [e["scan_id"] for e in index if e["scan_id"] not in preds]
    if missing:
        raise ValueError(f"no predictions for {len(missing)} scans, e.g. {missing[:3]}")

    clean = []
    for e in index:
        if e["degradation_class"] == 0:
            p = preds[e["scan_id"]][0]
            clean.append({"scan_id": e["scan_id"], "split": e["split"],
                          "peak": float(p.max()), "peak_line": int(p.argmax())})
    tau = metrics.calibrate_threshold([c["peak"] for c in clean])

    records = []
    for e in index:
        if e["split"] != report_split:
            continue
        p, final = preds[e["scan_id"]]
        records.append({"scan_id": e["scan_id"], "degradation_class": e["degradation_class"],
                        "onset_line": e["onset_line"], "n_lines": int(p.size),
                        "p_deg": p, "final_class_probs": final})
    report = metrics.score_scans(records, tau)

    for c in clean:
        c["margin_to_tau"] = tau - c["peak"]
    clean.sort(key=lambda c: -c["peak"])
    by_class = {}
    for row in report["per_scan"]:
        if row["degradation_class"] == 0:
            continue
        name = CLASS_NAMES[row["degradation_class"]]
        by_class.setdefault(name, {"valid": 0, "premature": 0, "missed": 0})[row["outcome"]] += 1
    costly = sorted((r for r in report["per_scan"]
                     if r["degradation_class"] > 0 and r["outcome"] != "valid"),
                    key=lambda r: -r["latency_lines"])
    warnings = []
    if tau > 0.99:
        warnings.append(f"tau = {tau:.6f} is above 0.99: p_deg is close to saturating")
    if tau > 1.0:
        warnings.append("tau > 1: three or more clean scans reached p_deg = 1.0; nothing can trigger")
    top3 = [c["peak"] for c in clean[:3]]
    if len(set(top3)) < len(top3):
        warnings.append("two of the three highest clean peaks are tied: ranking is lost")
    return {"tau": tau, "report": report, "clean_peaks": clean,
            "outcomes_by_class": by_class, "costliest": costly, "warnings": warnings}


def print_summary(result, n_top=5):
    r = result["report"]
    lat, out = r["latency_lines"], r["trigger_outcomes_degraded"]
    print(f"tau                     {result['tau']!r}")
    print(f"latency mean / median   {lat['mean']} / {lat['median']}")
    print(f"valid / premature / missed   {out['valid']} / {out['premature']} / {out['missed']}")
    print(f"macro-F1                {r['macro_f1']!r}")
    print(f"F1 by class             {[round(v, 3) for v in r['f1_by_class']]}")
    print("\noutcomes by class (valid / premature / missed):")
    for name, o in result["outcomes_by_class"].items():
        print(f"  {name:11s} {o['valid']:2d} / {o['premature']:2d} / {o['missed']:2d}")
    print(f"\n{n_top} highest clean peaks (these set tau):")
    for c in result["clean_peaks"][:n_top]:
        print(f"  {c['scan_id']:15s} peak {c['peak']:.6f} at line {c['peak_line']:4d}"
              f"  margin to tau {c['margin_to_tau']:+.6f}")
    print(f"\n{n_top} costliest misses / premature alarms:")
    for row in result["costliest"][:n_top]:
        print(f"  {row['scan_id']:15s} {CLASS_NAMES[row['degradation_class']]:11s}"
              f" onset {row['onset_line']:4d}  {row['outcome']:9s} cost {row['latency_lines']}")
    for w in result["warnings"]:
        print("WARNING:", w)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--detector", help="package.module:Class, run on the cache")
    source.add_argument("--pred", help="official run prefix, e.g. runs\\mine")
    parser.add_argument("--config", help="JSON settings passed as the detector's 2nd argument")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", default="val", choices=SPLITS, help="split to report")
    parser.add_argument("--save", help="save p_deg arrays to runs_offline\\<name>.npz")
    parser.add_argument("--json", action="store_true", help="also print the full official report")
    args = parser.parse_args()

    start = time.time()
    if args.detector:
        config = json.loads(args.config) if args.config else None
        preds = run_detector(args.detector, config, args.workers)
        print(f"ran {args.detector} on {len(preds)} cached scans in {time.time() - start:.1f} s\n")
    else:
        preds = load_official(args.pred)
        print(f"read {len(preds)} official predictions from {args.pred}_train/_val\n")
    if args.save:
        folder = ROOT / "runs_offline"
        folder.mkdir(exist_ok=True)
        np.savez(folder / f"{args.save}.npz", scan_id=np.array(list(preds)),
                 p_deg=np.stack([v[0] for v in preds.values()]),
                 final_class_probs=np.stack([v[1] for v in preds.values()]))
    result = evaluate(preds, args.split)
    print_summary(result)
    if args.json:
        print(json.dumps(result["report"], indent=1))


if __name__ == "__main__":
    main()
