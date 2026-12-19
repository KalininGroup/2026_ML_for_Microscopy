"""Command line for the Challenge 3.10 harness.

    python code/evaluation/score.py run --detector evaluation.baseline:BaselineDetector \\
        --scans data/release/val --manifest data/release/val/manifest_val.json --out PRED
    python code/evaluation/score.py calibrate --pred TRAIN_PRED --labels TRAIN_LABELS \\
        --pred VAL_PRED --labels VAL_LABELS
    python code/evaluation/score.py score --pred PRED --labels LABELS.json --truth TRUTH_DIR --tau 0.5

run        uses prediction-gated delivery for .afmr manifests and a replay
           audit for raw public inputs. It writes one archive per scan. A missing
           reconstruction is stored as the nominal radius and the mean of
           the two channels. Raw public runs support --resume.
calibrate  prints the threshold tau that meets the false-alarm target on the
           pooled clean scans of train and val (repeat --pred and --labels).
score      prints the metrics of section 4 as JSON.

LABELS.json is a manifest with degradation_class and onset_line (train/val
manifests, or the organizers' test_labels.json). TRUTH_DIR holds archives
with true_surface and tip_radius_per_line under the manifest file names (the
scan folder itself for train/val, organizer/truth for the hidden test).

run --break-causality is the deliberate break (D-002): lines are handed out
as views into the full image. With a detector that exploits this, such as
evaluation.reference_detectors:PeekingDetector, the audit must stop the run
with a CausalityError and a nonzero exit status.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import harness, metrics


def load_factory(spec):
    """Import "package.module:Name"."""
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError("--detector must look like package.module:ClassName")
    return getattr(importlib.import_module(module), name)


def audit_cuts(scan_id, n_lines, count, seed):
    """Seeded cut lines in the middle half of the scan, distinct per scan."""
    digits = [ord(c) for c in scan_id]
    rng = np.random.default_rng([int(seed), *digits])
    return sorted(int(c) for c in rng.integers(n_lines // 4, 3 * n_lines // 4, size=count))


def _run_one(job):
    spec, scan_dir, entry, out_dir, cuts, seed, leak, resume = job
    target = Path(out_dir) / (entry["scan_id"] + ".npz")
    if resume and target.is_file():
        with np.load(target) as archive:
            return json.loads(str(archive["run_record"]))
    factory = load_factory(spec)
    with np.load(Path(scan_dir) / entry["file"]) as archive:
        trace, retrace = archive["height_trace"], archive["height_retrace"]
    info = harness.public_info(entry, trace.shape)
    started = time.perf_counter()
    result = harness.run_scan(factory, trace, retrace, info, leak=leak)
    seconds = time.perf_counter() - started
    chosen = audit_cuts(entry["scan_id"], trace.shape[0], cuts, seed)
    harness.audit_causality(factory, trace, retrace, info, result, chosen,
                            seed=seed, leak=leak)
    mean = (0.5 * (trace.astype(np.float64) + retrace)).astype(np.float32)
    record = {"scan_id": entry["scan_id"], "detector": spec, "seconds": seconds,
              "audit_cuts": chosen, "audit_seed": seed}
    return _save_prediction(target, entry, result, mean, record)


def _save_prediction(target, entry, result, mean, record):
    outputs = result["outputs"]
    nominal = float(entry.get("nominal_R0_nm", 2.0))
    record["defaulted"] = [key for key in ("tip_radius_per_line", "surface") if key not in outputs]
    radius = outputs.get("tip_radius_per_line", np.full(mean.shape[0], nominal, dtype=np.float32))
    surface = outputs.get("surface", mean)
    # Written only after the audit passed, and moved into place in one step.
    partial = target.with_name(target.name + ".partial")
    with open(partial, "wb") as stream:
        np.savez_compressed(stream, p_deg=result["p_deg"], class_probs=result["class_probs"],
                            tip_radius_per_line=radius, surface=surface,
                            run_record=json.dumps(record))
    os.replace(partial, target)
    return record


def _run_packed(job):
    from evaluation.gated_run import run_frame
    from evaluation.row_container import read_key

    args, entry = job
    master = read_key(args.key_file)
    # Import submission code only after opening a valid practice-mode header.
    def practice_detector(info):
        return load_factory(args.detector)(info)
    start = time.perf_counter()
    result, mean = run_frame(Path(args.scans) / entry["file"], entry, master,
                             peer=args.peer, factory=practice_detector if args.detector else None)
    record = {"scan_id": entry["scan_id"], "detector": args.detector or args.peer,
              "seconds": time.perf_counter() - start, "committed_rows": len(result["p_deg"])}
    return _save_prediction(Path(args.out) / (entry["scan_id"] + ".npz"), entry, result, mean, record)


def command_run(args):
    entries = json.loads(Path(args.manifest).read_text())
    if args.limit:
        entries = entries[:args.limit]
    if not entries or args.workers < 1:
        raise ValueError("run needs at least one scan and one worker")
    ids = [e["scan_id"] for e in entries]
    if len(set(ids)) != len(ids) or any(Path(i).name != i or not i or i in (".", "..") for i in ids):
        raise ValueError("expected unique scan identifiers")
    formats = {Path(e["file"]).suffix for e in entries}
    out_dir = Path(args.out)
    if formats == {".afmr"}:
        if args.key_file and not args.peer:
            raise ValueError("the organizer key requires --peer on an isolated worker")
        if args.resume or args.break_causality or args.audit_cuts is not None:
            raise ValueError("packed grading uses one committed pass in a fresh output directory")
        out_dir.mkdir(parents=True, exist_ok=False)
        worker = _run_packed
        jobs = [(args, entry) for entry in entries]
        summary = {"delivery": "prediction-gated", "detector": args.detector or args.peer}
    elif formats == {".npz"}:
        if args.key_file or args.peer or any("degradation_class" not in e for e in entries):
            raise ValueError("use the gated container manifest for hidden grading")
        cuts = 1 if args.audit_cuts is None else args.audit_cuts
        out_dir.mkdir(parents=True, exist_ok=True)
        worker = _run_one
        jobs = [(args.detector, args.scans, entry, str(out_dir), cuts,
                 args.audit_seed, args.break_causality, args.resume) for entry in entries]
        summary = {"detector": args.detector, "audit_cuts_per_scan": cuts,
                   "audit_seed": args.audit_seed, "causality_audit": "passed"}
    else:
        raise ValueError("use one scan format per manifest")
    if args.workers > 1:
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(worker, jobs))
    else:
        done = [worker(job) for job in jobs]
    summary.update(manifest=str(args.manifest), n_scans=len(done), scans=done,
                   seconds_per_scan_mean=float(np.mean([d["seconds"] for d in done])))
    (out_dir / "run.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{len(done)} scans streamed; predictions in {out_dir}")


def _labelled(labels):
    entries = json.loads(Path(labels).read_text())
    missing = [e.get("scan_id") for e in entries
               if "degradation_class" not in e or "onset_line" not in e]
    if missing:
        raise SystemExit(f"labels file has no class/onset for {missing[:3]} ...")
    return entries


def command_calibrate(args):
    if len(args.pred) != len(args.labels):
        raise ValueError("pair each --pred directory with a --labels manifest in the same order")
    if not 0 <= args.target_far < 1:
        raise ValueError("target FAR must be in [0, 1)")
    peaks, seen, counts = [], set(), []
    for pred, labels in zip(args.pred, args.labels):
        before = len(peaks)
        for entry in _labelled(labels):
            scan_id = entry["scan_id"]
            if entry.get("split") == "test" or scan_id.startswith("scan_test_"):
                raise ValueError("hidden test scans are excluded from calibration")
            if scan_id in seen:
                raise ValueError(f"duplicate calibration scan: {scan_id}")
            seen.add(scan_id)
            if entry["degradation_class"] == 0:
                with np.load(Path(pred) / (scan_id + ".npz")) as archive:
                    values = archive["p_deg"]
                    if (values.ndim != 1 or not values.size
                            or not np.all((values >= 0) & (values <= 1))):
                        raise ValueError(f"{scan_id}: invalid calibration probabilities")
                    peaks.append(float(values.max()))
        counts.append(len(peaks) - before)
    tau = metrics.calibrate_threshold(peaks, args.target_far)
    result = {"tau": tau, "target_far": args.target_far, "n_clean_scans": len(peaks),
              "false_alarm_rate_clean": metrics.false_alarm_rate(peaks, tau),
              "labels": args.labels[0] if len(counts) == 1 else args.labels,
              "n_clean_by_manifest": counts}
    print(json.dumps(result, indent=1))


def command_score(args):
    records = []
    for entry in _labelled(args.labels):
        with np.load(Path(args.pred) / (entry["scan_id"] + ".npz")) as archive:
            record = {"scan_id": entry["scan_id"],
                      "degradation_class": entry["degradation_class"],
                      "onset_line": entry["onset_line"],
                      "n_lines": int(archive["p_deg"].size),
                      "p_deg": archive["p_deg"],
                      "final_class_probs": archive["class_probs"][-1]}
            onset = int(entry["onset_line"])
            if args.truth and onset >= 0:
                with np.load(Path(args.truth) / entry["file"]) as truth:
                    record["surface_rmse"] = metrics.surface_rmse(
                        archive["surface"], truth["true_surface"], onset)
                    if entry["degradation_class"] in metrics.RADIUS_CLASSES:
                        record["radius_rmse"] = metrics.radius_rmse(
                            archive["tip_radius_per_line"], truth["tip_radius_per_line"], onset)
        records.append(record)
    report = metrics.score_scans(records, args.tau, args.target_far)
    if not args.per_scan:
        del report["per_scan"]
    text = json.dumps(report, indent=1)
    if args.report:
        Path(args.report).write_text(text + "\n")
    print(text)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    detector = run.add_mutually_exclusive_group(required=True)
    detector.add_argument("--detector", help="importable detector for public data")
    detector.add_argument("--peer", help="organizer-configured command connecting to a detector worker")
    run.add_argument("--key-file", help="organizer-only key for hidden row containers")
    run.add_argument("--scans", required=True)
    run.add_argument("--manifest", required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--limit", type=int, default=0)
    run.add_argument("--audit-cuts", type=int, help="raw public inputs only (default 1)")
    run.add_argument("--audit-seed", type=int, default=20261203)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--break-causality", action="store_true")
    run.set_defaults(action=command_run)
    for name, action in (("calibrate", command_calibrate), ("score", command_score)):
        sub = commands.add_parser(name)
        sub.add_argument("--pred", required=True, action="append" if name == "calibrate" else "store")
        sub.add_argument("--labels", required=True, action="append" if name == "calibrate" else "store")
        sub.add_argument("--target-far", type=float, default=0.05)
        sub.set_defaults(action=action)
    sub.add_argument("--truth")
    sub.add_argument("--tau", type=float, required=True)
    sub.add_argument("--per-scan", action="store_true")
    sub.add_argument("--report")
    args = parser.parse_args(argv)
    args.action(args)


if __name__ == "__main__":
    main()
