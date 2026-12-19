"""Official challenge 3.10 scoring in one call, with the replay (causality) audit on.

    from copilot.official.scoring import score
    report = score("evaluation.baseline:BaselineDetector", split="val")

    conda run -n microhack python -m copilot.official.scoring                    # self-check (baseline, ~2-5 min)
    conda run -n microhack python -m copilot.official.scoring pkg.module:Class   # score a detector on val

Uses the organisers' own code unchanged: `evaluation.row_container` decrypts the gated practice streams,
`evaluation.harness.run_scan` + `audit_causality` run and audit the detector (same as `score.py run` on raw
inputs), `evaluation.metrics` gives tau and the report. Only the plumbing (one call, process pool) is ours.

The detector is named as "package.module:Class" so worker processes can import it. It gets the same
`scan_info` the gated container hands out (public fields plus `scan_angle_deg`).

Emulator location: env AUBURN_ROOT, else ../HackathonNSF_ext/auburn/src next to this repo.
Also runs with the env's python.exe started directly (the module puts the env's DLL folder first, see below).

Radius and surface RMSE: the package ships no truth archives, so truth is regenerated from the labels
(`_reconstruction_rmse`): radius for every class 1-2 scan, surface only for analytic scenes (34 of the 40
degraded val scans; the afMLevel and SimuScan source images are not in the package). The organisers' val means
(WP4 baseline_t009_scores.json) cover all 40, so our surface mean is over a subset.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# Without env activation Windows finds another conda root's MKL/OpenMP first and the first BLAS call dies
# (0xc06d007f, knowledge_base/gotchas.md). Putting the env's own DLL folder first fixes it, also in workers.
_dlls = Path(sys.executable).parent / "Library" / "bin"
if os.name == "nt" and _dlls.is_dir() and str(_dlls) not in os.environ["PATH"].split(os.pathsep)[:1]:
    os.environ["PATH"] = f"{_dlls}{os.pathsep}{os.environ['PATH']}"
    os.add_dll_directory(str(_dlls))

import numpy as np

REPO = Path(__file__).resolve().parents[2]
AUBURN_ROOT = Path(os.environ.get("AUBURN_ROOT", REPO.parent / "HackathonNSF_ext" / "auburn" / "src"))
BASELINE = "evaluation.baseline:BaselineDetector"
AUDIT_SEED = 20261203  # default of the official CLI
WORKERS = int(os.environ.get("SCORE_WORKERS", 8))  # worker processes; lower it when the PC is shared


def _setup_path() -> None:
    """Make the emulator's `evaluation` package and this repo importable."""
    code = AUBURN_ROOT / "code"
    if not code.is_dir():
        raise FileNotFoundError(f"Auburn emulator not found at {AUBURN_ROOT}; set AUBURN_ROOT")
    for p in (str(code), str(REPO)):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_factory(spec: str):
    """Import "package.module:Name"."""
    module, _, name = spec.partition(":")
    return getattr(importlib.import_module(module), name)


def load_entries(split: str) -> list[dict]:
    """Gated manifest entries of a split, each with its labels under key "labels"."""
    gated = json.loads((AUBURN_ROOT / "data" / "gated" / split / "manifest.json").read_text())
    labels = {e["scan_id"]: e for e in json.loads(
        (AUBURN_ROOT / "data" / "release" / split / f"manifest_{split}.json").read_text())}
    return [dict(e, split=split, labels=labels[e["scan_id"]]) for e in gated]


def load_scan(entry: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    """Decrypt one gated practice scan: (trace, retrace, scan_info)."""
    _setup_path()
    from evaluation.row_container import open_rows
    gated = {k: v for k, v in entry.items() if k not in ("labels", "split")}
    null = (0.0, [1.0, 0.0, 0.0, 0.0, 0.0])  # each row unlocks only after a prediction for the previous one
    with open_rows(AUBURN_ROOT / "data" / "gated" / entry["split"] / entry["file"], gated) as rows:
        trace = np.empty(rows.shape, np.float32)
        retrace = np.empty(rows.shape, np.float32)
        for _ in range(rows.shape[0]):
            y, a, b = rows.next_line()
            trace[y], retrace[y] = a, b
            rows.submit(y, null)
        return trace, retrace, dict(rows.info)


def _run_one(job: tuple) -> dict:
    """Worker: run one scan through the official harness and its replay audit; return a metrics record."""
    spec, entry, cuts, seed, leak, fast, truth = job
    _setup_path()
    from evaluation import harness
    from evaluation.score import audit_cuts
    if fast:  # bit-identical numba paths for the organisers' baseline (scripts/auburn_fast.py)
        sys.path.insert(0, str(REPO / "scripts"))
        import auburn_fast
        auburn_fast.patch()
    factory = load_factory(spec)
    trace, retrace, info = load_scan(entry)
    result = harness.run_scan(factory, trace, retrace, info, leak=leak)
    chosen = audit_cuts(entry["scan_id"], trace.shape[0], cuts, seed)
    harness.audit_causality(factory, trace, retrace, info, result, chosen, seed=seed, leak=leak)
    lab = entry["labels"]
    record = {"scan_id": entry["scan_id"], "split": entry["split"],
              "degradation_class": lab["degradation_class"], "onset_line": lab["onset_line"],
              "n_lines": int(result["p_deg"].size), "p_deg": result["p_deg"],
              "final_class_probs": result["class_probs"][-1], "audit_cuts": chosen,
              "finalize": sorted(result["outputs"])}
    if truth:
        record.update(_reconstruction_rmse(entry, trace, retrace, result["outputs"]))
    return record


def _true_radius(lab: dict) -> np.ndarray:
    """Scored radius per line, max(R, plateau radius) (spec section 4), from the label's tip schedule alone."""
    from copilot.official.datasets import _sim
    _, tips, _ = _sim(fast=False)
    kind = tips.CLASSES[lab["degradation_class"]]
    schedule = tips.tip_schedule(kind, lab["onset_line"], **({} if kind == "clean" else lab["tip_params"]))
    return np.array([max(s.radius_nm, s.plateau_radius_nm) for s in schedule], np.float32)


def _reconstruction_rmse(entry: dict, trace: np.ndarray, retrace: np.ndarray, outputs: dict) -> dict:
    """radius_rmse / surface_rmse of one degraded scan against regenerated truth, as `score.py score`.

    Missing finalize outputs get the organisers' defaults (`score.py run`): nominal radius, mean of the two
    channels. The true radius needs only the label (tip schedule), so every class 1-2 scan gets one. The true
    surface comes from `datasets.generate` and only for analytic scenes (the package ships no afMLevel or
    SimuScan source image); it is used only if the regenerated trace and retrace equal the official ones bit for
    bit and the surface matches the manifest's surface_sha256, otherwise this raises.
    """
    import hashlib
    from evaluation import metrics
    from copilot.official.datasets import generate
    lab = entry["labels"]
    onset = int(lab["onset_line"])
    if onset < 0:
        return {}
    out = {}
    if lab["degradation_class"] in metrics.RADIUS_CLASSES:
        radius = outputs.get("tip_radius_per_line",
                             np.full(trace.shape[0], float(lab.get("nominal_R0_nm", 2.0)), np.float32))
        out["radius_rmse"] = metrics.radius_rmse(radius, _true_radius(lab), onset)
    if lab["sample_source"] != "analytic":
        return out
    gen = generate(lab)
    if not (np.array_equal(gen["height_trace"], trace) and np.array_equal(gen["height_retrace"], retrace)):
        raise AssertionError(f"{entry['scan_id']}: regenerated scan differs from the official one")
    if hashlib.sha256(np.ascontiguousarray(gen["true_surface"], np.float32).tobytes()).hexdigest() \
            != lab["surface_sha256"]:
        raise AssertionError(f"{entry['scan_id']}: regenerated true surface does not match surface_sha256")
    if "radius_rmse" in out:
        assert np.array_equal(gen["tip_radius_per_line"], _true_radius(lab))
    mean = (0.5 * (trace.astype(np.float64) + retrace)).astype(np.float32)
    out["surface_rmse"] = metrics.surface_rmse(outputs.get("surface", mean), gen["true_surface"], onset)
    return out


def score(detector: str, split: str = "val", *, tau: float | None = None,
          tau_splits: tuple[str, ...] | None = None, audit_cuts: int = 1, audit_seed: int = AUDIT_SEED,
          workers: int = WORKERS, limit: int = 0, leak: bool = False, fast: bool = False,
          truth: bool = True) -> dict:
    """Run `detector` over a split through the official harness with the replay audit; return the report.

    tau: fixed threshold, or None to calibrate (FAR <= 5 %) on the clean scans of `tau_splits`
    (default: the scored split, the organisers' "tau from val"; the spec's rule is ("train", "val")).
    Raises harness.CausalityError / ProtocolError if the audit fails. `leak` is the organisers' deliberate
    break (lines handed out as views), for testing the audit. `limit` scores only the first scans.
    The report is `metrics.score_scans` output plus "detector", "tau_splits", "causality_audit", and with
    `truth` the radius/surface RMSE against regenerated truth (see `_reconstruction_rmse`; finalize outputs a
    detector does not give are scored with the organisers' defaults) plus "reconstruction_by_class".
    """
    _setup_path()
    from evaluation import metrics
    splits = [split] + [s for s in (tau_splits or ()) if s != split] if tau is None else [split]
    jobs = [(detector, e, audit_cuts, audit_seed, leak, fast, truth)
            for s in splits for e in (load_entries(s)[:limit] if limit else load_entries(s))]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            records = list(pool.map(_run_one, jobs))
    else:
        records = [_run_one(j) for j in jobs]
    if tau is None:
        tau = metrics.calibrate_threshold(
            [float(r["p_deg"].max()) for r in records
             if r["degradation_class"] == 0 and r["split"] in (tau_splits or (split,))])
    report = metrics.score_scans([r for r in records if r["split"] == split], tau)
    report.update(detector=detector, split=split, tau_splits=list(tau_splits or (split,)),
                  causality_audit=f"passed ({audit_cuts} cut(s) per scan, seed {audit_seed})")
    if truth:
        mine = [r for r in records if r["split"] == split]
        report["finalize_outputs"] = sorted({k for r in mine for k in r["finalize"]})
        report["reconstruction_by_class"] = {
            str(c): {key: metrics._summary([r[key] for r in mine if r["degradation_class"] == c and key in r])
                     for key in ("radius_rmse", "surface_rmse")} for c in range(1, metrics.N_CLASSES)}
    return report


def summary(report: dict) -> str:
    """One line with the numbers of the results table."""
    o, lat = report["trigger_outcomes_degraded"], report["latency_lines"]
    return (f"{report['detector']} on {report['split']}: tau {report['tau']:.4f}, "
            f"FAR {report['false_alarm_rate_clean']:.2f}, missed {o['missed']}, premature {o['premature']}, "
            f"valid {o['valid']} of {lat['n']}, latency median {lat['median']} / mean {lat['mean']:.1f} lines, "
            f"macro-F1 {report['macro_f1']:.3f}" + "".join(
                f", {name} {report[key]['mean']:.3f} nm (median {report[key]['median']:.3f}, n {report[key]['n']})"
                for name, key in (("radius RMSE", "radius_rmse_nm_classes_1_2"),
                                  ("surface RMSE", "surface_rmse_nm_degraded")) if report[key]["n"]))


def _self_check() -> None:
    """The audit catches a peeking detector; the baseline reproduces the organisers' numbers."""
    _setup_path()
    from evaluation.harness import CausalityError
    try:
        score("evaluation.reference_detectors:PeekingDetector", tau=0.5, limit=1, workers=1, leak=True)
    except CausalityError as error:
        print(f"audit works: {error}", flush=True)
    else:
        raise AssertionError("replay audit did not catch the peeking detector")
    report = score(BASELINE, fast=True)
    print(summary(report), flush=True)
    want = json.loads((AUBURN_ROOT / "workstreams" / "WP4_validation" / "baseline_t009_scores.json")
                      .read_text())["baseline_val_tau_from_val"]
    for key in ("tau", "false_alarm_rate_clean", "latency_lines", "trigger_outcomes_degraded",
                "macro_f1", "confusion_true_by_predicted"):
        assert report[key] == want[key], f"{key}: {report[key]} != organisers' {want[key]}"
    assert report["trigger_outcomes_degraded"]["missed"] == 38 and report["latency_lines"]["median"] == 357.5
    # regenerated truth: the radius covers all 20 class 1-2 scans, so it must give the organisers' number
    got, ref = report["radius_rmse_nm_classes_1_2"], want["radius_rmse_nm_classes_1_2"]
    assert got["n"] == ref["n"] == 20 and np.isclose(got["mean"], ref["mean"], rtol=1e-9, atol=0) \
        and np.isclose(got["median"], ref["median"], rtol=1e-9, atol=0), f"radius RMSE {got} != organisers' {ref}"
    assert report["surface_rmse_nm_degraded"]["n"] == 34  # analytic scenes only
    print("all checks passed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # python -m copilot.official.scoring pkg.module:Class [split] [tau]   (no tau: calibrated on the split)
        full = score(sys.argv[1], split=sys.argv[2] if len(sys.argv) > 2 else "val",
                     tau=float(sys.argv[3]) if len(sys.argv) > 3 else None)
        print(summary(full))
        print(json.dumps({k: v for k, v in full.items() if k != "per_scan"}, indent=1))
    else:
        _self_check()
