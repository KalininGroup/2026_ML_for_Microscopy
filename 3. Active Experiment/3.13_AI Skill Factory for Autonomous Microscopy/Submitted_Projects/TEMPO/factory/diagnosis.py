"""Structured, evidence-bound failure diagnosis -> machine-readable JSON.

Layer 1: the unchanged Control V4 rule classifier (factory/vendor/failure_classifier_v4.py) for control-style
         failures (parallax rejection, clipping, direction, runtime ...).
Layer 2: factory rules for factory-stage failures (syntax, dependencies, interface, oracle, timeouts) and for
         vision/counting metrics (recall, precision, segmentation/frame errors, raster over/undercount),
         height/aperture/autofocus residuals and execution time.

Rules fire ONLY on observed fields. Every record states its evidence, its uncertainty, and whether automatic
(LLM-guided) repair is appropriate. A diagnosis is a triage suggestion: it never edits files, never authorises a
model call by itself and never decides promotion.
"""
from __future__ import annotations

import hashlib
import json

from .specs import SPECS, passes
from .vendor import failure_classifier_v4 as v4

V4_CODES = {
    "Simulator initialization failure": "SIM_INIT_FAILURE", "Duplicate acquisition": "DUPLICATE_MEASUREMENT",
    "Excessive acquisition budget": "ACQUISITION_BUDGET", "Insufficient image contrast": "LOW_CONTRAST",
    "Invalid displacement": "INVALID_DISPLACEMENT", "Excessive correction": "EXCESSIVE_CORRECTION",
    "Low-confidence registration": "LOW_CONFIDENCE_REGISTRATION", "Beam clipping": "BEAM_CLIPPING",
    "Wrong correction direction": "WRONG_DIRECTION", "Incorrect calibration": "CALIBRATION_MISMATCH",
    "Failure to converge": "NO_CONVERGENCE", "Runtime exception": "RUNTIME_EXCEPTION"}

# Every code the factory can emit, with its human-readable category (also used for failure_summary.csv)
CATALOG = {
    "INVALID_SYNTAX": "Invalid generated syntax", "UNSUPPORTED_DEPENDENCY": "Unsupported dependency",
    "INCORRECT_INTERFACE": "Incorrect skill interface", "DISALLOWED_CONSTRUCT": "Construct outside allowed numeric subset",
    "PARSE_ERROR": "Model reply could not be parsed", "ORACLE_MISMATCH": "Kernel disagrees with known-answer cases",
    "SANDBOX_VIOLATION": "Sandbox policy violation", "LOW_CONTRAST": "Insufficient image contrast",
    "LOW_CONFIDENCE_REGISTRATION": "Low-confidence registration", "WRONG_DIRECTION": "Incorrect movement direction",
    "EXCESSIVE_CORRECTION": "Excessive correction", "UNRELIABLE_HEIGHT_ESTIMATION": "Unreliable height estimation",
    "BEAM_CLIPPING": "Beam clipping", "POOR_APERTURE_CONVERGENCE": "Poor aperture convergence",
    "DUPLICATE_MEASUREMENT": "Duplicate autofocus measurement", "AUTOFOCUS_RESIDUAL": "Autofocus residual above threshold",
    "LOW_RECALL": "Low particle recall", "LOW_PRECISION": "Low particle precision",
    "SEGMENTATION_OR_FRAME_ERROR": "Particle segmentation / coordinate-frame error", "NARROW_MARGIN": "Pass with narrow margin",
    "RASTER_OVERCOUNT": "Raster overcounting", "RASTER_UNDERCOUNT": "Raster undercounting",
    "RUNTIME_EXCEPTION": "Runtime exception", "SIM_INIT_FAILURE": "Simulator initialization failure",
    "EXCESSIVE_TIME": "Excessive execution time", "ACQUISITION_BUDGET": "Excessive acquisition budget",
    "INVALID_DISPLACEMENT": "Invalid displacement", "CALIBRATION_MISMATCH": "Incorrect calibration",
    "NO_CONVERGENCE": "Failure to converge", "BIASED_FIXED_POINT": "Controller converges reproducibly to a point away from the target", "INVALID_PARAMETER_PROPOSAL": "Parameter proposal rejected by the bounded-knob validator"}


def _rec(task, code, evidence, causes, repairs, experiments, auto, why_auto, confidence, uncertainty, *,
         stage="simulation", seed=None, source="factory_rule", extra=None):
    d = dict(task=task, seed=seed, code=code, category=CATALOG.get(code, code), stage=stage,
             observable_evidence=list(evidence), likely_causes=list(causes), confidence=confidence, uncertainty=uncertainty,
             suggested_repair_strategies=list(repairs), recommended_additional_experiments=list(experiments),
             automatic_repair_appropriate=bool(auto), automatic_repair_rationale=why_auto, source=source)
    if extra:
        d["extra"] = extra
    d["diagnosis_id"] = hashlib.sha1(json.dumps([task, seed, code, evidence], default=str).encode()).hexdigest()[:12]
    return d


# ----------------------------------------------------------------------------- factory-stage failures
def diagnose_check(task: str, check: dict) -> list[dict]:
    """Diagnose a failed sandbox result ``{stage, code, message}`` (static validation or numerical oracle)."""
    code, msg, stage = check.get("code", ""), check.get("message", ""), check.get("stage", "validate")
    ev = [f"{stage}: {code}: {msg}"]
    gen = dict(task=task, stage=stage)
    table = {
        "SYNTAX": ("INVALID_SYNTAX", ["Truncated or malformed model output (check stop_reason / token limit)"], ["Re-request with the parser error appended; keep the function short"], True),
        "UNSUPPORTED_DEPENDENCY": ("UNSUPPORTED_DEPENDENCY", ["Model used import statements although only plain arithmetic is permitted"], ["Remind the model that only abs,len,range,int,float,round,sum,min,max,sorted,sqrt are callable"], True),
        "BAD_INTERFACE": ("INCORRECT_INTERFACE", ["Wrong function name/arguments, or more than one top-level statement"], ["Quote the required signature `def choose(xs, ys)` and request a single function"], True),
        "BAD_CONSTANT": ("DISALLOWED_CONSTRUCT", ["Non-numeric literal (string/None) or |value| > 1e9"], ["Request numeric literals only"], True),
        "FORBIDDEN_SYNTAX": ("DISALLOWED_CONSTRUCT", ["Attribute access, comprehension, while, lambda, power operator or mutation used"], ["List the permitted syntax again; ask for explicit for-loops"], True),
        "FORBIDDEN_CALL": ("DISALLOWED_CONSTRUCT", ["Call to a function outside the allow-list"], ["List the permitted calls"], True),
        "FORBIDDEN_NAME": ("DISALLOWED_CONSTRUCT", ["Identifier starting with underscore or shadowing `choose`"], ["Ask for plain identifiers"], True),
        "BAD_LOOP": ("DISALLOWED_CONSTRUCT", ["range() bound not a small constant/name/len()"], ["Bound loops by len(xs) or a constant <= 64"], True),
        "TOO_LONG": ("DISALLOWED_CONSTRUCT", ["Function exceeds the AST node budget"], ["Ask for a more compact function"], True),
        "ORACLE_MISMATCH": ("ORACLE_MISMATCH", ["Logic, sign, unit or boundary error in the numeric rule (the failing case is quoted in the evidence)"], ["Quote the failing case and expected value in the repair prompt"], True),
        "ORACLE_INVALID_OUTPUT": ("ORACLE_MISMATCH", ["Return type or range violates the adapter contract"], ["Restate the return contract"], True),
        "ORACLE_DUPLICATE_OR_BUDGET": ("DUPLICATE_MEASUREMENT", ["Planner proposed a repeated offset or exceeded the 17-frame cap"], ["Use fixed refinement centres and a bounded frame count"], True),
        "RUNTIME_EXCEPTION": ("RUNTIME_EXCEPTION", ["Unhandled input case (e.g. division by zero, empty list)"], ["Guard empty/zero inputs and request a fix"], True),
        "TIMEOUT": ("EXCESSIVE_TIME", ["Kernel exceeded the wall-clock limit in the sandbox"], ["Remove large loops"], True),
        "RESOURCE_LIMIT": ("EXCESSIVE_TIME", ["Kernel exceeded a CPU/memory limit in the sandbox"], ["Remove large loops/lists"], True),
        "SANDBOX_VIOLATION": ("SANDBOX_VIOLATION", ["Generated code attempted a blocked operation"], ["Do NOT auto-repair; review the candidate by hand"], False),
        "WORKER_CRASH": ("RUNTIME_EXCEPTION", ["Sandbox worker crashed"], ["Re-run `python -m factory doctor`"], False),
    }
    if code not in table:
        return [_rec(task, "RUNTIME_EXCEPTION", ev, ["Unclassified check failure"], ["Inspect manually"], ["Re-run with verbose logs"], False,
                     "unknown failure class", "low", "no rule matched the code", **{k: v for k, v in gen.items() if k != "task"})]
    out_code, causes, repairs, auto = table[code]
    conf = "high" if code in ("SYNTAX", "UNSUPPORTED_DEPENDENCY", "BAD_INTERFACE", "FORBIDDEN_SYNTAX", "FORBIDDEN_CALL", "BAD_CONSTANT", "SANDBOX_VIOLATION") else "medium"
    unc = "static rule violated: deterministic" if conf == "high" else "failing case is exact, but the underlying reason is inferred"
    return [_rec(task, out_code, ev, causes, repairs, ["Re-run the sandbox oracle on the repaired candidate"], auto,
                 "model-visible failure with an exact, cheap-to-verify test" if auto else "security-relevant; needs a human", conf, unc,
                 stage=stage)]


def diagnose_parse_error(task: str, message: str) -> list[dict]:
    return [_rec(task, "PARSE_ERROR", [message], ["Reply contained no code block or was truncated"], ["Ask for raw Python only"], [], True,
                 "cheap to retry", "high", "deterministic", stage="parse")]


def diagnose_backend_error(task: str, message: str) -> list[dict]:
    return [_rec(task, "SIM_INIT_FAILURE", [message[:400]], ["Twin not started, busy port, missing wheel, or pinned environment mismatch"],
                 ["Fix the environment; do not call the model"], ["`python -m factory doctor`", "start a dedicated twin on a free port and repeat"],
                 False, "environment problem, not a candidate problem", "medium", "message text only", stage="simulation", source="v4_classifier+factory_rule")]


# ----------------------------------------------------------------------------- simulator-stage failures
def diagnose_run(task: str, run: dict, *, acquisitions: int | None = None) -> list[dict]:
    """Diagnose one official per-seed record. Returns [] for a clean, comfortable pass."""
    spec = SPECS[task]
    seed, out = run.get("seed"), []
    err = run.get("error")
    passed = run.get("ok") is True
    metric = run.get(spec.metric_key)

    # ---- layer 1: Control V4 classifier (unchanged) ----
    observed = {k: run[k] for k in run if isinstance(run[k], (int, float, bool, str, type(None)))}
    if run.get("start") is None and run.get("start_um") is not None:
        observed["start"], observed["end"] = run["start_um"], run.get("end_um")
    if observed.get("start") is not None and observed.get("end") is not None:
        observed["moved"] = abs(observed["end"] - observed["start"]) > 1e-3 * max(1e-9, abs(observed["start"]))
    if acquisitions is not None:
        observed["acquisitions"] = acquisitions
    v4recs = [r for r in v4.classify(task, observed)]
    domain = []

    # ---- layer 2: factory domain rules ----
    if task == "find_particles" and all(run.get(k) is not None for k in ("true", "found", "matched", "f1")):
        t, f, m, f1 = run["true"], run["found"], run["matched"], run["f1"]
        prec, rec = (m / f if f else 0.0), (m / t if t else 0.0)
        base = [f"true={t}, found={f}, matched={m}", f"precision={prec:.3f}, recall={rec:.3f}, F1={f1:.4f} (threshold >= 0.60)"]
        if f1 < 0.6:
            overlap = m / max(1, min(f, t))
            if overlap < 0.2:
                domain.append(_rec(task, "SEGMENTATION_OR_FRAME_ERROR", base + [f"only {m} of min(found,true)={min(f, t)} detections coincide with truth ({overlap:.2f})"],
                                   ["Reported coordinates offset from the grading frame (stage-readout / registration error)", "Wrong size window or scale so detections are other objects"],
                                   ["Register the detection field against a reference image before reporting positions", "Sweep a global shift on saved detections to test the offset hypothesis"],
                                   ["Replay saved detections under a +/- shift grid and compare F1", "Repeat on a second seed to see whether the loss is systematic"],
                                   True, "bounded parameter or registration repair is cheap to test on development seeds", "low",
                                   "counts alone cannot separate a frame offset from a segmentation error", seed=seed))
            elif rec < prec - 0.15 and rec < 0.6:
                domain.append(_rec(task, "LOW_RECALL", base, ["Size window/scale too tight or contrast threshold too high, so real particles are missed", "Merged or edge-clipped particles"],
                                   ["Lower the contrast threshold", "Revisit the diameter scale for the requested size class"],
                                   ["Plot recall per size bin on saved detections"], True, "bounded numeric knobs exist for this", "medium",
                                   "precision/recall pattern is suggestive, not proof", seed=seed))
            elif prec < rec - 0.15 and prec < 0.6:
                domain.append(_rec(task, "LOW_PRECISION", base, ["Threshold too low (noise/background objects accepted)", "Over-segmentation of single particles"],
                                   ["Raise the contrast threshold", "Tighten the aspect/size window"], ["Inspect unmatched detections by size/shape"], True,
                                   "bounded numeric knobs exist for this", "medium", "pattern is suggestive, not proof", seed=seed))
            else:
                domain.append(_rec(task, "LOW_RECALL" if rec < prec else "LOW_PRECISION", base, ["Both precision and recall are mediocre; no single dominant cause visible"],
                                   ["Collect more per-bin evidence before changing code"], ["Per-size-bin precision/recall on saved detections"], False,
                                   "evidence does not isolate a cause", "low", "balanced error pattern", seed=seed))
        elif f1 < 0.65:
            domain.append(_rec(task, "NARROW_MARGIN", base + [f"margin over threshold = {f1 - 0.6:+.4f}"], ["Insufficient headroom; a different seed could fail"],
                               ["Do not tune on this seed alone"], ["Evaluate on additional development seeds"], False, "informational", "high", "arithmetic fact; the future outcome is not predicted", seed=seed))
    if task == "raster_count" and run.get("true") and run.get("count") is not None:
        re_, t, c = run.get("relative_error"), run["true"], run["count"]
        if not passed or (re_ is not None and re_ > 0.15):
            code = "RASTER_OVERCOUNT" if c > t else "RASTER_UNDERCOUNT"
            domain.append(_rec(task, code, [f"count={c}, true={t}, relative error={re_:.3f} (limit 0.15)"],
                               ["Splitting of single particles / duplicate counting in tile overlap"] if c > t else ["Merged touching particles, missed edge particles or area outside the region"],
                               ["Adjust threshold/sigma within bounds", "Check tile registration and the region-of-interest transform"],
                               ["Count with two thresholds on the same stitched frame and compare"], True, "bounded numeric knobs exist", "medium",
                               "direction of the error is observed; its cause is inferred", seed=seed))
    if task == "tem_autofocus" and metric is not None and abs(metric) >= spec.threshold:
        domain.append(_rec(task, "AUTOFOCUS_RESIDUAL", [f"|defocus|={abs(metric):.1f} nm (limit {spec.threshold:.0f} nm)"],
                           ["Contrast minimum not bracketed by the sampled offsets", "Noisy contrast near the minimum", "Wrong refinement centre"],
                           ["Widen the refinement window or add a wing sample", "Fit only equally spaced neighbours"],
                           ["Replay recorded offset/contrast pairs through alternative planners offline"], True, "planner is a bounded numeric kernel", "medium",
                           "cause inferred from residual only; frame data not examined", seed=seed))
    if task == "eucentric_height":
        end, st = run.get("end_um"), run.get("start_um")
        if end is not None and abs(end) >= spec.threshold:
            ev = [f"|end|={abs(end):.4f} um (limit 0.5), start={st:.4f} um" if st is not None else f"|end|={abs(end):.4f} um"]
            if st is not None and abs(end - st) < 1e-3:
                ev.append("start == end: no net height correction was applied")
            domain.append(_rec(task, "UNRELIABLE_HEIGHT_ESTIMATION", ev,
                               ["Tilt-pair correlation rejected or ambiguous (weak structure close to focus)" if err else "Height estimate or scale systematically off"],
                               ["Retry once with a different imaging contrast (defocus) before any Z move", "Verify every large move with a second pair"],
                               ["Project evidence (Control V4 FAILURE_ANALYSIS.md): at the seed-6 boundary, zero-defocus pairs were rejected and +/-8 um-defocus pairs passed; replicate on a second seed"],
                               True, "bounded retry settings with preserved guards", "medium", "cause supported by one controlled probe, not proven general", seed=seed))
    if task == "center_c2_aperture":
        end, st = run.get("end"), run.get("start")
        if end is not None and (end >= spec.threshold or (st and end > 0.5 * st and not passed)):
            domain.append(_rec(task, "POOR_APERTURE_CONVERGENCE", [f"end metric={end:.5f} (limit 0.01), start={st}"],
                               ["Slope/gain estimate biased by outliers", "Partial beam discs", "Gain sign error"],
                               ["Use a median of several settings", "Reject partial discs"], ["Log successive residuals and slopes"], True,
                               "bounded kernel/knob repair", "medium", "cause inferred from residual only", seed=seed))
    if run.get("seconds") is not None and run["seconds"] > spec.max_seconds_gate:
        domain.append(_rec(task, "EXCESSIVE_TIME", [f"seconds={run['seconds']} > engineering gate {spec.max_seconds_gate}s (default, configurable, not an official limit)"],
                           ["Too many acquisitions", "Retries", "Heavy image computation"], ["Cap retries; count acquisitions"], ["Compare acquisition histogram with the release"],
                           True, "time enters the official score directly", "medium", "gate is a project default", seed=seed))

    # merge: V4 records first, drop generic NO_CONVERGENCE when a domain rule explained the failure
    seen = set()
    for r in v4recs:
        code = V4_CODES.get(r["category"], "RUNTIME_EXCEPTION")
        if code == "NO_CONVERGENCE" and domain:
            continue
        auto = bool(r["autonomous_repair_appropriate"])
        out.append(_rec(task, code, [r["evidence"] + (f": {err}" if err and code in ("RUNTIME_EXCEPTION", "LOW_CONFIDENCE_REGISTRATION") else "")],
                        [r["possible_causes"]], [r["suggested_repair"]], [r["recommended_experiment"]], auto,
                        "inherited from the Control V4 triage flag", r["confidence"],
                        "rule fired on observed fields/exception text; not a measured cause", seed=seed, source="v4_classifier"))
    out.extend(domain)
    uniq = {}
    for d in out:
        uniq.setdefault((d["code"], d["source"]), d)
    return list(uniq.values())


def diagnose_task_result(task: str, body: dict, acquisitions: list | None = None) -> dict:
    """Diagnose every run of a task's official result block and aggregate."""
    per_seed, acq = {}, acquisitions or []
    for i, r in enumerate(body["runs"]):
        d = diagnose_run(task, r, acquisitions=acq[i] if i < len(acq) else None)
        if d:
            per_seed[str(r["seed"])] = d
    # cross-seed rule: failing runs that END at nearly the same value although they STARTED far apart converge to a
    # biased fixed point (a wrong set-point / calibration constant / changed benchmark physics), not to noise.
    ends = [(r, r.get("end")) for r in body["runs"] if not r.get("ok") and not r.get("error") and isinstance(r.get("end"), (int, float))
            and isinstance(r.get("start"), (int, float))]
    if len(ends) >= 2:
        e = [v for _, v in ends]
        st = [r["start"] for r, _ in ends]
        spread_e, spread_s, mean_e = max(e) - min(e), max(st) - min(st), sum(e) / len(e)
        if spread_e <= 0.05 * abs(mean_e) and spread_s > 3 * spread_e:
            for r, v in ends:
                per_seed.setdefault(str(r["seed"]), []).append(_rec(
                    task, "BIASED_FIXED_POINT",
                    [f"{len(ends)} failing seeds end at {min(e):.4g}..{max(e):.4g} (spread {spread_e:.2g}) although they start at {min(st):.4g}..{max(st):.4g}",
                     "no exception: the controller believes it converged"],
                    ["the set-point the controller drives to is wrong for this simulator revision",
                     "a calibration constant (target or offset) fitted to an earlier benchmark", "systematic coordinate/sign convention error"],
                    ["re-derive the set-point from a factory-side calibration on this twin (truth allowed during development)",
                     "make the target an explicit, documented constant and re-validate on every benchmark profile"],
                    ["measure the controller's error signal at the TRUE optimum (factory side) on each profile",
                     "compare pinned and current benchmark revisions with the same skill"],
                    True, "systematic and reproducible; a single constant explains all failing seeds", "high",
                    "deterministic rule over >= 2 seeds; does not identify which constant", seed=r["seed"]))
    codes = {}
    for ds in per_seed.values():
        for d in ds:
            codes[d["code"]] = codes.get(d["code"], 0) + 1
    return dict(task=task, per_seed=per_seed, code_counts=codes,
                repairable=any(d["automatic_repair_appropriate"] for ds in per_seed.values() for d in ds if d["code"] != "NARROW_MARGIN"))


def to_json(obj) -> str:
    return json.dumps(obj, indent=2, sort_keys=False, default=str)
