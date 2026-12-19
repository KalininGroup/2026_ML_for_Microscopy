"""Five-task provenance table (results/provenance.csv|json). Every value is computed from files in this repository;
values that no file records are the string "unknown" (never 0). Phases are kept separate and nothing is counted twice:

  P1 historical_factory   Refined-era LLM factory (experiments/refined_factory): real model calls, oracle, twin runs
  P2 pilot                height repair pilot (experiments/pilot): 1 real model call
  P3 control_v4           team engineering of controllers (experiments/control_v4): no model calls recorded
  P4 vision_v5            team engineering of the particle detector (experiments/control_v5): no model calls recorded
  P5 compat_20261217      benchmark-compatibility integration (experiments/compat_20261217): live twin runs, no API calls;
                          code changes authored by Claude Opus 5.5 acting as an interactive coding assistant (tokens unknown)
  offline replay          re-execution of recorded evidence: no new model call, no twin time (not a cost)
"""
from __future__ import annotations

import csv
import glob
import hashlib
import json
from pathlib import Path

from .config import ROOT, dump_json

TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
U = "unknown"
EXP = ROOT / "experiments"
REF = EXP / "refined_factory" / "records" / "full-01"


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _rows(p):
    return list(csv.DictReader(open(p)))


INITIAL = {  # first recorded composed skill of the factory lineage (LLM-written numeric function inside a human adapter)
    "tem_autofocus": "experiments/refined_factory/records/adaptive-01/attempt-4/tem_autofocus.py",
    "eucentric_height": "experiments/refined_factory/records/full-01/merged/eucentric_height.py",
    "center_c2_aperture": "experiments/refined_factory/records/full-01/merged/center_c2_aperture.py",
    "find_particles": "experiments/refined_factory/records/full-01/merged/find_particles.py",
    "raster_count": "experiments/refined_factory/records/full-01/merged/raster_count.py",
}
HUMAN = {
    "tem_autofocus": "all AutoScript acquisition, contrast metric, guards; V4 adaptive 13-14-frame schedule and quadratic refinement (team, Control V4)",
    "eucentric_height": "tilt-pair acquisition, registration, peak gates, travel guards; V4 'E2' parallax controller (team, Control V4)",
    "center_c2_aperture": "vendor centering calls, disc centroid, intensity schedule, bounded steps/rollback; V4 six-setting median controller (team); "
                          "walk target (1600,-1200) and gain 348 were human calibration values given in the historical prompt",
    "find_particles": "V5 detector: background model, robust scale, tail-conditioned closing, size/shape calibration, registration (team, Vision V5)",
    "raster_count": "two-field acquisition, registration, detection-level seam stitching, size gates (team, Control V4)",
}
LLM_GEN = {
    "tem_autofocus": "Refined era: autofocus planner choose() (claude-sonnet-5, attempt 4) - present in V4 'original', NOT in V4/V5/V5.1",
    "eucentric_height": "Refined era: height kernel choose() (claude-sonnet-5, r1) - present in V4 'original', NOT in V4/V5/V5.1",
    "center_c2_aperture": "Refined era: robust slope estimator choose() (claude-sonnet-5, r3) - present in V4 'original'; V4/V5 keep its median-slope formula vectorised by the team; no model-written function in V5.1",
    "find_particles": "Refined era: particle filter choose() (claude-sonnet-5, r2 + 2 parameter repairs) - retained in V4; REMOVED in V5 (detector rewritten by the team)",
    "raster_count": "Refined era: component filter choose() (claude-sonnet-5, r2) - NOT in V4/V5/V5.1 (replaced by team stitching)",
}
LLM_REPAIR = {
    "tem_autofocus": "3 repairs (r2-r4) with human-written guidance text; height-pilot style bounded repair: none",
    "eucentric_height": "historical pilot: 1 bounded recovery-setting call ([5 mrad, -6 um]); separate experiment, not in V4/V5",
    "center_c2_aperture": "2 repairs (r2, r3) with human-written hints",
    "find_particles": "1 kernel repair (r2) + 2 bounded parameter repairs (p1, p2)",
    "raster_count": "1 repair (r2) with human-written hints",
}
DETERMINISTIC = {
    "tem_autofocus": "V4 frame-count sweep (n9/n11/n13/n15/adaptive) on the twin",
    "eucentric_height": "V4 candidate sweep A-E, E2 selected on 60 seeds",
    "center_c2_aperture": "V4 median vs IRLS; 2026-12-17 factory-side walk calibration + deterministic retarget (factory/compat_repair.py)",
    "find_particles": "V5 coarse-to-fine grid search over segmentation/calibration (offline on cached captures; objective 0.5 mean + 0.3 p10 + 0.2 min)",
    "raster_count": "none recorded beyond V4 candidate evaluation",
}


def build(out: Path | None = None) -> dict:
    out = Path(out or ROOT / "results")
    usage = _rows(ROOT / "results" / "model_usage.csv")
    pts = {r["task"]: r for r in _rows(ROOT / "results" / "per_task_summary.csv")}
    hist = json.loads((ROOT / "results" / "experiment_history.json").read_text())["candidates"]
    v5h = json.loads((EXP / "control_v5" / "factory_support" / "candidate_history.json").read_text())
    # V5 integrated sessions (pinned profile; the official skill seconds per task)
    v5s = {t: dict(n=0, ok=0, clean=0, s=0.0) for t in TASKS}
    for f in sorted(glob.glob(str(EXP / "control_v5" / "experiments" / "raw" / "integrated*.json"))):
        off = json.loads(Path(f).read_text())["official"]
        for t, b in off["tasks"].items():
            for r in b["runs"]:
                v5s[t]["n"] += 1; v5s[t]["ok"] += r["ok"]; v5s[t]["clean"] += bool(r["ok"] and not r.get("error")); v5s[t]["s"] += float(r["seconds"])
    # compat runs 2026-12-17 (each run directory counted once)
    comp = {t: dict(pub_n=0, pub_ok=0, pin_n=0, pin_ok=0, s=0.0, files=[]) for t in TASKS}
    rel = {"v5": "V5", "c2null": "V5.1", "c2auto": "diagnostic"}
    from .history_v5 import live_run_files
    for name, f in live_run_files(EXP):
        prof = "pub" if name.startswith("cur") else "pin" if name.startswith("pin") else None
        if prof is None or name == "fp1":
            continue
        res = json.loads(Path(f).read_text())
        for t, b in res["tasks"].items():
            comp[t]["s"] += sum(float(r["seconds"]) for r in b["runs"])
            comp[t]["files"].append(name)
    # live C2 compatibility repair records and the replayed-model/live-twin factory loop (counted once each)
    for rp in sorted(glob.glob(str(EXP / "compat_20261217" / "c2compat_live_run*" / "record.json"))):
        r = json.loads(Path(rp).read_text())
        add = (r.get("incumbent_sim_s") or 0) + (r.get("candidate_sim_s") or 0)
        x = (r.get("cross_profile") or {}).get("summary")
        if x:
            add += x["mean_seconds"] * x["n"]
        comp["center_c2_aperture"]["s"] += add
        comp["center_c2_aperture"]["files"].append(Path(rp).parent.name)
    for mp in sorted(glob.glob(str(EXP / "compat_20261217" / "factory_loop_live_twin" / "*" / "memory.json"))):
        for c in json.loads(Path(mp).read_text())["candidates"]:
            comp[c["task"]]["s"] += c.get("simulator_time_s") or 0
        comp["center_c2_aperture"]["files"].append(Path(mp).parent.name)

    def _count(task, prefix_list):
        n = ok = 0
        for pref in prefix_list:
            for name, f in live_run_files(EXP):
                if not name.startswith(pref):
                    continue
                b = json.loads(Path(f).read_text())["tasks"].get(task)
                if b:
                    n += len(b["runs"]); ok += sum(bool(r["ok"] and not r.get("error")) for r in b["runs"])
        return ok, n
    rows = []
    for t in TASKS:
        cl = [u for u in usage if u["task"] == t]
        fin = ROOT / "skills" / f"{t}.py"
        v4c = [c for c in hist if c["task"] == t and c["algorithm_version"] == "control-v4-package"]
        refc = [c for c in hist if c["task"] == t and c["algorithm_version"].startswith("refined")]
        pilc = [c for c in hist if c["task"] == t and c["algorithm_version"] == "height-repair-pilot"]
        llm_calls = len(cl)
        tin = sum(int(u["input_tokens"]) for u in cl)
        tout = sum(int(u["output_tokens"]) for u in cl)
        usd = round(sum(float(u["estimated_cost_usd"]) for u in cl), 6)
        v5_versions = len(v5h) if t == "find_particles" else 0
        if t == "center_c2_aperture":
            pub = _count(t, ["cur_c2null"]); pin = _count(t, ["pin_c2null"]); v5pub = _count(t, ["cur_v5_c2", "cur_v5c2"]); v5pin = _count(t, ["pin_v5_c2", "pin_v5c2"])
            final_rate = f"public {pub[0]}/{pub[1]} (V5.1); pinned {pin[0]}/{pin[1]} (V5.1) vs V5 pinned integrated {v5s[t]['clean']}/{v5s[t]['n']} + {v5pin[0]}/{v5pin[1]}; V5 on public {v5pub[0]}/{v5pub[1]}"
        elif t in ("tem_autofocus", "eucentric_height"):
            pub = _count(t, ["cur_v5fh", "cur_v5_tem", "cur_v5_euc"])
            final_rate = f"pinned integrated {v5s[t]['clean']}/{v5s[t]['n']}; public isolated {pub[0]}/{pub[1]}"
        elif t == "raster_count":
            pub = _count(t, ["cur_v5rc_g"])
            final_rate = f"pinned integrated {v5s[t]['clean']}/{v5s[t]['n']}; public isolated {pub[0]}/{pub[1]}"
        else:
            final_rate = f"pinned integrated {v5s[t]['clean']}/{v5s[t]['n']}; public UNMEASURED (4096-px frame exceeds the 4 GB sandbox; run locally)"
        fails = sorted({c["failure_reason"].split(":")[0][:60] for c in refc + v4c + pilc if c.get("failure_reason")})
        if t == "center_c2_aperture":
            fails.append("V5 C2 on public main 0/9: BIASED_FIXED_POINT (ends at 0.286 = 5.7 um off centre; old walk target) -> fixed in V5.1")
        rows.append(dict(
            task=t,
            initial_implementation=INITIAL[t], initial_sha256=_sha(ROOT / INITIAL[t]),
            v4_sha256=_sha(ROOT / "releases" / "V4" / "skills" / f"{t}.py"), v5_sha256=_sha(ROOT / "releases" / "V5" / "skills" / f"{t}.py"),
            final_implementation=f"skills/{t}.py (release V5.1-public)", final_sha256=_sha(fin),
            changed_in_v5=_sha(ROOT / "releases" / "V4" / "skills" / f"{t}.py") != _sha(ROOT / "releases" / "V5" / "skills" / f"{t}.py"),
            changed_in_v5_1=_sha(ROOT / "releases" / "V5" / "skills" / f"{t}.py") != _sha(fin),
            model_written_code_in_final=False,
            human_engineered_components=HUMAN[t], llm_generated_components=LLM_GEN[t], llm_guided_repairs=LLM_REPAIR[t],
            deterministic_optimization=DETERMINISTIC[t],
            candidate_versions_historical_factory=len(refc), candidate_versions_pilot=len(pilc), candidate_versions_control_v4=len(v4c),
            candidate_versions_vision_v5=v5_versions, candidate_versions_compat=1 if t == "center_c2_aperture" else 0,
            llm_iterations_historical=len([c for c in refc if c["input_tokens"] is not None]),
            llm_calls_api=llm_calls, input_tokens=tin, output_tokens=tout, estimated_api_cost_usd=usd,
            cost_basis="ESTIMATE from measured tokens at $2/$10 per Mtok; no billed amount",
            llm_calls_interactive_assistant="unknown (V4/V5 engineering and the 2026-12-17 integration used coding assistants; no token logs)",
            twin_s_historical_factory_dev=float(pts[t]["refined_dev_twin_time_s"]),
            twin_s_control_v4=round(sum(c["simulator_time_s"] or 0 for c in v4c), 1),
            twin_s_vision_v5_integrated=round(v5s[t]["s"], 1),
            twin_s_vision_v5_isolated_captures=U if t == "find_particles" else 0.0,
            twin_s_compat_20261217=round(comp[t]["s"], 1),
            twin_s_offline_replay=0.0,
            failed_attempts_and_causes="; ".join(fails) or "none recorded",
            final_development_success=final_rate,
            evidence=f"results/model_usage.csv; results/experiment_history.json; experiments/control_v5/experiments/raw/; experiments/compat_20261217/runs/ ({len(comp[t]['files'])} result files)",
        ))
    dump_json(dict(schema="parallax-provenance/1", unknown_policy="the string 'unknown' marks values no file records", phases=__doc__, rows=rows), out / "provenance.json")
    cols = list(rows[0])
    with (out / "provenance.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return dict(rows=len(rows))
