"""Block `freezer`: validation gate (val seeds), delivery to config.SKILLS_OUT (factory_out/, never out/: out/ holds the
team's validated reference skills), then holdout seeds, compared with the reference on the same seeds."""
from __future__ import annotations

from . import bus, config
from .bundler import bundle
from .evaluator import evaluate


def freeze(task: str, best: dict, cfg, run_dir) -> dict:
    s, b = cfg.seeds, cfg.budget
    bus.status("freezer", "busy", "val seeds")
    bus.emit("freezer", "evaluator", "val", seeds=list(s.val))
    with bus.context(it=best["it"]):
        val = evaluate(best["path"], task, s.val, run_dir / ("it%02d" % best["it"]) / "val", cfg, "val")
    out = {"task": task, "best_it": best["it"], "val_success": val["success_rate"], "frozen": None}
    missed = []
    if s.labels:                                       # --select-seeds: every start condition must be handled
        by: dict = {}
        for r in val.get("runs", []):
            by.setdefault(s.labels.get(r["seed"], "?"), []).append(bool(r["ok"]))
        out["val_by_condition"] = {c: "%d/%d" % (sum(v), len(v)) for c, v in by.items()}
        missed = [c for c, v in by.items() if not any(v)]
    if val["success_rate"] < b.val_success or missed:
        bus.status("freezer", "fail", ("val %.0f%% < %.0f%%" % (100 * val["success_rate"], 100 * b.val_success))
                   if not missed else "val: no success on %s" % "; ".join(missed))
        out["val_missed_conditions"] = missed
        bus.emit("freezer", "orchestrator", "val_failed", **out)
        return out
    config.SKILLS_OUT.mkdir(exist_ok=True)
    dst = config.SKILLS_OUT / ("%s.py" % task)
    dst.write_text(bundle(best["path"].read_text(), emit=False))
    out["frozen"] = str(dst)
    bus.emit("freezer", "skills", "deliver", file=dst.name)
    bus.emit("freezer", "evaluator", "holdout", seeds=list(s.holdout))
    with bus.context(it=best["it"]):
        hold = evaluate(best["path"], task, s.holdout, run_dir / ("it%02d" % best["it"]) / "holdout", cfg, "holdout")
    out.update(holdout_success=hold["success_rate"], holdout_score=round(hold["score"], 3))
    try:
        out["vs_reference"] = compare_reference(task, hold, run_dir / ("it%02d" % best["it"]))
        bus.emit("freezer", "orchestrator", "vs_reference", **out["vs_reference"])
    except Exception as ex:                                  # a report, never a reason to fail the freeze
        out["vs_reference"] = {"error": repr(ex)[:160]}
    bus.emit("freezer", "orchestrator", "frozen", **out)
    bus.status("freezer", "ok", "%s frozen, holdout %.0f%%" % (task, 100 * hold["success_rate"]))
    return out


def _seed_view(r, task):
    c = r.get("check", {}) or {}
    v = {"ok": bool(r.get("ok")), "seconds": r.get("seconds")}
    oc = (c.get("position_diagnostic") or {}).get("offset_corrected") if task == "find_particles" else None
    v.update({k: c[k] for k in ("defocus_nm", "end_um", "end", "relative_error", "f1") if k in c})
    if oc:
        v["f1_offset_corrected"] = oc.get("f1")
    return v


def _load_bench(d, task):
    """Evaluator report ({"runs": [...]}) or `skillfactory bench` output ([{"task", "seeds": {seed: [ok, s, check]}}])."""
    if isinstance(d, list):
        d = next(x for x in d if x.get("task") == task)
        runs = [{"seed": int(k), "ok": v[0], "seconds": v[1], "check": v[2]} for k, v in d["seeds"].items()]
        return {"runs": runs, "success_rate": d["success_rate"], "mean_seconds": d["mean_seconds"], "score": d["score"]}
    return d


def compare_reference(task: str, hold: dict, it_dir) -> dict:
    """Factory freeze vs the team's validated skill (config.REFERENCE_BENCH) on the same holdout seeds.
    The reference is the result to reach (decision 17 Dec); the factory never overwrites it."""
    import json
    ref_path = config.REFERENCE_BENCH.get(task)
    if not ref_path or not ref_path.exists():
        return {"task": task, "reference": None}
    ref = _load_bench(json.loads(ref_path.read_text()), task)
    rs = {r["seed"]: r for r in ref.get("runs", [])}
    fs = {r["seed"]: r for r in hold.get("runs", [])}
    common = sorted(set(rs) & set(fs))
    rep = {"task": task, "reference": str(ref_path.relative_to(config.ROOT)), "seeds": common,
           "factory": {"success_rate": hold["success_rate"], "mean_seconds": round(hold["mean_seconds"], 1),
                       "score": round(hold["score"], 3)},
           "reference_result": {"success_rate": ref["success_rate"], "mean_seconds": round(ref["mean_seconds"], 1),
                                "score": round(ref["score"], 3)},
           "per_seed": {s: {"factory": _seed_view(fs[s], task), "reference": _seed_view(rs[s], task)} for s in common}}
    rep["reached_reference"] = bool(hold["success_rate"] >= ref["success_rate"])
    rep["score_gap"] = round(hold["score"] - ref["score"], 3)
    (it_dir / "vs_reference.json").write_text(json.dumps(rep, indent=1, default=str))
    bus.status("freezer", "ok" if rep["reached_reference"] else "fail",
               "%s vs reference: %.0f%% vs %.0f%%, score %.3f vs %.3f" % (
                   task, 100 * hold["success_rate"], 100 * ref["success_rate"], hold["score"], ref["score"]))
    return rep
