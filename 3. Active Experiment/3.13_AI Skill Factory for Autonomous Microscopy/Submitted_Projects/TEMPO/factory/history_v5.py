"""Ingest V5 integrated sessions and the 2026-12-17 compatibility runs into results/ (deterministic, offline).

results/v5_integrated_sessions.csv      one row per V5 integrated session (pinned profile, team evidence)
results/v4_v5_shared_groups.json        the four shared group schedules: V4 0.979848 vs V5 0.979498 (same denominator)
results/compat_runs.csv                 one row per (run directory, task, seed) of the 2026-12-17 live twin runs
"""
from __future__ import annotations

import csv
import glob
import json
from pathlib import Path

from .config import ROOT, dump_json
from .scoring import recompute_result

EXP = ROOT / "experiments"



def live_run_files(EXP):
    """(alias, path) of every recorded live-twin result of 2026-12-17. Runs of the compatibility study keep their names;
    the later all-seed runs in tempo_20261217/runs (pub_<task>_s<first>-<last>, public profile, skills/ = V5.1-public)
    get an alias in the same naming scheme so that both sets are counted by the same code."""
    import glob as _g
    from pathlib import Path as _P
    out = [(_P(f).parent.name, f) for f in sorted(_g.glob(str(EXP / "compat_20261217" / "runs" / "*" / "result.json")))]
    al = {"pub_focus": "cur_v5_tem_", "pub_height": "cur_v5_euc_", "pub_c2": "cur_c2null_", "pub_raster": "cur_v5rc_g_"}
    for f in sorted(_g.glob(str(EXP / "tempo_20261217" / "runs" / "pub_*" / "result.json"))):
        n = _P(f).parent.name
        for k, v in al.items():
            if n.startswith(k):
                out.append((v + n, f))
    return out

def build(out: Path | None = None) -> dict:
    out = Path(out or ROOT / "results")
    rows = []
    for f in sorted(glob.glob(str(EXP / "control_v5" / "experiments" / "raw" / "integrated*.json")), key=lambda p: int(Path(p).stem[10:])):
        d = json.loads(Path(f).read_text())
        off = d["official"]
        rc = recompute_result({"tasks": off["tasks"], "score": off["score"]})
        fp = off["tasks"]["find_particles"]["runs"]
        rows.append(dict(session=Path(f).stem, first_seed=min(r["seed"] for b in off["tasks"].values() for r in b["runs"]), official_score=off["score"],
                         recomputed=rc["overall"], clean=sum(1 for b in off["tasks"].values() for r in b["runs"] if r["ok"] and not r.get("error")),
                         checks=sum(len(b["runs"]) for b in off["tasks"].values()), particle_mean_f1=sum(r["f1"] for r in fp) / len(fp),
                         particle_min_f1=min(r["f1"] for r in fp), raster_max_rel_error=max(r["relative_error"] for r in off["tasks"]["raster_count"]["runs"]),
                         skill_seconds=sum(float(r["seconds"]) for b in off["tasks"].values() for r in b["runs"])))
    with (out / "v5_integrated_sessions.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
    v4 = {g: json.loads((EXP / "control_v4" / "raw" / f"group_{g}.json").read_text())["official"]["score"] for g in (1, 4, 7, 10)}
    v5 = {r["first_seed"]: r["official_score"] for r in rows if r["first_seed"] in (1, 4, 7, 10)}
    shared = dict(groups=[1, 4, 7, 10], v4=v4, v5=v5, v4_mean=sum(v4.values()) / 4, v5_mean=sum(v5.values()) / 4,
                  v5_six_session_mean=sum(r["official_score"] for r in rows) / len(rows),
                  note="same four group schedules (seeds 1-3, 4-6, 7-9, 10-12), separate twin sessions; the six-session V5 mean has a different denominator")
    dump_json(shared, out / "v4_v5_shared_groups.json")
    crow = []
    for name, f in live_run_files(EXP):
        prof = "public-2286959" if name.startswith("cur") else "pinned-d6834ac" if name.startswith("pin") else "public-2286959"
        skills = "V5.1 C2 candidate (null walk)" if "c2null" in name else "diagnostic: vendor auto-centering only" if "c2auto" in name else "V5"
        for t, b in json.loads(Path(f).read_text())["tasks"].items():
            for r in b["runs"]:
                crow.append(dict(run=name, profile=prof, skills=skills, task=t, seed=r["seed"], ok=r["ok"], clean=bool(r["ok"] and not r.get("error")),
                                 seconds=r["seconds"], error=r.get("error") or "", start=r.get("start", r.get("start_um", "")), end=r.get("end", r.get("end_um", r.get("defocus_nm", ""))),
                                 f1=r.get("f1", ""), relative_error=r.get("relative_error", "")))
    with (out / "compat_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(crow[0])); w.writeheader(); [w.writerow(r) for r in crow]
    return dict(v5_sessions=len(rows), shared_v4=round(shared["v4_mean"], 6), shared_v5=round(shared["v5_mean"], 6), compat_rows=len(crow))
