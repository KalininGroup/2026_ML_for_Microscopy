"""Build dashboard/TEMPO-Dashboard.html: one offline file = dashboard/template.html + data embedded from results/ and
experiments/. Every number shown is computed from repository files at build time; nothing is fetched at view time.
usage: python -m factory dashboard-v5
"""
from __future__ import annotations

import csv
import glob
import json
import re
from pathlib import Path

from .config import ROOT

TEMPLATE = ROOT / "dashboard" / "template.html"
OUT = ROOT / "dashboard" / "TEMPO-Dashboard.html"


def _csv(p):
    return list(csv.DictReader(open(p)))


def data() -> dict:
    ps = _csv(ROOT / "experiments/control_v5/results/per_seed_results.csv")
    pairs = {}
    for r in ps:
        k = (r["scene"], r["seed"], r["group"])
        pairs.setdefault(k, {})[r["method"]] = r
    paired = []
    for (scene, seed, group), m in pairs.items():
        if "original" in m and "recommended" in m:
            o, v = m["original"], m["recommended"]
            paired.append(dict(scene=scene, seed=int(seed), group=group, prior=not scene.startswith(("cacheDev", "cacheReg", "cacheSelect")),
                               split="development 1-30" if scene.startswith("cacheDev") else "selection 31-40" if scene.startswith("cacheSelect") else "locked 41-60" if scene.startswith("cacheReg") else "after prior controls",
                               true=int(v["true"]), v4=[float(o["precision"]), float(o["recall"]), float(o["f1"]), int(o["found"]), int(o["matched"])],
                               v5=[float(v["precision"]), float(v["recall"]), float(v["f1"]), int(v["found"]), int(v["matched"])]))
    v4f = [p["v4"][2] for p in paired]; v5f = [p["v5"][2] for p in paired]
    summ = dict(n=len(paired), v4_mean=sum(v4f) / len(v4f), v5_mean=sum(v5f) / len(v5f), v4_min=min(v4f), v5_min=min(v5f),
                v4_pass=sum(f >= .6 for f in v4f), v5_pass=sum(f >= .6 for f in v5f), wins=sum(b > a for a, b in zip(v4f, v5f)))
    assert sum(p["prior"] for p in paired) == 12
    assert summ["n"] == 72 and round(summ["v4_mean"], 4) == 0.7921 and round(summ["v5_mean"], 4) == 0.8955, summ
    assert round(summ["v4_min"], 4) == 0.5556 and round(summ["v5_min"], 4) == 0.7750 and (summ["v4_pass"], summ["v5_pass"]) == (67, 72), summ
    shared = json.loads((ROOT / "results/v4_v5_shared_groups.json").read_text())
    comp = _csv(ROOT / "results/compat_runs.csv")
    cal = {p: json.loads((ROOT / f"experiments/compat_20261217/calibration/{f}.json").read_text()) for p, f in (("pinned-d6834ac", "pinned"), ("public-2286959", "public_main"))}
    rec = json.loads((ROOT / "experiments/compat_20261217/c2compat_live_run/record.json").read_text())
    loops = []
    for mp in sorted(glob.glob(str(ROOT / "experiments/compat_20261217/factory_loop_live_twin/*/memory.json"))):
        man = json.loads((Path(mp).parent / "manifest.json").read_text())
        loops.append(dict(profile=man["profile"], candidates=[dict(id=c["candidate_id"], status=c["status"], acceptance=c["acceptance"], score=c["official_score"],
                     sim_s=c["simulator_time_s"], fail=(c["failure_reason"] or "")[:90], tokens=[c["input_tokens"], c["output_tokens"]])
                     for c in json.loads(Path(mp).read_text())["candidates"]]))
    from .demo import c2_chain, height_pilot_trace
    usage = _csv(ROOT / "results/model_usage.csv")
    prov = _csv(ROOT / "results/provenance.csv")
    keep = ["task", "initial_sha256", "v4_sha256", "v5_sha256", "final_sha256", "changed_in_v5", "changed_in_v5_1", "model_written_code_in_final",
            "human_engineered_components", "llm_generated_components", "llm_guided_repairs", "deterministic_optimization",
            "candidate_versions_historical_factory", "candidate_versions_control_v4", "candidate_versions_vision_v5", "llm_calls_api", "input_tokens", "output_tokens",
            "estimated_api_cost_usd", "twin_s_historical_factory_dev", "twin_s_control_v4", "twin_s_vision_v5_integrated", "twin_s_compat_20261217",
            "final_development_success", "failed_attempts_and_causes"]
    rels = {r: {l.split()[1].split("/")[-1]: l.split()[0] for l in (ROOT / "releases" / r / "SHA256SUMS").read_text().splitlines()} for r in ("V4", "V5", "V5.1-public")}
    extra = _extra()
    return dict(**extra, paired=paired, paired_summary=summ, shared=shared, compat=comp, calibration=cal, compat_record=rec, loops=loops,
                c2_chain=c2_chain(), height=height_pilot_trace(write=False), usage=usage, provenance=[{k: r[k] for k in keep} for r in prov],
                releases=rels, profiles=json.loads((ROOT / "compat/profiles.json").read_text()))


def _b64(p):
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(Path(p).read_bytes()).decode()


def _adaptive():
    """Residual of the STEM-Ronchigram estimate of the C2 offset (factory-side probe, truth used for scoring the idea only)."""
    out = []
    for prof in ("public", "pinned"):
        f = ROOT / f"experiments/tempo_20261217/c2_adaptive/probe_stem_{prof}.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text()):
            pts = r.get("pts") or []
            if len(pts) < 3:
                continue
            c = [q["centre"] for q in pts]; D = [q["metric"] for q in pts]
            m11, m21 = (c[1][0] - c[0][0]) / .1, (c[1][1] - c[0][1]) / .1
            m12, m22 = (c[2][0] - c[0][0]) / .1, (c[2][1] - c[0][1]) / .1
            det = m11 * m22 - m12 * m21
            ex, ey = (m22 * c[0][0] - m12 * c[0][1]) / det, (-m21 * c[0][0] + m11 * c[0][1]) / det
            tx, ty = ((D[1] ** 2 - D[0] ** 2) - .01) / .2, ((D[2] ** 2 - D[0] ** 2) - .01) / .2
            out.append(dict(profile=prof, seed=r["seed"], start_metric=D[0], residual=((ex - tx) ** 2 + (ey - ty) ** 2) ** .5))
    return out


def _extra() -> dict:
    fig = ROOT / "docs" / "figures"
    names = ["twin_autofocus_before", "twin_autofocus_after", "twin_c2_before_i434", "twin_c2_before_i524", "twin_c2_after_i434", "twin_c2_after_i524"]
    images = {n: _b64(fig / f"{n}.jpg") for n in names if (fig / f"{n}.jpg").exists()}
    meta_p = ROOT / "experiments/tempo_20261217/twin_images/meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    cand = _csv(ROOT / "results/candidate_comparison.csv")
    keep = ["task", "candidate_id", "parent_id", "evidence_kind", "authorship", "status", "acceptance", "n_unique_seed_trials", "clean_success_rate",
            "official_score", "simulator_time_s", "input_tokens", "output_tokens", "estimated_cost_usd", "failure_reason"]
    return dict(built=__import__("time").strftime("%Y-%m-%d"), images=images,
                image_meta=dict(autofocus=meta.get("autofocus"), c2=meta.get("c2"), note=meta.get("_note")),
                sessions=_csv(ROOT / "results/v5_integrated_sessions.csv"), failures=_csv(ROOT / "results/failure_summary.csv"),
                candidates=[{k: (r.get(k) or "")[:160] for k in keep} for r in cand], adaptive=_adaptive())


def build() -> Path:
    s = TEMPLATE.read_text()
    assert "__DATA__" in s
    payload = json.dumps(data(), separators=(",", ":"), default=str).replace("</", "<\\/")
    s = s.replace("__DATA__", payload, 1)
    assert "@" not in re.sub(r"data:image/jpeg;base64,[A-Za-z0-9+/=]+", "", s).replace("@media", "").replace("@page", ""), "unexpected '@' (e-mail?) in dashboard"
    OUT.write_text(s)
    return OUT
