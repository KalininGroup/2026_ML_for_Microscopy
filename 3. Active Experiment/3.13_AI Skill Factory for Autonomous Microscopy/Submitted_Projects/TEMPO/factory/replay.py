"""Offline replay of the genuine historical evidence.

What is REPLAYED (recorded earlier, not re-run here):  model replies, simulator/grader results.
What is RE-EXECUTED LIVE on this machine:             parsing, hashing, AST validation, sandbox oracle, adapter composition,
                                                      score arithmetic, diagnosis, promotion, selection.
No network, no API key and no simulator are needed. Every line of the report carries an evidence tag.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

from . import diagnosis
from .adapters import adapter_source, compose, extract_kernel
from .config import Budget, ROOT, dump_json
from .loop import Factory
from .parsing import extract_code
from .providers import ReplayProvider
from .sandbox import check_kernel
from .scoring import mean_of_group_scores, recompute_result
from .simulator import ReplayBackend, folder_hashes

REF = ROOT / "experiments" / "refined_factory" / "records"
V4 = ROOT / "experiments" / "control_v4"
TAG_R, TAG_L = "[REPLAYED]", "[RE-EXECUTED]"


def _j(p):
    return json.loads(Path(p).read_text())


def recorded_replies() -> dict:
    """{ 'task/n': {text, model, tokens, usd} } built from the recorded request/usage/proposal files."""
    recs = {}
    for t in ("eucentric_height", "center_c2_aperture", "find_particles", "raster_count"):
        for n in (1, 2, 3, 4):
            d = REF / "full-01" / t / str(n)
            if d.exists():
                u = _j(d / "usage.json")
                recs[f"{t}/{n}"] = dict(text=(d / "proposal.txt").read_text(), model=u["model_id"], input_tokens=u["usage"]["prompt_tokens"],
                                        output_tokens=u["usage"]["completion_tokens"], estimated_usd=u["estimated_usd"], stop_reason=u.get("stop_reason"))
    for n in (1, 2, 3, 4):
        d = REF / "adaptive-01" / f"attempt-{n}"
        u = _j(d / "usage.json")
        recs[f"tem_autofocus/{n}"] = dict(text=(d / "proposal.txt").read_text(), model=u["model_id"], input_tokens=u["usage"]["prompt_tokens"],
                                          output_tokens=u["usage"]["completion_tokens"], estimated_usd=u["estimated_usd"], stop_reason=u.get("stop_reason"))
    return recs


def recorded_results() -> dict:
    """{(task, sha256 of composed skill): official task block} for skills whose composed source is a recorded file."""
    table, dev = {}, _j(REF / "full-01" / "dev.json")
    for t in ("eucentric_height", "center_c2_aperture", "find_particles", "raster_count"):
        p = REF / "full-01" / "merged" / f"{t}.py"
        table[(t, hashlib.sha256(p.read_bytes()).hexdigest())] = dev["tasks"][t]
    p = REF / "adaptive-01" / "attempt-4" / "tem_autofocus.py"
    table[("tem_autofocus", hashlib.sha256(p.read_bytes()).hexdigest())] = _j(REF / "adaptive-01" / "attempt-4" / "result.json")["tasks"]["tem_autofocus"]
    return table


def verify_static() -> list[dict]:
    """Integrity checks that need no model and no simulator."""
    out = []

    def add(name, ok, detail, tag=TAG_L):
        out.append(dict(check=name, ok=bool(ok), detail=detail, evidence=tag))

    # 1 release folders match their checksum manifests; skills/ is the V5.1-public release
    for rel in ("V4", "V5", "V5.1-public"):
        man = ROOT / "releases" / rel / "SHA256SUMS"
        want = {l.split()[1].split("/")[-1][:-3]: l.split()[0] for l in man.read_text().splitlines() if l.strip()}
        have = folder_hashes(ROOT / "releases" / rel / "skills")
        add(f"releases/{rel}/skills match SHA256SUMS", want == have and len(have) == 5, f"{len(have)} files, mismatches: {[k for k in want if want[k] != have.get(k)]}")
    v4man = {l.split()[1].split("/")[-1][:-3]: l.split()[0] for l in (V4 / "configurations" / "integrated.sha256").read_text().splitlines() if l.strip()}
    add("releases/V4 == Control V4 integrated_skills manifest", folder_hashes(ROOT / "releases" / "V4" / "skills") == v4man, "historical V4 manifest")
    s51 = folder_hashes(ROOT / "releases" / "V5.1-public" / "skills")
    add("skills/ == releases/V5.1-public/skills", folder_hashes(ROOT / "skills") == s51, "submission skills are the V5.1-public release")
    v5 = folder_hashes(ROOT / "releases" / "V5" / "skills")
    diff = sorted(k for k in v5 if v5[k] != s51.get(k))
    add("V5.1-public differs from V5 only in center_c2_aperture", diff == ["center_c2_aperture"], f"differing files: {diff}")
    from .compat_repair import retarget
    add("V5.1 C2 = deterministic retarget(V5 C2, measured public target 0,0)",
        retarget((ROOT / "releases" / "V5" / "skills" / "center_c2_aperture.py").read_text(), (0.0, 0.0)) == (ROOT / "skills" / "center_c2_aperture.py").read_text(),
        "byte-identical (factory/compat_repair.py)")
    # 1b V5 integrated sessions: recompute the 0.979852 headline and 90/90 from the raw session files
    v5raw = sorted((ROOT / "experiments" / "control_v5" / "experiments" / "raw").glob("integrated*.json"))
    scores, clean, tot = [], 0, 0
    for f in v5raw:
        d = _j(f)
        off = d.get("official") or d
        r = recompute_result({"tasks": off["tasks"], "score": off.get("score")})
        scores.append(r["overall"])
        clean += sum(1 for b in off["tasks"].values() for x in b["runs"] if x["ok"] and not x.get("error"))
        tot += sum(len(b["runs"]) for b in off["tasks"].values())
    mean5 = sum(scores) / len(scores) if scores else float("nan")
    add("V5 headline = mean of 6 integrated session scores", len(scores) == 6 and abs(mean5 - 0.979852) < 5e-7, f"{mean5:.6f} over {len(scores)} sessions (brief: 0.979852)", TAG_R + " data / " + TAG_L + " arithmetic")
    add("V5 integrated checks 90/90 clean", clean == tot == 90, f"{clean}/{tot}", TAG_R + " data / " + TAG_L + " arithmetic")
    # 2 official arithmetic for all recorded official result files
    bad, n = [], 0
    for p in sorted((V4 / "raw").glob("*.json")):
        d = _j(p)
        if "official" in d:
            n += 1
            r = recompute_result({"tasks": d["official"]["tasks"], "score": d["official"]["score"]})
            if not r["all_agree"]:
                bad.append(p.name)
    add("official score arithmetic on recorded V4 sessions", not bad, f"{n} sessions recomputed from per-seed runs; disagreements: {bad}", TAG_R + " data / " + TAG_L + " arithmetic")
    # 3 headline: mean of four group scores
    groups = {g: _j(V4 / "raw" / f"group_{g}.json")["official"] for g in (1, 4, 7, 10)}
    m = mean_of_group_scores(groups)
    add("V4 headline = mean of 4 group scores", abs(m - 0.979848) < 5e-7, f"{m:.6f} (brief: 0.979848)", TAG_R + " data / " + TAG_L + " arithmetic")
    clean = sum(1 for g in groups.values() for b in g["tasks"].values() for r in b["runs"] if r["ok"] and not r["error"])
    tot = sum(len(b["runs"]) for g in groups.values() for b in g["tasks"].values())
    add("V4 integrated checks 60/60 clean", clean == tot == 60, f"{clean}/{tot}", TAG_R + " data / " + TAG_L + " arithmetic")
    # 4 dashboard evidence equals the raw group files
    ev = _j(ROOT / "experiments" / "pilot" / "dashboard_evidence.json")["v4_groups"]
    same = all(abs(ev[str(g)]["score"] - groups[g]["score"]) < 1e-12 for g in groups)
    add("dashboard evidence == raw group files", same, "group scores identical", TAG_R + " data / " + TAG_L + " comparison")
    # 5 re-validate every recorded model reply with the CURRENT sandbox and compare with the recorded verdict
    rep = recorded_replies()
    for key, r in sorted(rep.items()):
        task = key.split("/")[0]
        n = key.split("/")[1]
        d = (REF / "adaptive-01" / f"attempt-{n}") if task == "tem_autofocus" else (REF / "full-01" / task / n)
        recorded_ok = (d / "checks.json").exists() and not (d / "rejected.txt").exists() and not (d / "failure.txt").exists()
        try:
            code = extract_code(r["text"])
            chk = check_kernel(task, code, profile="pinned-d6834ac")   # historical verdicts were made on the pinned benchmark
        except Exception as e:
            chk = dict(ok=False, code="PARSE", message=str(e))
        ok = chk["ok"] == recorded_ok
        cases = chk.get("oracle", {}).get("cases") if chk["ok"] else None
        if recorded_ok and (d / "checks.json").exists():
            want_cases = _j(d / "checks.json").get("cases", _j(d / "checks.json").get("passed"))
            if task != "tem_autofocus":
                ok = ok and cases == want_cases
        add(f"re-validate recorded reply {key}", ok, f"recorded verdict={'pass' if recorded_ok else 'reject'}, now={'pass' if chk['ok'] else 'reject:' + str(chk.get('code'))}" + (f", {cases} cases" if cases else ""), TAG_R + " reply / " + TAG_L + " validation")
    # 6 composition round-trip: recorded kernel + adapter == recorded skill file
    for t in ("eucentric_height", "center_c2_aperture", "raster_count"):
        merged = (REF / "full-01" / "merged" / f"{t}.py").read_text()
        add(f"compose({t}) reproduces the recorded skill file", compose(t, extract_kernel(merged)).strip() == merged.strip(), "byte-identical after stripping outer whitespace")
    af = (REF / "adaptive-01" / "attempt-4" / "tem_autofocus.py").read_text()
    kern = extract_kernel(af)
    add("compose(tem_autofocus) reproduces the recorded skill file", compose("tem_autofocus", kern).strip() == af.strip(), "planner inserted into the recorded template")
    return out


def replay_factory(task: str, workdir: Path | None = None) -> dict:
    """Run the real Factory loop with recorded model replies and recorded simulator results."""
    work = Path(workdir or tempfile.mkdtemp(prefix="factory-replay-"))
    base = work / "base_skills"
    base.mkdir(parents=True, exist_ok=True)
    for p in (ROOT / "skills").glob("*.py"):
        (base / p.name).write_bytes(p.read_bytes())
    prov = ReplayProvider(recorded_replies())
    backend = ReplayBackend(recorded_results())
    fac = Factory(work / "run", prov, backend, Budget(max_iterations=4, max_cost_usd=10.0, patience=3, max_repeats=3), base_skills=base,
                  regression_seeds=[], dev_seeds=(1, 2, 3), algorithm_version="factory-replay", log=lambda *_: None,
                  profile="pinned-d6834ac")   # recorded results belong to the historical benchmark
    from .adapters import make_adapter_from_skill
    fac.adapters[task] = make_adapter_from_skill((REF / "full-01" / "merged" / f"{task}.py").read_text()) if task not in ("tem_autofocus",) else adapter_source("tem_autofocus")
    out = fac.run_task(task, "generate")
    cands = [dict(candidate_id=c["candidate_id"], status=c["status"], acceptance=c["acceptance"], failure=c["failure_reason"], score=c["official_score"],
                  tokens=(c["input_tokens"], c["output_tokens"]), evidence_kind=c["evidence_kind"], codes=sorted({d["code"] for d in (c["diagnoses"] or [])})) for c in fac.memory.for_task(task)]
    return dict(task=task, result=out, candidates=cands)


def report(tasks=None, as_json=False, out: Path | None = None) -> dict:
    checks = verify_static()
    runs = {t: replay_factory(t) for t in (tasks or ("tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"))}
    rep = dict(note=f"{TAG_R} = recorded in an earlier real run; {TAG_L} = executed now on this machine. No new model calls or simulator runs happen in replay.",
               static_checks=checks, factory_replays=runs, all_checks_ok=all(c["ok"] for c in checks))
    if out:
        dump_json(rep, out)
    return rep
