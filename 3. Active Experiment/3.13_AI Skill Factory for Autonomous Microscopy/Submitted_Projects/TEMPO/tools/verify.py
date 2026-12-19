#!/usr/bin/env python3
"""Checks behind FINAL_VERIFY.sh (standard library only). Writes results/verification_report.json.

usage: python3 tools/verify.py [--sim-python PATH] [--sim] [--compat] [--quick]
Each check is PASS / FAIL / SKIP (SKIP = capability not available here, never counted as passed).
Seeds used by --sim / --compat: dev 1-3 only. Final seeds 1001-1020 and validation 201-220 are never run.
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
TASKS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
checks = []


def add(group, name, status, detail=""):
    checks.append(dict(group=group, check=name, status=status, detail=str(detail)[:600]))
    mark = {"PASS": "PASS ", "FAIL": "FAIL ", "SKIP": "SKIP ", "INFO": "INFO "}[status]
    print(f"  {mark} {group:<10} {name}" + (f"  — {str(detail)[:160]}" if detail and status != "PASS" else ""))


def run(cmd, timeout=1800, env=None):
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=env)
    return p.returncode, (p.stdout + p.stderr)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pdf_pages(path):
    data = Path(path).read_bytes()
    n = len(re.findall(rb"/Type\s*/Page[^s]", data))
    if n:
        return n
    for m in re.finditer(rb"stream\r?\n(.*?)endstream", data, re.S):   # object streams (compressed)
        try:
            n += len(re.findall(rb"/Type\s*/Page[^s]", zlib.decompress(m.group(1))))
        except Exception:
            pass
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-python", default=None)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--compat", action="store_true")
    ap.add_argument("--quick", action="store_true", help="skip replay (used inside archive checks)")
    a = ap.parse_args()
    t0 = time.time()
    simpy = a.sim_python if a.sim_python and Path(a.sim_python).exists() else None

    # 1 environment
    add("env", f"python {platform.python_version()} ({sys.executable})", "PASS" if sys.version_info >= (3, 10) else "FAIL")
    add("env", f"platform {platform.platform()}", "INFO")
    if simpy:
        rc, out = run([simpy, "-c", "import sys,numpy,scipy,skimage;import autoscript_tem_microscope_client as a;print(sys.version.split()[0],numpy.__version__,scipy.__version__,skimage.__version__)"])
        add("env", f"simulator python: {out.strip()[:80]}", "PASS" if rc == 0 else "FAIL", "" if rc == 0 else out[-200:])
    else:
        add("env", "simulator python (upstream/.venv)", "SKIP", "run ./setup.sh for live checks")
    # 2 upstream commits
    prof = json.loads((ROOT / "compat" / "profiles.json").read_text())["profiles"]
    for pname, base in (("pinned-d6834ac", ROOT / "upstream"), ("public-2286959", ROOT / "upstream" / "public")):
        for repo in ("MLM3_Challenges", "EDMORE"):
            d = base / repo
            if (d / ".git").exists() or (d / "mlm3").exists() or (d / "vendor").exists():
                rc, out = run(["git", "-C", str(d), "rev-parse", "HEAD"])
                ok = out.strip() == prof[pname][repo]
                add("commits", f"{pname} {repo} @ {out.strip()[:7]}", "PASS" if ok else "FAIL", f"expected {prof[pname][repo][:7]}")
            else:
                add("commits", f"{pname} {repo}", "SKIP", "not cloned (./setup.sh)")
    # 3 hashes
    for rel in ("V4", "V5", "V5.1-public"):
        man = ROOT / "releases" / rel / "SHA256SUMS"
        if not man.exists():
            add("hashes", f"releases/{rel}", "SKIP", "not in this archive"); continue
        bad = [l.split()[1] for l in man.read_text().splitlines() if l.strip() and sha(ROOT / "releases" / rel / "skills" / Path(l.split()[1]).name) != l.split()[0]]
        add("hashes", f"releases/{rel}/skills match SHA256SUMS", "FAIL" if bad else "PASS", bad)
    want = {l.split()[1].split("/")[-1]: l.split()[0] for l in (ROOT / "releases" / "V5.1-public" / "SHA256SUMS").read_text().splitlines() if l.strip()} \
        if (ROOT / "releases" / "V5.1-public" / "SHA256SUMS").exists() else None
    have = {p.name: sha(p) for p in (ROOT / "skills").glob("*.py")}
    if want:
        add("hashes", "skills/ == release V5.1-public", "PASS" if want == have else "FAIL", {k: v[:12] for k, v in have.items()})
    sums = ROOT / "SHA256SUMS"
    if sums.exists():
        bad = []
        for l in sums.read_text().splitlines():
            if not l.strip():
                continue
            h, f = l.split(None, 1)
            f = f.strip().lstrip("*")
            if not (ROOT / f).exists() or sha(ROOT / f) != h:
                bad.append(f)
        add("hashes", f"SHA256SUMS ({len(sums.read_text().splitlines())} files)", "FAIL" if bad else "PASS", bad[:5])
    # 4/5 metadata + prohibited constructs
    from factory.exporter import check_skill_file
    for t in TASKS:
        p = ROOT / "skills" / f"{t}.py"
        v = check_skill_file(p, t) if p.exists() else ["missing"]
        add("contract", f"skills/{t}.py metadata + allowed imports/calls", "FAIL" if v else "PASS", v)
    leak = [p.name for p in (ROOT / "skills").glob("*.py") for bad in ("factory", "anthropic", "benchmark_examples", "twin.", "mlm3", "1001")
            if bad in p.read_text()]
    add("contract", "no factory/LLM/truth/twin/final-seed references in skills", "FAIL" if leak else "PASS", leak)
    # 6 compile
    bad = []
    for p in list((ROOT / "factory").rglob("*.py")) + list((ROOT / "skills").glob("*.py")) + list((ROOT / "tests").glob("*.py")) + list((ROOT / "compat").glob("*.py")) + list((ROOT / "tools").glob("*.py")):
        try:
            ast.parse(p.read_text(), str(p))
        except SyntaxError as e:
            bad.append(f"{p.relative_to(ROOT)}: {e}")
    add("compile", "all Python sources parse", "FAIL" if bad else "PASS", bad)
    # 7 tests
    if (ROOT / "tests").exists():
        rc, out = run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."])
        m = re.search(r"Ran (\d+) tests", out)
        add("tests", f"unit/integration tests ({m.group(1) if m else '?'} run)", "PASS" if rc == 0 else "FAIL", out[-300:] if rc else re.findall(r"OK.*", out)[-1:])
        if simpy:
            rc, out = run([simpy, "-m", "unittest", "tests.test_v5_integration.TestSkillsImportWithoutLLM"])
            add("tests", "skills import with stub AutoScript, no LLM/network modules (simulator python)", "PASS" if rc == 0 else "FAIL", out[-200:])
    else:
        add("tests", "tests/", "SKIP", "not in this archive")
    # 8 replay + 9 numbers
    rc, out = run([sys.executable, "-m", "factory", "verify"])
    fails = [l for l in out.splitlines() if l.startswith("[FAIL]")]
    add("numbers", f"factory verify ({len([l for l in out.splitlines() if l.startswith('[PASS]')])} integrity checks)", "PASS" if rc == 0 else "FAIL", fails[:3])
    if not a.quick:
        rc, out = run([sys.executable, "-m", "factory", "replay"])
        add("replay", "offline replay of recorded factory runs", "PASS" if rc == 0 else "FAIL", out[-200:] if rc else "")
        rc, out = run([sys.executable, "-m", "factory", "demo"])
        add("replay", "failure->repair demo (offline)", "PASS" if rc == 0 and "promoted" in out else "FAIL", out[-200:] if rc else "")
    sh = json.loads((ROOT / "results" / "v4_v5_shared_groups.json").read_text())
    ok = abs(sh["v4_mean"] - 0.979848) < 5e-7 and abs(sh["v5_mean"] - 0.979498) < 5e-7 and abs(sh["v5_six_session_mean"] - 0.979852) < 5e-7
    add("numbers", "V4 0.979848 / V5 0.979498 (shared) / V5 0.979852 (six sessions)", "PASS" if ok else "FAIL", sh)
    import csv
    prov = list(csv.DictReader(open(ROOT / "results" / "provenance.csv")))
    calls = sum(int(r["llm_calls_api"]) for r in prov)
    add("numbers", f"provenance: 5 tasks, {calls} API calls, final hashes == skills/", "PASS" if len(prov) == 5 and calls == 15 and all(have.get(r["task"] + ".py") == r["final_sha256"] for r in prov) else "FAIL")
    # 10 dashboard data
    dash = ROOT / "dashboard" / "TEMPO-Dashboard.html"
    if dash.exists():
        s = dash.read_text()
        ext = re.findall(r'(?:src|href)\s*=\s*"(https?://[^"]+)"', s)
        add("dashboard", "offline single file (no external src/href)", "FAIL" if ext else "PASS", ext[:3])
        add("dashboard", "TEMPO branding, no e-mail address", "PASS" if "<title>TEMPO" in s and not re.search(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.sub(r"data:image/[^\"]+", "", s)) else "FAIL")
        m = re.search(r"const D=(\{.*?\});\nconst \$=", s, re.S)
        if m:
            D = json.loads(m.group(1).replace("<\\/", "</"))
            ps = D["paired_summary"]
            ok = (ps["n"], ps["v4_pass"], ps["v5_pass"], ps["wins"]) == (72, 67, 72, 72) and round(ps["v5_min"], 4) == 0.775 and \
                 {r["task"]: r["final_sha256"] for r in D["provenance"]} == {r["task"]: r["final_sha256"] for r in prov}
            add("dashboard", "embedded data matches results/ (72 pairs, 67->72, provenance hashes)", "PASS" if ok else "FAIL", ps)
        else:
            add("dashboard", "embedded data block", "FAIL", "not found")
    # 11 paper
    pdf = ROOT / "paper" / "TEMPO-Summary.pdf"
    if pdf.exists():
        n = pdf_pages(pdf)
        add("paper", f"TEMPO-Summary.pdf has exactly one page ({n})", "PASS" if n == 1 else "FAIL")
        tex = (ROOT / "paper" / "TEMPO-Summary.tex").read_text()
        need = ["0.979852", "0.979498", "0.979848", "0.7921", "0.8955", "60/60", "0/9", "development", "simulator"]
        miss = [x for x in need if x not in tex]
        add("paper", "paper states verified numbers and caveats", "FAIL" if miss else "PASS", miss)
    # 12 official evaluator loading
    if simpy:
        for pname, base in (("public", ROOT / "upstream" / "public" / "MLM3_Challenges"), ("pinned", ROOT / "upstream" / "MLM3_Challenges")):
            if (base / "mlm3" / "skills.py").exists():
                env = {**os.environ, "PYTHONPATH": str(base)}
                rc, out = run([simpy, "-c", "import sys;from mlm3 import skills as s;m=s.load_skills(sys.argv[1]);print(sorted(m));assert sorted(m)==sorted(s.TASKS)", str(ROOT / "skills")], env=env)
                add("evaluator", f"official mlm3.skills ({pname}) loads all five skills", "PASS" if rc == 0 else "FAIL", out[-200:])
            else:
                add("evaluator", f"official mlm3.skills ({pname})", "SKIP", "not cloned")
    else:
        add("evaluator", "official evaluator loading", "SKIP", "needs ./setup.sh")
    # 13 optional live
    env = {**os.environ, "FACTORY_SIM_PYTHON": simpy or ""}
    if a.sim:
        if not simpy:
            add("live", "development twin smoke test", "SKIP", "needs ./setup.sh")
        else:
            out_dir = ROOT / "results" / "evaluations" / f"verify-public-{time.strftime('%Y%m%d-%H%M%S')}"
            rc, out = run([sys.executable, "-m", "factory", "evaluate", "--skills", "skills", "--profile", "public", "--first-seed", "1", "--seeds", "3", "--out", str(out_dir)], timeout=3600, env=env)
            rows = re.findall(r"^(\w+)\s+(\d)/3\s+(\d)/3", out, re.M)
            allok = rc == 0 and len(rows) == 5 and all(r[2] == "3" for r in rows)
            add("live", "public profile, skills/, dev seeds 1-3: " + ", ".join(f"{r[0]} {r[2]}/3" for r in rows), "PASS" if allok else "FAIL", out[-300:] if not allok else str(out_dir.relative_to(ROOT)))
    if a.compat:
        if not simpy:
            add("compat", "C2 A/B on both profiles", "SKIP", "needs ./setup.sh")
        else:
            for pname in ("public", "pinned"):
                for label, folder in (("V5.1", "skills"), ("V5", "releases/V5/skills")):
                    out_dir = ROOT / "results" / "evaluations" / f"compat-{pname}-{label}-{time.strftime('%Y%m%d-%H%M%S')}"
                    rc, out = run([sys.executable, "-m", "factory", "evaluate", "--skills", folder, "--tasks", "center_c2_aperture", "--profile", pname,
                                   "--first-seed", "1", "--seeds", "3", "--out", str(out_dir)], timeout=1800, env=env)
                    m = re.search(r"center_c2_aperture\s+(\d)/3\s+(\d)/3", out)
                    expect = "3" if (pname == "public") == (label == "V5.1") else "0"
                    add("compat", f"C2 {label} on {pname}: {m.group(2) if m else '?'}/3 clean (expected {expect}/3)", "PASS" if m and m.group(2) == expect else "FAIL", out[-200:] if not m else "")
            rc, out = run([sys.executable, "-m", "factory", "evaluate", "--skills", "skills", "--tasks", "find_particles", "--profile", "public", "--first-seed", "1", "--seeds", "3",
                           "--out", str(ROOT / "results" / "evaluations" / f"compat-public-particles-{time.strftime('%Y%m%d-%H%M%S')}")], timeout=3600, env=env)
            m = re.search(r"find_particles\s+(\d)/3\s+(\d)/3", out)
            note = "twin process died (likely out of memory: the 4096-px survey needs several GB)" if "client is not running" in out else out[-300:]
            add("compat", f"find_particles V5.1 on public main: {m.group(2) if m else '?'}/3 clean (not measured in the integration sandbox)", "PASS" if m and m.group(2) == "3" else "FAIL", note if not (m and m.group(2) == "3") else "")
            rc, out = run([sys.executable, "compat/check_upstream.py"], timeout=600)
            add("compat", "public main unchanged since 2026-12-17 inspection", "PASS" if "matches the public-2286959 profile" in out else "FAIL", [l for l in out.splitlines() if l.startswith("VERDICT")][:3])
    # 14 report
    summary = {k: sum(1 for c in checks if c["status"] == k) for k in ("PASS", "FAIL", "SKIP", "INFO")}
    rep = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S%z"), seconds=round(time.time() - t0, 1), summary=summary, modes=dict(sim=a.sim, compat=a.compat),
               seed_policy="dev 1-3 only; validation 201-220 and final 1001-1020 never run", checks=checks)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "verification_report.json").write_text(json.dumps(rep, indent=1))
    print(f"\nSUMMARY: {summary['PASS']} passed, {summary['FAIL']} failed, {summary['SKIP']} skipped "
          f"({rep['seconds']} s) -> results/verification_report.json")
    return 1 if summary["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
