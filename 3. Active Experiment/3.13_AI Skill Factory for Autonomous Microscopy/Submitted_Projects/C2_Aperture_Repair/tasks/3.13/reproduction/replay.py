#!/usr/bin/env python3
"""Offline replay for task 3.13. Python 3.10+, standard library only, no arguments.

Verifies the SHA-256 of every shipped file, rebuilds the compact evidence tables from the
original sources and recomputes the headline numbers. Checks are plain `if ...: fail` so
they still hold under `python -O`. Writes nothing.
"""
import csv
import hashlib
import io
import json
import re
import sys
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
MANIFEST = {
    "SOLVER_PIN.json": "a5e63472077937923cf34cb8bc52534aa540a7e7882099900b3368c36dbea115",
    "verify_solver.py": "4c25a71796b5874028df6d5b018908347be88961ae296864ceb577684a84ac5a",
    "sources/frane-8884e4f/tasks/3.13-frane/results/runs/skills_example/result.json": "1304c0a59e80f9c8999a81c3025c70176e0d5c86f79a10517b8b229520bce8f0",
    "sources/frane-8884e4f/tasks/3.13-frane/solutions/frane/SHA256SUMS": "ef623a237245d6c43ea0cfcd3579fc83d453ff3c1ad79ba54c2934b047c1d964",
    "sources/frane-8884e4f/tasks/3.13-frane/solutions/frane/results/acceptance_701_714.jsonl": "b101a32bdfeda4ba5d7c777f761ba3af477956871fc6b320ebd0a13748fcb682",
    "sources/frane-8884e4f/tasks/3.13-frane/solutions/frane/results/final_401_428.jsonl": "95352c98d2a897e90a3e313941e1fb8d1daf9a58221630a8598dc6e4df4c1751",
    "sources/frane-8884e4f/tasks/3.13-frane/solutions/frane/runner/RULE.md": "be468ba06380fb14d65017b3b73fa4487df55ad00ffaecb04348d6ad962ba635",
    "sources/frane-8884e4f/tasks/3.13-frane/solutions/frane/runner/judge.py": "cad4c4aeab387ec809765985bca158fb077c0bf71ea8ed71b8834b3b6527cbb4",
    "sources/main-4c8fc35/tasks/3.13/research/replay_1217.py": "6b91ea486c070b35b7b47f1e6577c5881ca15b41e1ab27a0c51c73789d802c26",
    "sources/main-4c8fc35/tasks/3.13/solutions/frane/logs/heldout_201_210.txt": "f776043dde0a0820771c33576b5464dfe34b64b90599d6a3f493f3e0b7398afb",
    "sources/main-4c8fc35/tasks/3.13/solutions/frane/skills/result.json": "86d428d2eda590702272c1e91c395be5829b964032a2b27b7b1c136e054bcc2f",
    "evidence/accepted_701_714.csv": "8fb82f24b06f6ab97a78818164b43790f083b3ecf60b4f9f883c517c18b9728a",
    "evidence/heldout_201_210.csv": "9d6aeef2dcacac82363f32609d15a97c5a539f7486a60eec1f20f8c6ecf81fdc",
    "evidence/older_401_428.csv": "4a367ae0506590fea87c3a9dc40d8c161c0f4b20bc059bc557ac7a7325bb8f19"
}


def fail(reason):
    print("FAIL " + reason, file=sys.stderr)
    raise SystemExit(1)


def require(condition, reason):
    if not condition:
        fail(reason)


def check_files():
    """Every file under sources/ and evidence/ must be listed with its digest, and nothing else."""
    found = {}
    for name in ("SOLVER_PIN.json", "verify_solver.py"):
        if (HERE / name).is_file():
            found[name] = hashlib.sha256((HERE / name).read_bytes()).hexdigest()
    for sub in ("sources", "evidence"):
        base = HERE / sub
        require(base.is_dir(), "missing folder " + sub)
        for p in sorted(base.rglob("*")):
            require(not p.is_symlink(), "symbolic link " + p.name)
            if p.is_file():
                found[p.relative_to(HERE).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    allowed = {"README.md", "replay.py", "sources", "evidence", "SOLVER_PIN.json", "verify_solver.py"}
    stray = sorted(p.name for p in HERE.iterdir() if p.name not in allowed)
    require(not stray, "unlisted entry " + ", ".join(stray))
    for name, digest in MANIFEST.items():
        require(name in found, "missing file " + name)
        require(found[name] == digest, "digest mismatch " + name)
    extra = sorted(set(found) - set(MANIFEST))
    require(not extra, "unlisted file " + ", ".join(extra))
    return len(MANIFEST)


def read(name):
    return (HERE / name).read_bytes()


def table(rows, fields):
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(fields)
    for r in rows:
        w.writerow([r[f] for f in fields])
    return out.getvalue().encode()


F = "sources/frane-8884e4f/tasks/3.13-frane/"
M = "sources/main-4c8fc35/tasks/3.13/"
ACCEPT = F + "solutions/frane/results/acceptance_701_714.jsonl"
OLD = F + "solutions/frane/results/final_401_428.jsonl"
BASE = F + "results/runs/skills_example/result.json"
LOG = M + "solutions/frane/logs/heldout_201_210.txt"
SAVED = M + "solutions/frane/skills/result.json"
SKILLS = ["tem_autofocus", "eucentric_height", "center_c2_aperture", "find_particles", "raster_count"]
CHECKS = {  # same pass rules as research/replay_1217.py in main 4c8fc35
    "tem_autofocus": lambda r: abs(r["defocus_nm"]) < 50,
    "eucentric_height": lambda r: abs(r["end_um"]) < 0.5,
    "center_c2_aperture": lambda r: r["end"] < 0.01,
    "find_particles": lambda r: 2 * r["matched"] / (r["true"] + r["found"]) >= 0.6,
    "raster_count": lambda r: abs(r["count"] - r["true"]) <= 0.15 * max(1, r["true"]),
}


def jsonl(name):
    return [json.loads(l) for l in read(name).decode().splitlines() if l.strip()]


def derive():
    """Compact evidence tables, rebuilt only from the original sources."""
    acc = jsonl(ACCEPT)
    rows = [dict(version="AB"[0] if r["set"] == "A" else "B", task=r["task"], case=r["case"], seed=r["seed"],
                 ok=int(r["ok"]), seconds=r["seconds"], true=r["check"].get("true", ""),
                 count=r["result"].get("count", ""), error=r["error"] or "") for r in acc]
    acc_csv = table(rows, ["version", "task", "case", "seed", "ok", "seconds", "true", "count", "error"])
    old = [dict(version=r["set"], task=r["task"], case=r["case"], seed=r["seed"], ok=int(r["ok"]),
                seconds=r["seconds"]) for r in jsonl(OLD)]
    old_csv = table(old, ["version", "task", "case", "seed", "ok", "seconds"])
    saved = json.loads(read(SAVED).decode())["tasks"]
    log = read(LOG).decode()
    counts = [json.loads(x) for x in re.findall(r"n at score .*?typ (\[.*\])", log)]
    require(len(counts) == log.count("cover 1.000") == 10, "held-out log shape")
    hold = []
    for name in SKILLS:
        for i, r in enumerate(saved[name]["runs"]):
            hold.append(dict(task=name, seed=r["seed"], ok=int(r["ok"]), seconds=r["seconds"],
                             count_at_0_2=counts[i][2] if name == "raster_count" else "",
                             count_at_0_3=counts[i][3] if name == "raster_count" else ""))
    hold_csv = table(hold, ["task", "seed", "ok", "seconds", "count_at_0_2", "count_at_0_3"])
    return {"evidence/accepted_701_714.csv": acc_csv, "evidence/older_401_428.csv": old_csv,
            "evidence/heldout_201_210.csv": hold_csv}


def load(name):
    return list(csv.DictReader(io.StringIO(read(name).decode())))


def per_skill_score(rows):
    n = len(rows)
    return sum(int(r["ok"]) for r in rows) / n / (1 + mean(float(r["seconds"]) for r in rows) / 300)


def main():
    nfiles = check_files()
    for name, data in derive().items():
        require(read(name) == data, "evidence does not match sources: " + name)
    out = {}

    # 1. held-out seeds 201-210: archived outcomes of the factory version (main replay_1217.py logic)
    hold = load("evidence/heldout_201_210.csv")
    saved = json.loads(read(SAVED).decode())["tasks"]
    for name in SKILLS:
        for r, s in zip((x for x in hold if x["task"] == name), saved[name]["runs"]):
            require(not s["error"] and CHECKS[name](s) == s["ok"] == bool(int(r["ok"])), "pass rule disagrees " + name)
    def held(threshold_col):
        passes, misses, scores = 0, [], []
        for name in SKILLS:
            rows = [x for x in hold if x["task"] == name]
            require([int(x["seed"]) for x in rows] == list(range(201, 211)), "seed set " + name)
            ok = []
            for x, s in zip(rows, saved[name]["runs"]):
                if name == "raster_count":
                    s = dict(s, count=int(x[threshold_col]))
                good = CHECKS[name](s)
                ok.append(good)
                if not good:
                    misses.append((name, int(x["seed"])))
            passes += sum(ok)
            scores.append(mean(ok) / (1 + mean(float(x["seconds"]) for x in rows) / 300))
        return passes, misses, round(mean(scores), 6)
    logged = held("count_at_0_2")
    post = held("count_at_0_3")
    require(logged == (48, [("find_particles", 203), ("raster_count", 201)], 0.934219), "201-210 logged %r" % (logged,))
    require(post == (49, [("find_particles", 203)], 0.953124), "201-210 post hoc %r" % (post,))
    s201 = [x for x in hold if x["task"] == "raster_count" and x["seed"] == "201"][0]
    true201 = [r for r in saved["raster_count"]["runs"] if r["seed"] == 201][0]["true"]
    margin = round(15 - 100 * abs(int(s201["count_at_0_3"]) - true201) / true201, 2)
    require(margin == 0.58, "seed 201 margin")
    out["A_factory_version_seeds_201_210"] = dict(passed="48/50", score=logged[2], misses=logged[1],
                                                 post_hoc_raster_threshold_0_3=dict(passed="49/50", score=post[2], seed_201_margin_to_15pct_pp=margin))

    # 2. submitted skills on unseen seeds 701-705, and raster_count 701-714 (rule fixed before the run)
    acc = load("evidence/accepted_701_714.csv")
    block = {}
    for v in ("A", "B"):
        per = {}
        for name in SKILLS:
            rows = [r for r in acc if r["version"] == v and r["task"] == name and 701 <= int(r["seed"]) <= 705]
            require(len(rows) == 5, "need 5 runs %s %s" % (v, name))
            per[name] = dict(passed="%d/5" % sum(int(r["ok"]) for r in rows),
                             mean_s=round(mean(float(r["seconds"]) for r in rows), 1),
                             score=round(per_skill_score(rows), 3))
        ras = [r for r in acc if r["version"] == v and r["task"] == "raster_count"]
        require(sorted(int(r["seed"]) for r in ras) == list(range(701, 715)), "raster seeds")
        block[v] = dict(per_skill=per, mean_of_five_skills_this_test=round(mean(per_skill_score(
            [r for r in acc if r["version"] == v and r["task"] == n and 701 <= int(r["seed"]) <= 705]) for n in SKILLS), 4),
            raster_count_701_714="%d/14" % sum(int(r["ok"]) for r in ras))
    require(block["B"]["mean_of_five_skills_this_test"] == 0.9424 and block["A"]["mean_of_five_skills_this_test"] == 0.9450,
            "701-705 scores")
    require(block["B"]["raster_count_701_714"] == block["A"]["raster_count_701_714"] == "14/14", "raster 14/14")
    require(all(v["passed"] == "5/5" for v in block["B"]["per_skill"].values()), "B passes")
    out["B_submitted_seeds_701_705"] = block["B"]
    out["A_older_stored_axes_same_seeds_701_705"] = block["A"]

    # 3. baseline: organisers' example skills on seeds 1-3 (only autofocus exists; other seeds, not comparable)
    base = json.loads(read(BASE).decode())
    present = [n for n, v in base["tasks"].items() if "runs" in v]
    require(present == ["tem_autofocus"], "baseline skills")
    base_score = round(mean(v["score"] for v in base["tasks"].values()), 4)
    require(base_score == 0.1933, "baseline score")
    out["baseline_example_skills_seeds_1_3"] = dict(score=base_score, skills_present=present,
                                                    comparable_to_other_blocks=False)

    # 4. limitations recorded in the same files
    old = load("evidence/older_401_428.csv")
    def tally(task, case, version):
        rows = [r for r in old if r["task"] == task and r["case"] == case and r["version"] == version]
        return "%d/%d" % (sum(int(r["ok"]) for r in rows), len(rows))
    lim = dict(find_particles_lacey_carbon_factory_version=tally("find_particles", "MgO_lacey", "old"),
               find_particles_lacey_carbon_stored_axes_version=tally("find_particles", "MgO_lacey", "new"),
               raster_count_all_cases_factory_version=("%d/%d" % (sum(int(r["ok"]) for r in old if r["task"] == "raster_count" and r["version"] == "old"),
                                                       sum(1 for r in old if r["task"] == "raster_count" and r["version"] == "old"))),
               raster_count_all_cases_stored_axes_version=("%d/%d" % (sum(int(r["ok"]) for r in old if r["task"] == "raster_count" and r["version"] == "new"),
                                                       sum(1 for r in old if r["task"] == "raster_count" and r["version"] == "new"))))
    require(lim == dict(find_particles_lacey_carbon_factory_version="0/6", find_particles_lacey_carbon_stored_axes_version="0/6",
                        raster_count_all_cases_factory_version="19/36", raster_count_all_cases_stored_axes_version="36/36"), "limitations %r" % lim)
    out["limitations_older_stored_axes_seeds_401_428"] = lim

    print(json.dumps(out, indent=1, ensure_ascii=False))
    print("PASS task 3.13: %d shipped files verified. Recomputed per block and never pooled across blocks:" % nfiles)
    print("  A factory version, seeds 201-210: 48/50 (0.934219 at logged times); post hoc raster threshold 0.3: 49/50")
    print("  B submitted skills, unseen seeds 701-705: 25/25 (0.9424 this test only); raster_count 701-714: 14/14")
    print("  baseline example skills, seeds 1-3: 0.1933 (only tem_autofocus present; not comparable)")
    print("  limits: lacey carbon find_particles 0/6; raster_count on seeds 401-428: factory version 19/36, later stored-axes version 36/36 (both older than the submitted file)")
    print("  SCOPE: simulator only, saved rows only (no simulator, no new runs). NO aggregate across blocks, versions or seed sets.")


if __name__ == "__main__":
    main()
