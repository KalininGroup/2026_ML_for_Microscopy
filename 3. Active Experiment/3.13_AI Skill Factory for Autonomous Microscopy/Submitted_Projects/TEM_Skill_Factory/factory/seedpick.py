"""Pick practice (training) seeds automatically: scan seeds with the bench's setup, then take the extremes.

    python factory/seedpick.py eucentric_height --first 1 --count 40 --max 5 --out picks.json

1. SCAN: for each seed, the setup of a real run (runner.setup with scan=True: twin reset, the earlier steps imitated
   with the truth instead of running their skills, prepare()), but no skill and no LLM; record the seed's hidden start values (ground truth, allowed for the factory). A few
   seconds per seed.
2. FEATURES: the values the bench's prepare() varies for this task (README table, "start (seeded)"), e.g. the
   height error for eucentric_height, the defocus for tem_autofocus, size class / needles / number of target
   particles for find_particles.
3. PICK: for every feature, the seeds with the lowest and the highest value (for a signed value also the one
   closest to 0), one seed per class for a feature with few values, plus a typical (median) seed; then the seeds
   that FAILED or came CLOSE to the pass line in earlier runs of the task (from the saved logs: hard cases that no
   number shows in advance, like a view on a hole). Duplicates removed, at most --max (+ up to 2 hard cases).
The picks, with the reason for each, are printed and written to --out.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from paths import MLM3 as ROOT  # noqa: E402,F401  (ROOT = the copied MLM3_Challenges bench)


def features(m, task, params, start, skills):
    """The seed's start values that the task's prepare() varies (numbers only)."""
    if task == "tem_autofocus":
        return {"defocus_nm": start.get("defocus_nm")}
    if task == "eucentric_height":
        return {"height_error_um": start.get("eucentricZ_um")}
    if task == "center_c2_aperture":
        return {"aperture_off_um": (start.get("c2Aperture") or 0) * 20.0}
    if task == "find_particles":
        p = m.specimen.stage.position
        cx, cy = float(p.x or 0) * 1e9, float(p.y or 0) * 1e9
        lo, hi = params["size_nm"]
        alo, ahi = params["aspect"]
        n = sum(1 for q in skills._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
                if lo <= q["equivalent_diameter_nm"] <= hi and alo <= skills._aspect(q) <= ahi)
        return {"size_min_nm": lo, "needles": 1 if alo >= 3 else 0, "n_targets": n}
    if task == "raster_count":
        return {"n_particles": len(skills._particles("Au_on_holey_carbon", *params["region_nm"]))}
    return {}


def hard_seeds(task):
    """Seeds that failed, crashed or came CLOSE (> 70 % of the pass line) with the LATEST skill version of this task
    (the version whose logs were written last, as in failure_report.py). Older versions are left out: their
    failures may have had other causes (once a wrong twin state made every seed fail)."""
    import failure_report as fr
    files = {}
    for f in fr.LOGS.glob(f"{task}_v*_seed*.json"):
        mt = fr.NAME.match(f.name)
        if mt and mt["task"] == task:
            files.setdefault(mt["v"], []).append(f)
    if not files:
        return {}
    newest = max(files, key=lambda v: max(f.stat().st_mtime for f in files[v]))
    out = {}
    for f in sorted(files[newest]):
        mt = fr.NAME.match(f.name)
        try:
            r = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        _, frac = fr.judge(task, r.get("check"))
        if not r.get("ok") or r.get("error") or frac > 0.7:
            s = int(mt["seed"])
            why = "failed" if not r.get("ok") else ("crashed" if r.get("error") else f"close ({100 * frac:.0f} % of limit)")
            out.setdefault(s, f"{why} in {f.stem}")
    return out


def pick(rows, task, max_n=5, max_hard=2):
    chosen = {}                                     # seed -> list of reasons (insertion order = priority)

    def add(seed, why):
        chosen.setdefault(seed, []).append(why)

    names = list(rows[0]["features"]) if rows else []
    for k, name in enumerate(names):
        vals = [(r["seed"], r["features"][name]) for r in rows if isinstance(r["features"].get(name), (int, float))]
        if not vals:
            continue
        uniq = sorted({v for _, v in vals})
        lo, hi = uniq[0], uniq[-1]
        if len(vals) > 4 and hi - lo <= 0.01 * max(abs(lo), abs(hi), 1e-12):
            # All seeds look the same: the setup is probably broken (e.g. a leftover state in the twin), not random.
            print(f"  WARNING: {name} is (almost) the same for all {len(vals)} scanned seeds ({lo:+.4g} .. {hi:+.4g}):"
                  f" the setup may be broken, check the twin state before trusting these seeds", flush=True)
        if len(uniq) <= 4:                         # a class (e.g. needles yes/no, size 10/20/40 nm)
            for u in uniq:
                add(next(s for s, v in vals if v == u), f"{name} = {u:g}")
            continue
        srt = sorted(vals, key=lambda t: t[1])
        add(srt[0][0], f"lowest {name} ({srt[0][1]:+.3g})")
        add(srt[-1][0], f"highest {name} ({srt[-1][1]:+.3g})")
        if srt[0][1] < 0 < srt[-1][1]:
            s0 = min(vals, key=lambda t: abs(t[1]))
            add(s0[0], f"{name} closest to 0 ({s0[1]:+.3g})")
        if k == 0:
            add(srt[len(srt) // 2][0], f"typical {name} ({srt[len(srt) // 2][1]:+.3g})")
    picked = list(chosen)[:max_n]
    hard = [s for s in hard_seeds(task) if s not in picked][:max_hard]
    reasons = {s: chosen[s] for s in picked}
    hs = hard_seeds(task)
    for s in hard:
        reasons[s] = [hs[s]]
    return picked + hard, reasons


SESSION_TASKS = ["center_c2_aperture", "eucentric_height", "tem_autofocus", "raster_count", "find_particles"]


def session_features(m, seed, skills, runner):
    """One seed = one session: the hidden start values of EVERY task for this seed, read in real-world order (the
    earlier steps imitated with the truth, as runner.setup(scan=True) does). A few seconds per seed."""
    runner.reset_twin(m)
    f = {}
    skills.prepare(m, "center_c2_aperture", seed)
    f["aperture_off_um"] = runner._c2_seeded_start(m, seed) * 20.0
    runner._c2_to(m, 0.0, 0.0)
    skills.prepare(m, "eucentric_height", seed)
    f["height_error_um"] = skills.metrics(m)["eucentricZ_um"]
    runner._height_to(m, 0.0)
    skills.prepare(m, "tem_autofocus", seed)
    f["defocus_nm"] = skills.metrics(m)["defocus_nm"]
    params, _ = skills.prepare(m, "raster_count", seed)
    f.update(features(m, "raster_count", params, {}, skills))
    params, _ = skills.prepare(m, "find_particles", seed)
    fp = features(m, "find_particles", params, {}, skills)
    f.update({"fp_" + k: v for k, v in fp.items()})
    return f


def pick_session(rows, max_n=6, max_hard=2):
    """One shared set of practice sessions for all tasks: cover, with as few seeds as possible, the extremes of every
    task's start value (a seed among the 3 most extreme counts, so one seed can cover several), every class of the
    find_particles targets, then add up to `max_hard` seeds that were hard for the latest skill of any task."""
    def top(name, rev, k=3):
        v = [(r["seed"], r["features"][name]) for r in rows]
        return {s for s, _ in sorted(v, key=lambda t: t[1], reverse=rev)[:k]}

    def near0(name, k=3):
        return {s for s, _ in sorted(((r["seed"], abs(r["features"][name])) for r in rows), key=lambda t: t[1])[:k]}

    goals = {
        "largest aperture offset": top("aperture_off_um", True), "smallest aperture offset": top("aperture_off_um", False),
        "most negative height error": top("height_error_um", False), "most positive height error": top("height_error_um", True),
        "height error closest to 0": near0("height_error_um"),
        "most negative defocus": top("defocus_nm", False), "most positive defocus": top("defocus_nm", True),
        "defocus closest to 0": near0("defocus_nm"),
        "fewest raster particles": top("n_particles", False), "most raster particles": top("n_particles", True),
        "fewest find_particles targets": top("fp_n_targets", False), "most find_particles targets": top("fp_n_targets", True),
    }
    for name in ("fp_size_min_nm", "fp_needles"):
        for u in sorted({r["features"][name] for r in rows}):
            goals[f"find_particles {name[3:]} = {u:g}"] = {r["seed"] for r in rows if r["features"][name] == u}
    chosen, open_goals = {}, dict(goals)
    while open_goals and len(chosen) < max_n:       # greedy cover: the seed that covers most open goals
        best = max((r["seed"] for r in rows if r["seed"] not in chosen),
                   key=lambda s: sum(s in g for g in open_goals.values()))
        covered = [k for k, g in open_goals.items() if best in g]
        if not covered:
            break
        chosen[best] = covered
        for k in covered:
            del open_goals[k]
    if open_goals:
        print("  not covered (max seeds reached): " + "; ".join(open_goals), flush=True)
    hard = {}
    for t in SESSION_TASKS:
        for s, why in hard_seeds(t).items():
            if s not in chosen and s not in hard:
                hard[s] = [f"{t}: {why}"]
    hard = dict(list(hard.items())[:max_hard])
    return list(chosen) + list(hard), {**chosen, **hard}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", help="a task, or 'session' for one shared set of practice seeds for all tasks")
    ap.add_argument("--first", type=int, default=1)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--port", type=int, default=7524)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from mlm3 import skills
    import runner
    t0 = time.time()
    m = skills.connect(a.port)
    rows = []
    for seed in range(a.first, a.first + a.count):
        if a.task == "session":
            params, f = {}, session_features(m, seed, skills, runner)
        else:
            params, _, _ = runner.setup(m, a.task, seed, scan=True)
            f = features(m, a.task, params, runner._start_truth(m), skills)
        rows.append({"seed": seed, "params": params, "features": f})
        print(f"  scan seed {seed:4d}: " + ", ".join(f"{k} {v:+.3g}" if isinstance(v, (int, float)) else f"{k} {v}"
                                                   for k, v in f.items()), flush=True)
    runner.reset_twin(m)
    seeds, reasons = pick_session(rows, a.max) if a.task == "session" else pick(rows, a.task, a.max)
    secs = round(time.time() - t0, 1)
    print(f"  scanned {len(rows)} seeds in {secs} s; practice seeds: {seeds}")
    for s in seeds:
        print(f"     seed {s:4d}: " + "; ".join(reasons[s]))
    Path(a.out).write_text(json.dumps({"task": a.task, "seeds": seeds, "reasons": {str(k): v for k, v in reasons.items()},
                                       "scan": rows, "seconds": secs}, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
