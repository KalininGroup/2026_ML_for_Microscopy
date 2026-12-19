"""Local dress rehearsal: every task that has a solver, over seeds, under a hard configuration.

Prints pass rate, error and the expected score per task, 1000 * q * exp(-t / 900) with q = 1 - 0.5 * error / tolerance
and t estimated as 0.2 s per API call plus the solver's own computing time (the server's clock runs while the client
computes; only the server's wait for its engine page is taken off). A failed run scores 0. The own time is honest only
on a quiet machine: use -j 1 for it.

    python scripts/scoreboard.py --seeds 101-116 -j 4
"""
import argparse, importlib, json, math, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ALL_FLAWS = ["particle", "pad_crack", "gap_particle", "track_crack", "track_short"]
HARD = {"dust": 1.0, "astig": [0.2, 0.7]}
CALL_S = 0.2        # measured on the server with frames from the stream: 1.8-2.8 s counted over 10 calls and 2 frames
                    # (particle-find), 3.7-5.6 s over 16 calls and 5 frames (particle-size); a frame itself costs nothing


def work(args):
    key, seeds, cfg = args
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    from semhunt.tasks import ALL as TASKS, METROLOGY
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            t0 = time.time()
            try:
                r = local_run(sim, key, seed, **cfg)
            except Exception as e:                       # a page time-out on a loaded machine must not end the board
                rows.append({"task": key, "seed": seed, "ok": False, "reason": f"harness: {type(e).__name__}: {str(e)[:80]}", "error": None,
                             "rel": None, "signed": None, "calls": 0, "actions": 0, "frames": 0, "sim_s": 0.0, "own_s": 0.0, "score": 0.0, "client_s": 0.0})
                continue
            b = r["budget"]
            calls = b["actions_used"] + b.get("waits", 0) + b.get("images", 0) + b.get("reads", 0)
            own = max(b.get("wall_s", 0.0) - b.get("call_wall_s", 0.0), 0.0)        # the solver's own computing time
            tol = TASKS[key].tolerance
            err = r.get("error")
            ok = bool(r.get("correct"))
            q = max(0.5, 1 - 0.5 * err / tol) if (ok and err is not None) else 0.0
            v = r.get("verdict") or {}
            sent, true = (r.get("value") if r.get("value") is not None else (r.get("answer") or {}).get("value")), (v.get("truth") or {}).get("value")
            signed = (sent / true) if isinstance(sent, (int, float)) and isinstance(true, (int, float)) and true else None
            if signed is not None:                      # some solvers return their value in um, the truth is in m
                signed = (signed / 1e6 if 1e5 < signed < 1e7 else signed) - 1.0
            rows.append({"task": key, "seed": seed, "ok": ok, "reason": r.get("reason"), "error": err, "rel": None if err is None else err / tol, "signed": signed, "fit_blur": (r.get("fit") or {}).get("blur"),
                         "calls": calls, "actions": b["actions_used"], "frames": b.get("images", 0), "sim_s": b["sim_s"],
                         "own_s": own,
                         "score": 1000 * q * math.exp(-(CALL_S * (calls - b.get("images", 0)) + own) / (500 if key in METROLOGY else 900)) if ok else 0.0, "client_s": round(time.time() - t0, 1)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="101-108"); ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--tasks", default=""); ap.add_argument("--cfg", default="")
    a = ap.parse_args()
    from semhunt.harness import SOLVERS
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    from semhunt.tasks import TASKS as NINE
    tasks = [t for t in (a.tasks.split(",") if a.tasks else NINE)]
    have = []
    for t in tasks:
        try:
            importlib.import_module("semhunt.solvers." + SOLVERS[t]); have.append(t)
        except ImportError:
            print(f"{t:15s} no solver yet")
    cfg = json.loads(a.cfg) if a.cfg else HARD
    jobs = [(t, seeds[i::a.j], cfg) for t in have for i in range(a.j) if seeds[i::a.j]]
    with ProcessPoolExecutor(a.j) as ex:
        rows = sum(ex.map(work, jobs), [])
    total = 0.0
    print(f"{'task':15s} {'pass':>7s} {'err/tol med':>11s} {'p90':>6s} {'max':>6s} {'calls':>6s} {'frames':>6s} {'own s':>6s} {'score':>7s}")
    for t in have:
        rs = [r for r in rows if r["task"] == t]
        rel = [r["rel"] for r in rs if r["ok"] and r["rel"] is not None]
        sc = float(np.mean([r["score"] for r in rs])); total += sc
        f = lambda v: f"{v:6.3f}" if rel else "   -  "
        print(f"{t:15s} {sum(r['ok'] for r in rs):3d}/{len(rs):<3d} {f(np.median(rel) if rel else 0):>11s} {f(np.percentile(rel, 90) if rel else 0)} {f(np.max(rel) if rel else 0)}"
              f" {np.mean([r['calls'] for r in rs]):6.1f} {np.mean([r['frames'] for r in rs]):6.1f} {np.mean([r['own_s'] for r in rs]):6.2f} {sc:7.1f}")
        for r in rs:
            if not r["ok"]:
                print(f"      seed {r['seed']}: {r['reason']}")
    for t in have:                       # a measurement whose errors all point one way has something left to calibrate
        sg = [r["signed"] for r in rows if r["task"] == t and r["ok"] and r.get("signed") is not None]
        if len(sg) >= 8:
            print(f"   {t:22s} signed error: mean {100 * np.mean(sg):+.3f} %, sd {100 * np.std(sg):.3f} %, {sum(v > 0 for v in sg)} of {len(sg)} high")
    print(f"expected total over {len(have)} tasks: {total:.0f} of {1000 * len(have)}")
    out = Path("runs") / f"scoreboard-{time.strftime('%Y%m%d-%H%M%S')}.json"; out.parent.mkdir(exist_ok=True)
    json.dump({"cfg": cfg, "seeds": a.seeds, "rows": rows}, open(out, "w")); print(out)
