"""Local evaluation of a task over seeds, several browser processes in parallel. Prints one line per run."""
import sys, json, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def work(args):
    key, seeds, cfg = args
    sys.path.insert(0, "scripts")
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            r = local_run(sim, key, seed, **cfg)
            res = sim.metrics().get("residual", {})
            tp = r["truth"]["params"]; ans = r.get("answer") or {}
            rows.append(dict(seed=seed, specimen=r["specimen"], correct=bool(r.get("correct")), reason=r.get("reason"), error=r.get("error"),
                             actions=r["budget"]["actions_used"], value=ans.get("value"), truth=tp, ans=ans, tb=r.get("traceback"),
                             astig=res.get("astig"), sim_s=r.get("sim_s")))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--seeds", default="1-16"); ap.add_argument("-j", type=int, default=4)
    ap.add_argument("--cfg", default="{}"); ap.add_argument("--truth", default=None, help="params key to compare a measured value with")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    chunks = [seeds[i::a.j] for i in range(a.j) if seeds[i::a.j]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        rows = sorted(sum(ex.map(work, [(a.task, c, json.loads(a.cfg)) for c in chunks]), []), key=lambda r: r["seed"])
    for r in rows:
        extra = ""
        if a.truth and r["value"]:
            extra = f" value/truth {r['value'] / r['truth'][a.truth]:.4f}"
        e = "" if r["error"] is None else f" err {r['error']:.4g}"
        print(f"{'OK ' if r['correct'] else 'BAD'} seed {r['seed']:3d} {r['specimen']:9s} {r['reason']}{e} actions {r['actions']} sim {r['sim_s']:.1f}s astig-left {r['astig']:.3f}{extra}")
        if r["tb"]: print(r["tb"])
    ok = sum(r["correct"] for r in rows); errs = [r["error"] for r in rows if r["error"] is not None]
    print(f"{ok}/{len(rows)} accepted" + (f"; error median {np.median(errs):.4g} p90 {np.percentile(errs, 90):.4g} max {np.max(errs):.4g}" if errs else ""))
    if a.truth:
        q = [r["value"] / r["truth"][a.truth] for r in rows if r["value"]]
        print(f"value/truth mean {np.mean(q):.4f} std {np.std(q):.4f} min {np.min(q):.4f} max {np.max(q):.4f}")
