"""peval.py plus the solver's own numbers (crack width / particle diameter, scores) next to the truth."""
import sys, json, argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

EXTRA = ("w", "w_zoom", "len", "score", "d", "d_half", "survey_score", "tiles", "how")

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
            tp = r["truth"]["params"]
            rows.append(dict(seed=seed, correct=bool(r.get("correct")), reason=r.get("reason"), error=r.get("error"),
                             actions=r["budget"]["actions_used"], images=r["budget"].get("images"), sim_s=r.get("sim_s"), astig=res.get("astig"),
                             tb=r.get("traceback"), extra={k: r.get(k) for k in EXTRA if r.get(k) is not None},
                             cands=r.get("cands"), checks=r.get("checks"), target=r["truth"]["defects"][0]["at"], ans=r.get("answer"), raw=r.get("raw"),
                             truth={k: tp.get(k) for k in ("crack_w", "gap_particle_d", "electrode_gap", "device_t", "backside")}))
    return rows

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--seeds", default="1-16"); ap.add_argument("-j", type=int, default=2)
    ap.add_argument("--cfg", default="{}")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    chunks = [seeds[i::a.j] for i in range(a.j) if seeds[i::a.j]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        rows = sorted(sum(ex.map(work, [(a.task, c, json.loads(a.cfg)) for c in chunks]), []), key=lambda r: r["seed"])
    for r in rows:
        e = "" if r["error"] is None else f" err {r['error'] * 1e6:.3f}um"
        if r.get("ans") and "x" in r["ans"]:
            e += f" (dx {r['ans']['x'] - r['target'][0]:+.3f} dz {r['ans']['z'] - r['target'][2]:+.3f})"
        if r.get("raw"):
            e += f" raw (dx {r['raw'][0] - r['target'][0]:+.3f} dz {r['raw'][1] - r['target'][2]:+.3f})"
        ex = " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in r["extra"].items())
        tr = " ".join(f"{k}={v * 1e6 if isinstance(v, float) and v < 1e-3 else v:.3g}" for k, v in r["truth"].items() if v is not None)
        print(f"{'OK ' if r['correct'] else 'BAD'} seed {r['seed']:3d} {r['reason']}{e} actions {r['actions']} sim {r['sim_s']:.1f}s astig-left {r['astig']:.3f} | {ex} | truth {tr}")
        if r["tb"]: print(r["tb"])
        if r.get("cands"):
            tx, tz = r["target"][0], r["target"][2]
            lab = [f"{'T' if np.hypot(c[0] - tx, c[1] - tz) < 1.0 else 'x'}{c[2]:.1f}" for c in r["cands"]]
            chk = [f"{'T' if np.hypot(c['x'] - tx, c['z'] - tz) < 1.0 else 'x'}{None if c['p'] is None else round(c['p']['score'], 1)}" for c in (r.get("checks") or [])]
            print(f"      survey {' '.join(lab)} | checks {' '.join(chk)}")
    ok = sum(r["correct"] for r in rows); errs = [r["error"] * 1e6 for r in rows if r["error"] is not None]
    print(f"{ok}/{len(rows)} accepted" + (f"; error um median {np.median(errs):.4f} p90 {np.percentile(errs, 90):.4f} max {np.max(errs):.4f}" if errs else ""))
    dd = np.array([(r["ans"]["x"] - r["target"][0], r["ans"]["z"] - r["target"][2]) for r in rows if r.get("ans") and "x" in r["ans"]])
    rr = np.array([np.hypot(r["raw"][0] - r["target"][0], r["raw"][1] - r["target"][2]) for r in rows if r.get("raw")])
    if len(rr): print(f"raw (uncorrected) error um: median {np.median(rr):.4f} p90 {np.percentile(rr, 90):.4f} max {rr.max():.4f}")
    if len(dd): print(f"signed error um: mean dx {dd[:, 0].mean():+.4f} dz {dd[:, 1].mean():+.4f}; sd dx {dd[:, 0].std():.4f} dz {dd[:, 1].std():.4f}")
    sims = [r["sim_s"] for r in rows]; acts = [r["actions"] for r in rows]
    print(f"actions median {np.median(acts):.0f} max {max(acts)}; sim s median {np.median(sims):.1f} max {max(sims):.1f}")
