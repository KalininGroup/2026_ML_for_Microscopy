"""Local evaluation of the asic solvers with decoys built from challenge primitives (the server's way of adding
objects that the page's specimen builder does not make, e.g. the brief's "surface scratch").

usage: asic_eval.py TASK --seeds A-B -j 2 --cfg '{...}' --decoys KIND[,KIND...]
Decoy kinds (each placed at random, per seed):
  scratch      dark thin box (0.2..0.6 um wide, 5..40 um long, any angle) lying on the M4 lines in the crack's range
  scratch_x    the same, perpendicular to the lines (crosses several lines like a row of breaks)
  scratch_hit  a perpendicular scratch across the target's line, 3..20 um from the break
  scratch_b    bright thin box (metal) on the M4 lines
  scratch_z    dark box along one M4 line (parallel), 3..15 um long
  scratch_1    short dark box over one line only (line width + 0.4 um), the hard case
  ball_m4      a 1.2..2.2 um metal ball on the M4 band near the crack range
  ball_m2      a 1.2..2.2 um metal ball on the M2 band beside the short's region
  ball_m3far   a 1.2..2.2 um metal ball on a single M3 line far from the short's region (z -150..100)
  short_moved  (track-short) no flaw: the target is a primitive ball across two M3 lines far from the generator's region
"""
import sys, os, json, argparse, math
from concurrent.futures import ProcessPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))

SAVE_ROOT = "scratch/asic/runs"
DARK, BRIGHT = (0.25, [0.4, 0.46, 0.7]), (0.84, [0.84, 0.86, 0.9])


def box(c, s, ry, mz):
    return {"type": "box", "c": [float(q) for q in c], "s": [float(q) for q in s], "ry": float(ry), "matz": mz[0], "color": mz[1]}


def decoys(kinds, m, rng):
    tx, ty, tz = m["defects"][0]["at"]
    tp = m["truth"]
    w4, p4 = tp["m4_w"] * 1e6, tp["m4_pitch"] * 1e6
    out = []
    for i, k in enumerate(kinds):
        prims = []
        if k.startswith("scratch"):
            y = 4.85 + 0.03
            zc = rng.uniform(-150, 50)
            xc = rng.uniform(452, 484)
            if k == "scratch":
                prims.append(box((xc, y, zc), (rng.uniform(5, 40), 0.06, rng.uniform(0.2, 0.6)), rng.uniform(0, math.pi), DARK))
            elif k == "scratch_x":
                prims.append(box((xc, y, zc), (rng.uniform(5, 40), 0.06, rng.uniform(0.2, 0.6)), rng.uniform(-0.3, 0.3), DARK))
            elif k == "scratch_hit":
                dz = rng.choice([-1, 1]) * rng.uniform(3, 20)
                prims.append(box((tx, y, tz + dz), (rng.uniform(4, 20), 0.06, rng.uniform(0.2, 0.6)), rng.uniform(-0.3, 0.3), DARK))
            elif k == "scratch_b":
                prims.append(box((xc, y, zc), (rng.uniform(5, 40), 0.06, rng.uniform(0.2, 0.6)), rng.uniform(0, math.pi), BRIGHT))
            elif k == "scratch_z":
                n = int(round((xc - 446) / p4 - 0.5)); xl = 446 + (n + 0.5) * p4
                prims.append(box((xl, y, zc), (0.5 * w4, 0.06, rng.uniform(3, 15)), 0.0, DARK))
            elif k == "scratch_1":
                n = int(round((xc - 446) / p4 - 0.5)); xl = 446 + (n + 0.5) * p4
                prims.append(box((xl, y, zc), (w4 + 0.4, 0.06, rng.uniform(0.3, 0.6)), 0.0, DARK))
        elif k.startswith("ball"):
            d = rng.uniform(1.2, 2.2)
            if k == "ball_m4":
                xc, zc, yb = rng.uniform(450, 486), rng.uniform(-150, 50), 4.85
            elif k == "ball_m2":
                xc, zc, yb = rng.uniform(352, 392), rng.uniform(-245, -220), 1.96
            else:
                xc, zc, yb = rng.uniform(404, 436), rng.uniform(-150, 100), 3.25
            prims.append({"type": "sphere", "c": [xc, yb + 0.3 * d, zc], "s": [d, d, d], "ry": 0.0, "matz": 0.92, "color": [0.9, 0.9, 0.9]})
        if prims:
            out.append({"id": f"decoy{i}", "at": prims[0]["c"], "size": 1.0, "skip": [], "prims": prims})
    return out


def work(args):
    key, seeds, cfg, kinds, save = args
    from plab import PAGE
    from semhunt.pagesim.page import PageSim
    from semhunt.harness import local_run
    orig = PageSim.configure
    state = {}

    def configure(self, c):
        r = orig(self, c)
        if kinds:
            m = self.metrics()
            rng = np.random.default_rng(state["seed"] * 31 + 7)
            extra = decoys([k for k in kinds if k != "short_moved"], m, rng)
            state["decoys"] = extra
            c2 = dict(c); c2["defects"] = list(c["defects"]) + extra
            if "short_moved" in kinds:      # the short is a primitive ball elsewhere on the M3 band (no flaw)
                p3 = m["truth"]["m3_pitch"] * 1e6
                d = float(rng.uniform(1.2, 2.2)); i = int(rng.integers(40, 300))
                z = -249 + (i + 1) * p3
                z = z if z < 140 else -249 + 60 * p3
                x = float(rng.uniform(404, 436)); y = 3.25 + 0.3 * d
                tgt = dict(c["defects"][0]); tgt.update(anchor=None, at=[x, y, z], prims=[
                    {"type": "sphere", "c": [x, y, z], "s": [d, d, d], "ry": 0.0, "matz": 0.92, "color": [0.9, 0.9, 0.9]}])
                c2["defects"] = [tgt] + extra
                c2["flaws"] = [f for f in c["flaws"] if f != "track_short"]
            r = orig(self, c2)
        return r
    PageSim.configure = configure
    rows = []
    with PageSim(PAGE) as sim:
        for seed in seeds:
            state["seed"] = seed
            r = local_run(sim, key, seed, root=(SAVE_ROOT if save else None), **cfg)
            rows.append(dict(seed=seed, correct=bool(r.get("correct")), reason=r.get("reason"), error=r.get("error"),
                             actions=r["budget"]["actions_used"], images=r["budget"]["images"], sim_s=r.get("sim_s"), tb=r.get("traceback"),
                             ans=r.get("answer"), truth=r["truth"]["defects"][0]["at"],
                             decoys=[d["prims"][0]["c"][:1] + d["prims"][0]["c"][2:] for d in state.get("decoys", [])]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("--seeds", default="1-16"); ap.add_argument("-j", type=int, default=2)
    ap.add_argument("--cfg", default="{}"); ap.add_argument("--decoys", default=""); ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    lo, _, hi = a.seeds.partition("-"); seeds = list(range(int(lo), int(hi or lo) + 1))
    kinds = [k for k in a.decoys.split(",") if k]
    chunks = [seeds[i::a.j] for i in range(a.j) if seeds[i::a.j]]
    with ProcessPoolExecutor(len(chunks)) as ex:
        rows = sorted(sum(ex.map(work, [(a.task, c, json.loads(a.cfg), kinds, a.save) for c in chunks]), []), key=lambda r: r["seed"])
    for r in rows:
        e = "" if r["error"] is None else f" err {r['error'] * 1e6:.4f} um"
        extra = "" if r["correct"] else f" ans {r['ans']} truth {np.round(r['truth'], 2).tolist()} decoys {np.round(r['decoys'], 2).tolist()}"
        print(f"{'OK ' if r['correct'] else 'BAD'} seed {r['seed']:3d} {r['reason']}{e} actions {r['actions']} images {r['images']} sim {r['sim_s']:.1f}s{extra}")
        if r["tb"]: print(r["tb"])
    ok = sum(r["correct"] for r in rows); errs = np.array([r["error"] for r in rows if r["error"] is not None]) * 1e6
    acts = [r["actions"] for r in rows]; ims = [r["images"] for r in rows]
    print(f"{ok}/{len(rows)} accepted" + (f"; error um median {np.median(errs):.4f} p90 {np.percentile(errs, 90):.4f} max {np.max(errs):.4f}" if len(errs) else "")
          + f"; actions {min(acts)}-{max(acts)}; images {min(ims)}-{max(ims)}")
