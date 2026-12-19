"""Local page, ideal column: how well does the M4 dip detector separate the crack from everything else, per setting?

usage: asic_tune_crack.py SEEDS '[{"tag":..,"mag":..,"detector":..,"spot":..,"dwell":..}, ...]' ['{cfg}']
Prints, per seed and setting: the crack's score, the best other score, and the rank of the crack.
"""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from plab import PAGE, setup, frame
from semhunt.pagesim.page import PageSim
from semhunt.scope import Frame
from semhunt import physics as ph
from semhunt.solvers import _asic as A

lo, _, hi = sys.argv[1].partition("-"); seeds = range(int(lo), int(hi or lo) + 1)
sets = json.loads(sys.argv[2])
cfg = dict(flaws=["track_short", "particle"], dust=1.0, opts={"crack_w": 0.3})
cfg.update(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})
SAVE = os.environ.get("SAVE")
res = {s["tag"]: [] for s in sets}
with PageSim(PAGE) as sim:
    for seed in seeds:
        setup(sim, "track-crack", seed, hidden={"A0": [0, 0], "P0": [0, 0], "SC0": [0, 0], "G0": [0, 0], "GS0": [0, 0]}, start=False, **cfg)
        m = sim.metrics()
        tx, _, tz = m["defects"][0]["at"]
        rng = np.random.default_rng(seed)
        line = f"seed {seed:3d} w {m['truth']['crack_w']*1e6:.2f} m4w {m['truth']['m4_w']*1e6:.2f} p {m['truth']['m4_pitch']*1e6:.2f} |"
        for s in sets:
            s = dict(s); tag = s.pop("tag"); mag = s.pop("mag")
            c = dict(tilt=0.0, rot=0.0, srot=0.0, detector="etd", spot=3, dwell=3e-6, contrast=22, brightness=-4, wd=0.010)
            c.update(s)
            if "hv" not in c:
                c["hv"] = ph.charge_free_hv(0.5, c["spot"], c["dwell"], mag)
            fov = 127.0 / mag * 1000
            xc, zc = 468.0, tz + rng.uniform(-0.35, 0.35) * fov * 0.75
            c.update(stageX=-xc * 1e-6, stageY=-zc * 1e-6, mag=mag, focus=c["wd"] - (82 + 4.85) * 1e-6)
            sim.set(**c)
            img = frame(sim); img = frame(sim)
            fs = ph.field_scale(c["wd"], c["focus"])
            f = Frame(img.astype(np.float32), -xc, -zc, 127000 / mag / 1024 * fs, mag)
            if SAVE:
                np.save(f"{SAVE}/s{seed}_{tag}.npy", img)
            cands, L = A.crack_candidates(f)
            hit = [i for i, cd in enumerate(cands) if abs(cd["x"] - tx) < 0.6 and abs(cd["z"] - tz) < 0.6]
            sc_t = cands[hit[0]]["score"] if hit else 0.0
            others = [cd["score"] for i, cd in enumerate(cands) if not (hit and i == hit[0])]
            sc_o = max(others) if others else 0.0
            rank = hit[0] if hit else -1
            err = (cands[hit[0]]["x"] - tx, cands[hit[0]]["z"] - tz) if hit else (np.nan, np.nan)
            res[tag].append((sc_t, sc_o, rank))
            if os.environ.get("DEBUG") and not hit:
                near = sorted(cands, key=lambda cd: abs(cd["x"] - tx) + abs(cd["z"] - tz))[:3]
                u_t, v_t = f.uv(tx, tz)
                print("  truth", round(tx, 3), round(tz, 3), "uv", round(float(u_t), 1), round(float(v_t), 1), "lines near:",
                      [round(float(q), 1) for q in L["c"] if abs(q - u_t) < 30], "widths", [round(float(w), 1) for q, w in zip(L["c"], L["w"]) if abs(q - u_t) < 30])
                for cd in near: print("   near cand", {k: (round(cd[k], 2) if isinstance(cd[k], float) else cd[k]) for k in ("x", "z", "u", "v", "score", "k")})
                pr = A.line_profile(f.img, float(L["c"][np.argmin(np.abs(L["c"] - u_t))]), float(L["w"][np.argmin(np.abs(L["c"] - u_t))]))
                vi = int(round(float(v_t)))
                print("   profile at truth", np.round(pr[vi - 6:vi + 7]).astype(int))
                s_, k_, sg = A.gap_scores(pr, f.pix); print("   score at truth", np.round(s_[vi - 4:vi + 5], 1), "sig", round(sg))
            line += f" {tag}: {sc_t:5.1f}/{sc_o:5.1f} r{rank} n{len(L["c"])} e({err[0]:+.2f},{err[1]:+.2f}) |"
        print(line, flush=True)
for tag, r in res.items():
    r = np.array(r)
    print(f"{tag}: crack score min {r[:,0].min():.1f} median {np.median(r[:,0]):.1f}; best other max {r[:,1].max():.1f} median {np.median(r[:,1]):.1f}; rank0 {np.mean(r[:,2]==0)*100:.0f}%")
