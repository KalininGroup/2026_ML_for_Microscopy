import sys, time, json, numpy as np
from envsem import *
from mlm3.sem import open_session, grab
from mlm3.sem.score import score_s2, S2_TASKS
from s2_tool import S2Tool
def dof_um(twin, ap, target_nm, zmax=1e-3):   # column model, as in the example notebook (a property of the column, not of the specimen)
    total = 0.0
    for sgn in (1, -1):
        lo, hi = 0.0, zmax
        d = lambda z: twin.TwinColumn({"aperture": ap, "defocus_nm": sgn * z * 1e9})["d50_nm"]
        if d(hi) <= target_nm: total += hi; continue
        for _ in range(18):
            mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if d(mid) <= target_nm else (lo, mid)
        total += lo
    return total * 1e6
def run(task, seed, verbose=False, **kw):
    s = open_session(task, seed, prefer="harness"); tw = s.twin; T = S2_TASKS[task]
    dof = dof_um(tw, 0, T["target_nm"])
    tool = S2Tool(tw, T, dof, log=(print if verbose else (lambda *a: None)), **kw)
    WD0 = tw.Get("AP_WD", 0)[1]
    r = tool.run_tin(WD0) if T["specimen"] == "tin_balls" else tool.run_paper(WD0)
    sc = score_s2(s, r["height_um"], r["focus_wd_m"] * 1e3); sc["frames"] = r["n_frames"]; sc["dof_um"] = dof
    return sc
if __name__ == "__main__":
    tasks = sys.argv[1].split(","); seeds = [int(x) for x in sys.argv[2].split(",")]
    out = []
    for t in tasks:
        for sd in seeds:
            t0 = time.time(); r = run(t, sd, verbose="-v" in sys.argv); out.append(r)
            print(t, sd, "score %.3f  in-focus %.3f  rms %.0f nm  t %.1f s  frames %d  (wall %.0f s)" % (r["score"], r["in_focus_fraction"], r["height_rms_nm"], r["time_s"], r["frames"], time.time() - t0), flush=True)
    print("MEAN", np.mean([r["score"] for r in out]))
