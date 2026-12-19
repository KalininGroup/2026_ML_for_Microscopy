"""Development only: second track (option B) on many fields of particle specimens; which particles carry the error?"""
import os, sys, time, numpy as np
from mlm3 import hrtem as h, hrtem_desc as hd
import hkframe as H, hkgen as G
G.TEXTURE = "procedural"; S = sys.argv[1].split(","); seeds = range(int(sys.argv[2]), int(sys.argv[3])); jobs = [(s, q) for s in S for q in seeds]
for s, q in jobs[int(os.environ["SLURM_ARRAY_TASK_ID"])::int(os.environ["SLURM_ARRAY_TASK_COUNT"])]:
    for k, (_, x, y, nq) in enumerate(h.test_set(q, [s], 2)):
        try: pr = h.make_pair(s, x, y, seed=nq)
        except MemoryError as ex: print("RESULT", s, q, k, "reference fails:", ex, flush=True); continue
        m = pr["input_meta"]; T = pr["target"]; h._tems.clear(); d = H.description(s, x, y, m["defocus_nm"], 1024, m["target_px_nm"]); p = H.generate_frame(d); r = h.score_case(p, pr); kk, f = h.frc(p, T); e = p - T; px = m["target_px_nm"]; L = []
        for o in d["objects"].get("particles") or []:
            j, i = int(511.5 + (o["x_nm"] - x) / px), int(511.5 - (o["y_nm"] - y) / px); w = max(6, int(0.35 * min(o["equivalent_diameter_nm"], 40) / px)); sl = (slice(max(0, i - w), max(0, i + w)), slice(max(0, j - w), max(0, j + w)))
            if e[sl].size > 30: L.append((float(np.sqrt((e[sl] ** 2).mean())), "%s %s %s mean err %+.3f rms %.3f (T mean %.2f std %.2f) uvw %s" % (o["material"], o["shape"], {a: round(b, 1) for a, b in o["size_nm"].items()}, e[sl].mean(), np.sqrt((e[sl] ** 2).mean()), T[sl].mean(), T[sl].std(), np.round(o.get("beam_direction_uvw", []), 2))))
        print("RESULT %-20s %d %d score %+.2f k %.2f rms %.4f rings %s | %s" % (s, q, k, r["improvement"], r["k_solution"], e.std(), f[:4].round(2), " ; ".join(b for _, b in sorted(L, reverse=True)[:2])), flush=True)
