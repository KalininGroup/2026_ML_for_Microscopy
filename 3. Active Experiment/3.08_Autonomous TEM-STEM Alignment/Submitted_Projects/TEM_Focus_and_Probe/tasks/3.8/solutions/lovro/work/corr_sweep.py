"""Sweep corrector settings using the submission's own class, with reveal() ground truth (dev seeds only)."""
import sys, json, numpy as np
sys.path.insert(0, "../TEM-view-hackathon-2026/kit"); sys.path.insert(0, "../solution")
import temview_kit as tk
import submission as S
CFGS = {
  "v1":        dict(),
  "3img":      dict(PERTS=((0, 1), (1, 1), (2, 1))),
  "2img":      dict(PERTS=((0, 1), (1, 1))),
  "3img_s1":   dict(PERTS=((0, 1), (1, 1), (2, 1)), STOP_N=1, STOP_E=0.5),
  "3img_st1":  dict(PERTS=((0, 1), (1, 1), (2, 1)), STAGE1=1),
  "stop1":     dict(STOP_N=1, STOP_E=0.7),
  "c1pair_stop1": dict(PERTS=((0, 1), (0, -1), (1, 1)), STOP_N=1, STOP_E=0.7),
  "stop1_st1": dict(STOP_N=1, STOP_E=0.7, STAGE1=1),
  "3img_D1k":  dict(PERTS=((0, 1), (1, 1), (2, 1)), D_SYM=1000.0),
}
names = sys.argv[1].split(",") ; seeds = range(int(sys.argv[2]), int(sys.argv[3]))
m = tk.connect()
for name in names:
    for k, v in CFGS[name].items(): pass
    sc, used = [], []
    for seed in seeds:
        m.set(kV=200); info = m.challenge("corrector-ronch", seed=seed)
        tem = tk.Sealed(m, budget=150, knob_cs_um=0.0)
        c = S._Corrector(tem, {"id": "corrector-ronch", "target": info["target"], "budget": 150})
        for k, v in CFGS[name].items(): setattr(c, k, v)
        c.run()
        r = m.score(); sc.append(r["score"]); used.append(tem.used); m.end_challenge()
    print(f"{name:10s} mean {np.mean(sc):6.2f} min {min(sc):3d} used mean {np.mean(used):5.1f} max {max(used)}  scores {sc}", flush=True)
