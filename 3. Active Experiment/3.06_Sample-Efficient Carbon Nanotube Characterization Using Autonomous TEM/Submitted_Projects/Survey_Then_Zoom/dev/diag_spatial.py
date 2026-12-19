# DEV ONLY: uses ground truth for development, never used by the agent
# Development script; excluded from the agent execution path.
"""DEV ONLY: are diameters spatially correlated (clumps)? W1 of all strands in a big area vs strands in small boxes."""
import pathlib, sys, tomllib, numpy as np, temtwin
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from oracle import truth_q, w1
ROOT = pathlib.Path(__file__).resolve().parents[2]
rng = np.random.default_rng(0)
for s in sys.argv[1:]:
    text = (ROOT / f"tem_cnt_data/train/{s}.toml").read_text(); tq = truth_q(text)
    scope, truth = temtwin.open(tomllib.loads(text)["name"], samples=[text], n=512)
    R = 60e-6; st = {}
    for t in truth.tubes(-R, -R, R, R): st.setdefault(t["strand"], (t["outer"]*1e9, t["a"][0], t["a"][1]))
    v = np.array(list(st.values())); d, x, y = v[:, 0], v[:, 1], v[:, 2]
    line = f"{s}: {len(d)} strands in 120um box: W1(all)={w1(d, tq):.3f}"
    for box in (2e-6, 8e-6, 30e-6):
        ws, ns = [], []
        for _ in range(40):
            cx, cy = rng.uniform(-R+box, R-box, 2); m = (abs(x-cx) < box/2) & (abs(y-cy) < box/2)
            if m.sum() >= 5: ws.append(w1(d[m], tq)); ns.append(m.sum())
            # same-size random subset from the whole area, for comparison
        if ws:
            rnd = [w1(rng.choice(d, int(n), replace=False), tq) for n in ns]
            line += f" | box {box*1e6:.0f}um: n~{np.median(ns):.0f} W1 local {np.mean(ws):.3f} vs random-same-n {np.mean(rnd):.3f}"
    print(line, flush=True)
