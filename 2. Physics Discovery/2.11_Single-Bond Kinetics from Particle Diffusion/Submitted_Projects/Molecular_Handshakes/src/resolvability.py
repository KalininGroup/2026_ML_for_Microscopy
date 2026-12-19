"""Per-frame resolvability: frames needed to tell n from n+1.

Telling D_n from D_{n+1} with D_n = D_anchor/(n + beta): relative difference delta = 1/(n + beta).
The mean of m squared 2D steps has relative error 1/sqrt(m), so a z-sigma decision needs
m_req = (z (n + beta))^2 frames. The mean dwell in state n is tau_n = 1/(kon (N-n) + gamma n).
A single event at n is resolvable in principle when tau_n / dt >= m_req.
Rates are condition means from results/condition_summary.csv. Writes results/resolvability.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RES = Path(__file__).resolve().parents[1] / "results"
C = pd.read_csv(RES / "condition_summary.csv").set_index("condition_id")
MP = pd.read_csv(RES / "movie_params.csv")
beta = float(MP[MP.set == "data"].beta.mean())
rows = []
for cid in ("C09", "C12", "C06", "C01"):
    r = C.loc[cid]
    N = int(r.max_multivalency)
    for n in range(1, N + 1):
        tau = 1 / (r.kon * (N - n) + r.gamma * n)
        for z in (1.0, 2.0):
            rows.append(dict(condition_id=cid, particle=r.particle, N=N, n=n, z=z, beta=beta,
                             m_req_frames=(z * (n + beta)) ** 2, dwell_s=tau, dt_s=r.dt_s,
                             resolvable=tau / r.dt_s >= (z * (n + beta)) ** 2))
out = pd.DataFrame(rows)
out.to_csv(RES / "resolvability.csv", index=False)
print(out[out.z == 2].round(2).to_string())
