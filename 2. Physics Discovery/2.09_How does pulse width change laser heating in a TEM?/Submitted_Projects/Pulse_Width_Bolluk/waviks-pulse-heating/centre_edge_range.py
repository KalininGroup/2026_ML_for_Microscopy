"""Range of the hole-centre minus hole-edge drop on MoSe2 (stretch goal) over the 200 Monte Carlo draws.

    python centre_edge_range.py      # a few seconds; writes outputs/centre_edge_range.csv
The drop is steady within about 80 ns and scales as absorbed flux / film conductance. It is the same for every pulse
longer than that, and the same for both explanations of the calibration gap. Absolute scale: the 2-D model (45.7 K).
"""
import numpy as np
import pandas as pd

import heatmodel as hm
import hybrid as hy


def drop(p, eta):
    k = p["k_MoSe2"] * hm.LAYERS["MoSe2"]["t"] + hy.K_PREC_AM * hm.LAYERS["aWSex"]["t"]
    return eta * (p["A_MoSe2"] + p["A_prec"]) / k


def main(n=200, seed=7):
    d = pd.read_csv(hy.OUT / "hybrid_draws.csv"); d = d[(d.version == "base") & d.case.str.startswith("CW")].set_index("draw")
    ref = pd.read_csv(hy.OUT / "prof2d_checks.csv").iloc[0]["centre_minus_edge_x_at_0.0003s_K"]
    rng = np.random.default_rng(seed); v = []
    for i in range(n + 1):                                      # same random sequence as hybrid.main
        p = hy.draw(None if i == 0 else rng)
        if i:
            rng.uniform(size=3)
        v.append(drop(p, d.eta[i]))
    v = np.array(v) / v[0] * ref
    r = dict(centre_minus_edge_K=v[0], p05=np.percentile(v[1:], 5), p95=np.percentile(v[1:], 95))
    pd.DataFrame([r]).to_csv(hy.OUT / "centre_edge_range.csv", index=False); print(r)


if __name__ == "__main__":
    main()
