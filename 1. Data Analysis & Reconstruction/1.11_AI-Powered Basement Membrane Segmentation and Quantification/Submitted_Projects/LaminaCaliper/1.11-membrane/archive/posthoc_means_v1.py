"""Post hoc (after results were seen), descriptive: autocorrelation at long lags on expert and
random lines, and the harmonic mean without readings below 20 nm. Changes no gate."""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import means_and_modes_v1 as M
import nm_check_v1 as S

LAGS = (1, 4, 10, 20, 40)                     # x 25 nm
DRAWS = range(5)


def acf(d):
    a = d[d.used]
    m, v = a.sep.mean(), a.sep.var(ddof=0)
    grids = [np.where(p.used, p.sep - m, np.nan) for _, p in d.groupby("piece")]
    out = []
    for k in LAGS:
        prod = np.concatenate([g[k:] * g[:-k] for g in grids if len(g) > k])
        out.append(float(np.nanmean(prod) / v))
    return out


if __name__ == "__main__":
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "start posthoc_means_v1", sys.argv[1:], "seed", M.SEED)
    rows = []
    with Pool(S.WORKERS) as pool:
        for n in S.TRAIN:
            px = S.image(n)[2]
            lines = S.expert_lines(n)
            d = M.positions(n, lines)
            x = d.sep[d.used].to_numpy()
            rnd = [acf(r) for _, r in pool.map(M.random_draw, [(n, k, S.hand_like(lines, px)) for k in DRAWS])]
            for src, vals in (("expert", acf(d)), ("random (mean of 5)", np.mean(rnd, axis=0))):
                rows.append(dict(image=f"TEM {n}", line=src,
                                 **{f"r_{25 * k}nm": v for k, v in zip(LAGS, vals)},
                                 harmonic=M.three_means(x)["harmonic"] if src == "expert" else np.nan,
                                 harmonic_without_below_20nm=M.three_means(x[x >= 20])["harmonic"]
                                 if src == "expert" else np.nan,
                                 n_below_20nm=int((x < 20).sum()) if src == "expert" else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(M.OUT / "posthoc_autocorrelation_harmonic.csv", index=False, float_format="%.3f")
    print(T.round(2).to_string(index=False))
    for g, ns in M.GROUPS.items():
        v = np.concatenate([M.positions(n, S.expert_lines(n)).query("used").sep for n in ns])
        print(g, "group harmonic", round(M.three_means(v)["harmonic"], 1),
              "without < 20 nm", round(M.three_means(v[v >= 20])["harmonic"], 1))
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "end; file:", M.OUT / "posthoc_autocorrelation_harmonic.csv")
