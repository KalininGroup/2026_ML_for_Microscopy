"""Is the 3.38 vs 5.51 nm gap in SEPARATION (rule b) real or a method effect?
Compare the groups after making them alike in mask width and local noise:
  (1) simple restriction to the range both groups share
  (2) stratified matching: strata of mask width (10 nm) x noise (1 grey level);
      keep strata present in both groups; weight each group's profiles so both
      have the same stratum distribution; weighted median + bootstrap CI.
Done for rule (b) and, for comparison, rule (a) (same Gaussian-fit method).
"""
import numpy as np
import pandas as pd

from profile_check import OUT

rng = np.random.default_rng(0)


def wmedian(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


def boot(x, w, n=2000):
    v = [wmedian(x[i], w[i]) for i in (rng.integers(0, len(x), len(x)) for _ in range(n))]
    return np.percentile(v, [2.5, 97.5])


def analyse(fn, label):
    d = pd.read_csv(OUT / fn)
    d = d[d.image.str.startswith("TEM") & d.readable]
    d["grp"] = d.px.round(2).astype(str)
    d = d[d.grp.isin(["3.38", "5.51"])].copy()
    print(f"\n=== {label} ===")
    print(f"{'selection':38s} | {'3.38 nm: n  median [95% CI]':>30s} | {'5.51 nm: n  median [95% CI]':>30s} | gap")

    def show(name, a, b, wa=None, wb=None):
        wa = np.ones(len(a)) if wa is None else wa
        wb = np.ones(len(b)) if wb is None else wb
        ma, mb = wmedian(a.sep.values, wa), wmedian(b.sep.values, wb)
        ca, cb = boot(a.sep.values, wa), boot(b.sep.values, wb)
        print(f"{name:38s} | {len(a):5d} {ma:6.1f} [{ca[0]:5.1f}-{ca[1]:5.1f}]     | "
              f"{len(b):5d} {mb:6.1f} [{cb[0]:5.1f}-{cb[1]:5.1f}]     | {mb-ma:+5.1f}")

    A, B = d[d.grp == "3.38"], d[d.grp == "5.51"]
    print(f"  mask width median: 3.38 {A.mask_width_nm.median():.0f} nm, 5.51 {B.mask_width_nm.median():.0f} nm;"
          f"  noise median: 3.38 {A.sigma.median():.1f}, 5.51 {B.sigma.median():.1f}")
    show("all readable", A, B)
    lo_w = max(A.mask_width_nm.quantile(.1), B.mask_width_nm.quantile(.1))
    hi_w = min(A.mask_width_nm.quantile(.9), B.mask_width_nm.quantile(.9))
    lo_s = max(A.sigma.quantile(.1), B.sigma.quantile(.1))
    hi_s = min(A.sigma.quantile(.9), B.sigma.quantile(.9))
    keep = lambda x: x[(x.mask_width_nm.between(lo_w, hi_w)) & (x.sigma.between(lo_s, hi_s))]
    show(f"shared range: width {lo_w:.0f}-{hi_w:.0f}, noise {lo_s:.1f}-{hi_s:.1f}", keep(A), keep(B))

    d["sw"] = (d.mask_width_nm // 10).astype(int)
    d["ss"] = (d.sigma // 1).astype(int)
    d["stratum"] = d.sw.astype(str) + "_" + d.ss.astype(str)
    cnt = d.groupby(["stratum", "grp"]).size().unstack(fill_value=0)
    common = cnt[(cnt["3.38"] > 0) & (cnt["5.51"] > 0)]
    target = common.sum(1) / common.sum(1).sum()
    m = d[d.stratum.isin(common.index)].copy()
    m["w"] = [target[s] / common.loc[s, g] for s, g in zip(m.stratum, m.grp)]
    show(f"matched strata ({len(common)} strata)", m[m.grp == "3.38"], m[m.grp == "5.51"],
         m[m.grp == "3.38"].w.values, m[m.grp == "5.51"].w.values)

    print("  per image (all readable): " + ", ".join(
        f"{k} {g.sep.median():.0f}" for k, g in d.groupby("image")))


def main():
    analyse("separation_ruleb.csv", "rule (b)")
    analyse("separation_rulea_v2.csv", "rule (a), same Gaussian-fit method")


if __name__ == "__main__":
    main()
