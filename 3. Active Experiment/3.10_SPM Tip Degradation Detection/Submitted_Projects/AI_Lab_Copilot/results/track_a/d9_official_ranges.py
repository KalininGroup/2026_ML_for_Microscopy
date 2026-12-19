"""Official val numbers of both models, both result cases, with 95 % ranges from resampling the 10 clean and 40 damaged scans.

    F:/Anaconda/envs/microhack/python.exe results/track_a/d9_official_ranges.py

Reads the stored val scores of d2_mixed.py (equal to the harness); writes <data>/d2/d9_official_ranges.md. The ranges show
how much 50 scans can say; they hold no refit noise (known for model_v1 only, n1_refit_ci.py). Model against model: same draws.
"""
import d2_mixed as d
from d2_mixed import n1, np

LEVELS = {"v1": {"case1": 0.971, "case2": 0.886}, "v2": {"case1": 0.937, "case2": 0.87}}  # the two settings used until 2026-12-16
METRICS = (("far", "false alarms"), ("missed", "missed"), ("premature", "premature"), ("lat_med", "delay median"), ("lat_mean", "delay mean"),
           ("f1", "macro-F1"))


def main() -> None:
    labels = n1.official("val", 1)[1]
    sets = {}
    for m, f in (("v1", "v1"), ("v2", "C")):
        with np.load(d.OUT / f"scores_final_{f}.npz") as a:
            sets[m] = {"p": a["val_p"], "final": a["val_final"], "labels": labels}
    clean = np.array([lab["degradation_class"] == 0 for lab in labels])
    i0, i1 = np.flatnonzero(clean), np.flatnonzero(~clean)
    rng, got = np.random.default_rng(0), {}
    for _ in range(n1.N_BOOT):
        pick = np.r_[rng.choice(i0, i0.size), rng.choice(i1, i1.size)]
        for m, s in sets.items():
            for c in ("case1", "case2"):
                got.setdefault((m, c), []).append(n1.numbers(s, LEVELS[m][c], pick))
    out = ["| Case | model | level | " + " | ".join(t for _, t in METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
    fmt = lambda k, x: f"{x:.3f}" if k == "f1" else f"{x:.2f}" if k == "far" else f"{x:.0f}"
    for c in ("case1", "case2"):
        for m, s in sets.items():
            point, draws = n1.numbers(s, LEVELS[m][c]), got[m, c]
            cell = lambda k: f"{fmt(k, point[k])} [" + ", ".join(fmt(k, x) for x in np.percentile([g[k] for g in draws], (2.5, 97.5))) + "]"
            out.append(f"| {c} | model_{m} | {LEVELS[m][c]} | " + " | ".join(cell(k) for k, _ in METRICS) + " |")
        diff = {k: np.array([b[k] - a[k] for a, b in zip(got["v1", c], got["v2", c])]) for k, _ in METRICS}
        out.append(f"| {c} | v2 minus v1 | | " + " | ".join("[" + ", ".join(fmt(k, x) for x in np.percentile(v, (2.5, 97.5))) + "]"
                                                        for k, v in diff.items()) + " |")
    (d.OUT / "d9_official_ranges.md").write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
