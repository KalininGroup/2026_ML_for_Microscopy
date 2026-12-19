"""Run the full calibration / held-out test study. Author: Hammam Abu Saleh."""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from multiprocessing import Pool
from trustfield import *

LV = (1, 2, 4, 8, 16)
def run(args): return evaluate_scene(make_scene(*args), LV)

def calibrate(cal):
    """Conformal-style quantile per n, scene-level safety factor and drift threshold."""
    q = {n: float(np.quantile(np.concatenate([r["n"][n]["ratio"] for r in cal]), .9)) for n in LV}
    k = {n: float(np.quantile([r["n"][n]["rmse"] / r["n"][n]["pred"] for r in cal
                              if r["fault"] not in ("phase_jump", "stale_reference")], .95)) for n in LV}
    tau = {n: float(np.quantile([r["n"][n]["chi"] for r in cal
                                if r["fault"] not in ("phase_jump",)], .99)) for n in LV[1:]}
    return q, k, tau

def policy(r, k, tau):
    """ACCEPT / acquire more / FLAG. Uses only observable quantities."""
    for n in LV[1:]:                       # start at 2 pairs so drift is testable
        m = r["n"][n]; bound = k[n] * m["pred"]
        if m["chi"] > tau[n]: return "flag", n
        if bound <= TOL: return "accept", n
        if bound * np.sqrt(n / NMAX) > TOL: return "flag", n   # even NMAX would not be enough
    return "flag", NMAX

def summarise(res, dec):
    acc = [(r, n) for r, (a, n) in zip(res, dec) if a == "accept"]
    bad = sum(r["n"][n]["rmse"] > TOL for r, n in acc)
    good_all = sum(r["n"][16]["rmse"] <= TOL for r in res)
    return dict(coverage=len(acc) / len(res), wrong=bad / len(res),
                risk=bad / max(len(acc), 1), frames=2 * float(np.mean([n for _, n in dec])),
                rmse=float(np.mean([r["n"][n]["rmse"] for r, n in acc])) if acc else None,
                grad=float(np.mean([r["n"][n]["grad"] for r, n in acc])) if acc else None,
                recall=sum(r["n"][n]["rmse"] <= TOL for r, n in acc) / max(good_all, 1))

def main():
    with Pool() as p:
        cal = p.map(run, [(s,) for s in range(1000, 1300)])
        test = p.map(run, [(s,) for s in range(5000, 5600)])
        shift = p.map(run, [(s, None, True) for s in range(9000, 9300)])
    q, k, tau = calibrate(cal)
    R = dict(calibration=dict(q=q, k=k, tau=tau), tol=TOL, sizes=[len(cal), len(test), len(shift)])
    for name, res in (("test", test), ("shifted", shift)):
        d = {"adaptive": summarise(res, [policy(r, k, tau) for r in res])}
        for n in LV:
            d[f"fixed{n}"] = summarise(res, [("accept", n)] * len(res))
        for n in LV[1:]:
            d[f"gated{n}"] = summarise(res, [("accept" if k[n]*r["n"][n]["pred"] <= TOL
                              and r["n"][n]["chi"] <= tau[n] else "flag", n) for r in res])
        d["interval"] = {n: dict(coverage=float(np.mean(np.concatenate([r["n"][n]["ratio"] for r in res]) <= q[n])),
                        width=float(np.median([2*q[n]*r["n"][n]["pred"] for r in res]))) for n in LV}
        dec = [policy(r, k, tau) for r in res]
        d["by_fault"] = {}
        for f in FAULTS:
            idx = [i for i, r in enumerate(res) if r["fault"] == f]
            d["by_fault"][f] = dict(count=len(idx), **summarise([res[i] for i in idx], [dec[i] for i in idx]))
        R[name] = d
    json.dump(R, open("results/results.json", "w"), indent=1)
    figures(R)
    for s in ("test", "shifted"):
        for m in ("adaptive", "fixed4", "fixed16", "gated4", "gated8", "gated16"):
            print(s, m, {a: round(b, 3) for a, b in R[s][m].items() if b is not None})
        print(s, "interval", R[s]["interval"]); print(s, {f: (v["count"], round(v["coverage"],2), round(v["wrong"],3)) for f, v in R[s]["by_fault"].items()})

C = dict(navy="#0B1F33", teal="#0F9D9A", orange="#F28C28", grey="#9AA8B6", red="#D64550")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlecolor": C["navy"]})

def example(seed, fault, k, tau):
    sc = make_scene(seed, fault); data = process(sc); r = evaluate_scene(sc)
    a, n = policy(r, k, tau)
    w, s, _ = reconstruct(*data, n); t = truth_phase(sc)
    return sc, t, w, s, a, n, r["n"][n]["rmse"]

def figures(R):
    k = {int(a): b for a, b in R["calibration"]["k"].items()}
    tau = {int(a): b for a, b in R["calibration"]["tau"].items()}
    q = {int(a): b for a, b in R["calibration"]["q"].items()}
    cases = [(42, "nominal"), (7, "low_visibility"), (11, "phase_jump")]
    fig, ax = plt.subplots(3, 4, figsize=(7.4, 5.3))
    for row, (seed, f) in zip(ax, cases):
        sc, t, w, s, a, n, rm = example(seed, f, k, tau)
        obj = acquire(sc)[0][0]
        rec = t + phase_error(w, t)
        for x, im, cm, title in zip(row, [obj, t, rec, np.minimum(q[n]*s, 1)],
                ["gray", "twilight_shifted", "twilight_shifted", "magma"],
                [f.replace("_", " "), "truth", f"{a.upper()} @ {n} pairs", "90% half-width (rad)"]):
            h = x.imshow(im, cmap=cm, **({"vmin": -2, "vmax": 2} if cm == "twilight_shifted" else
                                         {"vmin": 0, "vmax": 1} if cm == "magma" else {}))
            x.set_title(title, fontsize=8.5); x.axis("off")
        fig.colorbar(h, ax=row[3], fraction=.046)
    fig.tight_layout(); fig.savefig("results/fig_examples.png", dpi=220); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    for name, mk in (("test", "o"), ("shifted", "s")):
        d = R[name]; al = 1 if name == "test" else .45
        ax[0].plot([d[f"fixed{n}"]["frames"] for n in LV], [100*d[f"fixed{n}"]["wrong"] for n in LV], mk+"-", color=C["grey"], alpha=al, label=f"fixed, no gate ({name})")
        ax[0].plot([d[f"gated{n}"]["frames"] for n in LV[1:]], [100*d[f"gated{n}"]["wrong"] for n in LV[1:]], mk+"-", color=C["teal"], alpha=al, label=f"fixed + gate ({name})")
        ax[0].plot(d["adaptive"]["frames"], 100*d["adaptive"]["wrong"], "*", ms=14, color=C["orange"], alpha=al, label=f"TrustField ({name})")
        ax[1].plot(LV, [100*d["interval"][n]["coverage"] for n in LV], mk+"-", color=C["navy"], alpha=al, label=name)
    ax[0].set(xlabel="mean frames per scene (object + reference)", ylabel="confidently wrong (% of scenes)", title="Safety vs. cost")
    ax[1].axhline(90, ls="--", color=C["orange"]); ax[1].set(xlabel="frame pairs", ylabel="pixel coverage (%)", ylim=(60, 100), title="90% interval calibration")
    ax[0].legend(fontsize=6); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig("results/fig_metrics.png", dpi=220); plt.close(fig)

if __name__ == "__main__":
    import os; os.makedirs("results", exist_ok=True); main()
