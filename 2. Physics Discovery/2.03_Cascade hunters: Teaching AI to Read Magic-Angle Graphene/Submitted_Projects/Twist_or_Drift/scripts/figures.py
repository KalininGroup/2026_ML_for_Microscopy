"""Figures for the write-up (evaluation path; reads dev labels and stored metrics).

    python scripts/figures.py --out results/figures
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cascade_hunters as ch
from chid.fit import Fitter, prepare
from chid.render import gate_to_nu


def show(ax, M, bias, x, title, xlabel="nominal filling  V_g / 9.5 V"):
    sel = np.abs(bias) <= 60
    ax.pcolormesh(x, bias[sel], M[sel], shading="nearest", cmap="magma",
                  vmin=np.percentile(M[sel], 2), vmax=np.percentile(M[sel], 99))
    ax.set_title(title, fontsize=9); ax.set_xlabel(xlabel, fontsize=8); ax.tick_params(labelsize=7)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results/figures")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ans = ch.dev_answers()
    base = {r["id"]: r for r in csv.DictReader(open("results/baseline_dev.csv"))}
    fits = json.load(open("work/fits/final_dev.json"))
    # a hard, miscalibrated dev example where the baseline misses the near box
    pick = None
    for pid, r in sorted(ans.items()):
        b = base[pid]
        miss = not (abs(float(b["theta"]) - r["theta"]) <= 0.021 and abs(float(b["eps"]) - r["eps"]) <= 1.0001 and abs(float(b["w0w1"]) - r["w0w1"]) < 1e-6)
        if r["level"] == "hard" and r["profile"] in ("miscalibrated", "mixed") and miss:
            pick = pid; break
    pe = ch.load_pseudo(pick, "dev"); bias, gate = pe["bias"], pe["gate"]
    F = Fitter("hard")
    f = fits[pick]
    best = min(f["chi2"], key=lambda n: min(f["chi2"][n].values()))
    prof = min(f["chi2"][best], key=f["chi2"][best].get)
    cfg = f["cfg"][best][prof]; cfg["gate"] = tuple(cfg["gate"])
    X, W = prepare(pe["didv"], bias)
    Mfit = F.render_cfg(best, cfg, bias, gate) * np.array(f["B"])[:, None]
    s = (W * X * Mfit).sum(0) / (W * Mfit * Mfit).sum(0)
    bname = next(r["name"] for r in ch.theory_index() if r["theta"] == float(base[pick]["theta"]) and r["eps"] == float(base[pick]["eps"]) and r["w0w1"] == float(base[pick]["w0w1"]))
    Mb = F.render_cfg(bname, dict(gate=(0.0, 9.5, 0.0), k="none", r=0.0, dE0=0.0, gamma=0.0), bias, gate)
    x = gate / 9.5
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.2), sharey=True)
    show(axs[0], X, bias, x, f"dev {pick} (hard): measured dI/dV")
    show(axs[1], Mb, bias, x, f"baseline pick {bname}\n(nominal calibration)")
    show(axs[2], s * Mfit, bias, x, f"physics fit {best}\n({prof}; truth {ans[pick]['cascade']})")
    show(axs[3], X - s * Mfit, bias, x, "residual (data - fit)")
    axs[0].set_ylabel("bias (mV)", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig1_example_fit.png", dpi=160); plt.close(fig)
    # fitted vs nominal gate map for the same example
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.plot(gate, gate / 9.5, "k--", label="nominal  V_g / 9.5 V")
    ax.plot(gate, gate_to_nu(gate, *cfg["gate"]), "C1", label=f"fitted (V_cnp {cfg['gate'][0]:+.2f} V, dV {cfg['gate'][1]:.2f} V, c_nl {cfg['gate'][2]:+.3f})")
    ax.set_xlabel("gate voltage (V)", fontsize=8); ax.set_ylabel("filling nu", fontsize=8); ax.legend(fontsize=6); ax.tick_params(labelsize=7)
    fig.tight_layout(); fig.savefig(out / "fig2_gate_map.png", dpi=160); plt.close(fig)
    # summary bars
    M = json.load(open("results/metrics.json"))
    sets = [("sim-hold", "sim hold-out (n=240)"), ("dev", "dev (n=60)"), ("stress-scale1.5", "stress: 1.5x distortions\n(medium+hard, n=48)")]
    fig, axs = plt.subplots(1, len(sets), figsize=(11, 3.2), sharey=True)
    for ax, (k, title) in zip(axs, sets):
        levels = [l for l in ("easy", "medium", "hard") if l in M[k]["physics"]]
        meth = [("baseline", M[k]["baseline"]), ("learned (8600 sims)", M[k].get("learned_n100")), ("physics fit", M[k]["physics"])]
        for i, (nm, sc) in enumerate(meth):
            if sc is None:
                continue
            ax.bar(np.arange(len(levels)) + 0.27 * (i - 1), [sc[l]["near"] for l in levels], 0.27, label=f"{nm}: {sc['overall']:.3f}")
        ax.set_xticks(range(len(levels))); ax.set_xticklabels(levels, fontsize=8); ax.set_ylim(0.4, 1.05)
        ax.set_title(title, fontsize=9); ax.legend(fontsize=6, loc="lower left"); ax.tick_params(labelsize=7)
    axs[0].set_ylabel("near-hit rate", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig3_scores.png", dpi=160); plt.close(fig)
    print(f"figures -> {out} (example {pick})")


if __name__ == "__main__":
    main()
