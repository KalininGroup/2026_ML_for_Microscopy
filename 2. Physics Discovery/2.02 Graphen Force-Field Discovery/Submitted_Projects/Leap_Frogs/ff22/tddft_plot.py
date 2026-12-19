"""Analysis of dft_tddft_flake.py (CP2K TDDFPT on H-terminated 52-atom flakes; Curta 27037233).
Escape curve on state n: E_n(d) - E_n(0) = [E0(d) - E0(0)] + [w_n(d) - w_n(0)], w_n = n-th singlet root (adiabatic
ordering, no state tracking). Lowering by excitation = w_n(d) - w_n(0). Unconverged SCF points are dropped.
-> tddft_scan.png, tddft_scan.json"""
import json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

CASES = [("pristine", "pristine C (flake)"), ("si", "C next to Si (flake)")]
FUNCS = [("pbe0", "PBE0", "#257de0", "-"), ("pbe", "PBE", "#f47230", "--")]
out = {}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
for ax, (case, title) in zip(axs, CASES):
    for func, lab, col, ls in FUNCS:
        R = [r for r in json.load(open(f"dft_out/tddft_{case}_{func}.json"))["rows"] if r["converged"]]
        if not R or R[0]["d"] != 0:
            out[f"{case}_{func}"] = dict(note="no converged d=0 reference"); continue
        d = np.array([r["d"] for r in R]); E0 = np.array([r["E0"] for r in R]) - R[0]["E0"]
        W = np.array([r["omega"] for r in R]); dW = W - W[0]           # (n_d, n_states)
        lowest = E0 + dW.min(1)                                        # best excited-state escape curve
        if func == "pbe0":
            for n in range(W.shape[1]):
                ax.plot(d, E0 + dW[:, n], color="#b0b0b0", lw=0.6, zorder=1)
        ax.plot(d, E0, ls, color=col, marker="o", ms=3.5, lw=1.8, label=f"{lab} ground state", zorder=3)
        ax.plot(d, lowest, ls, color=col, lw=1.0, alpha=0.7, label=f"{lab} lowest of 20 excited", zorder=2)
        out[f"{case}_{func}"] = dict(d=d.tolist(), dE_S0=E0.tolist(), max_lowering=dW.min(1).tolist(),
                                     median_lowering=np.median(dW, 1).tolist(), w1_at_0=float(W[0, 0]),
                                     w20_at_0=float(W[0, -1]))
    ax.set_title(title, fontsize=9.5, loc="left"); ax.set_xlabel("kicked C pulled out along z, d (Å)")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("energy above start (eV)")
axs[1].legend(fontsize=7, frameon=False, loc="upper left")
fig.suptitle("TDDFT (CP2K TDDFPT, 20 singlets ≤ 3.5 eV): excited-state escape curves (grey: PBE0, each root)",
             fontsize=9.5, x=0.01, ha="left")
fig.tight_layout(); fig.savefig("tddft_scan.png", dpi=170)
json.dump(out, open("tddft_scan.json", "w"), indent=1)
for k, v in out.items():
    if "d" not in v: print(k, v["note"]); continue
    print(f"{k:14s} w1(0)={v['w1_at_0']:+.2f} " + "  ".join(
        f"d={a:g}: S0 {b:5.2f} low {c:+.2f}" for a, b, c in zip(v["d"][1:], v["dE_S0"][1:], v["max_lowering"][1:])))
