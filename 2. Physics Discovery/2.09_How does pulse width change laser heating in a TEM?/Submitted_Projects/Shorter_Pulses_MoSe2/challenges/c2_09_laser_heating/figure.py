"""Main figure, from results/ (run run.py and reasons.py first)."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = pathlib.Path(__file__).parent
c, S = np.load(H / "results/curves.npz"), json.loads((H / "results/summary.json").read_text())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.25, 1]})
t = c["t"] * 1e3
a = ax[0]
name = lambda us: f"{us/1000:g} ms" if us >= 1000 else f"{us:g} µs"
for k, col, lab in (("mose2_long", "#c8501e", f"MoSe$_2$, {name(S['long_us'])}"), ("mose2_short", "#2a6fbb", f"MoSe$_2$, {name(S['short_us'])}"),
                    ("graphene_long", "#4d7d4d", f"graphene, {name(S['long_us'])}")):
    lo, mid, hi = c[k + "_0"]
    a.fill_between(t, lo, hi, color=col, alpha=.15, lw=0); a.plot(t, mid, color=col, lw=2.2, label=lab)
    a.plot(t, c[k + "_1"][1], color=col, lw=1.2, ls="--")
a.plot([], [], color="#555", ls="--", lw=1.2, label="same, if better cooling explains the calibration")
a.set(xscale="log", xlim=(1e-3, 60), ylim=(0, None), xlabel="time from laser switch-on (ms)", ylabel="temperature rise above 298 K (K)",
      title=f"One pulse of {S['power_mW']:g} mW: heating and cooling")
a.legend(fontsize=8.5, frameon=False, loc="upper left")
b = ax[1]
w = c["widths"] * 1e3
for k, col, lab, ls in (("sweep_0", "#2a6fbb", "our model, less power absorbed", "-"), ("sweep_1", "#8a5fb0", "our model, better cooled", "--")):
    lo, mid, hi = c[k]
    b.fill_between(w, lo, hi, color=col, alpha=.15, lw=0); b.plot(w, mid, color=col, lw=2.2, ls=ls, label=lab)
one = json.loads((H / "results/reasons.json").read_text())["one-temperature balance"]
for k, col in (("less absorbed", "#2a6fbb"), ("better cooled", "#8a5fb0")):
    tau = one[k]["time_constant_us"] / 1e3
    b.plot(w, 1 - np.exp(-w / tau), color=col, lw=1.5, ls=":", label=f"one temperature, {k} ({tau * 1e3:.0f} µs)")
L = S["published_limit"]
L = [y for x in L.values() for y in x[:2]]                 # 20 or 10 pulses at 28 mW, both damage powers, 1 eV and more
b.plot([0.3, 0.3], [min(L), max(L)], color="#222", lw=5, solid_capstyle="butt")
b.text(0.38, min(L) - .05, f"highest ratio allowed by\nthe published images:\n{min(L):.2f} to {max(L):.2f}", fontsize=8.5, va="center")
b.set(xscale="log", xlim=(1e-3, 10), ylim=(0, 1.05), xlabel="pulse width (ms)", ylabel=f"rise at end of pulse / rise after {name(S['long_us'])}",
      title="WSe$_x$ on MoSe$_2$: how much heating is lost")
b.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.47, -0.13), ncol=2)
for x in ax:
    x.spines[["top", "right"]].set_visible(False); x.grid(alpha=.2)
fig.tight_layout(); fig.savefig(H / "heating.png", dpi=120)
