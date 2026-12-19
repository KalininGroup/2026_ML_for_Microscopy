import numpy as np, json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from abtem.parametrizations import LobatoParametrization
from env import *
tem = tk.connect()
fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
# (a) HAADF vs thickness
ts = [2, 5, 10, 20, 40, 80]
for spec, c in [("sto", "C0"), ("si", "C1"), ("au", "C2")]:
    m = []
    for t in ts:
        tem.set(mode="stem", specimen=spec, kV=200, corrector=True, fov_nm=5, convergence_mrad=22, detector="haadf", thickness_nm=t, camera_length_mm=1000, holder="room")
        m.append(tem.acquire().arrays["image"].mean())
    m = np.array(m); ax[0].plot(ts, m / m[2], "o-", c=c, label=f"twin {spec}")
ax[0].plot(ts, np.array(ts) / 10, "k--", label="thin-specimen theory ∝ t")
ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xticks(ts); ax[0].set_xticklabels([str(t) for t in ts]); ax[0].minorticks_off(); ax[0].set_xlabel("thickness (nm)"); ax[0].set_ylabel("mean HAADF signal (rel. to 10 nm)"); ax[0].legend(fontsize=8); ax[0].set_title("A. HAADF signal vs thickness")
# (b) scattering factors
lob = LobatoParametrization(); s = np.linspace(0, 1.5, 200)
ftw = lambda Z, s: (0.3 * Z ** 0.8 * np.exp(-3.5 * s * s) + 0.0239 * Z / (s * s + 1)) * np.exp(-0.4 * s * s)
for sym, Z, c in [("C", 6, "C0"), ("Ti", 22, "C1"), ("Sr", 38, "C2"), ("Au", 79, "C3")]:
    ref = lob.scattering_factor(sym)((2 * s) ** 2) * np.exp(-0.4 * s * s)
    ax[1].plot(s, ref, "-", c=c, label=f"{sym} Lobato×DW(0.4)"); ax[1].plot(s, ftw(Z, s), "--", c=c, label=f"{sym} twin")
ax[1].set_xlabel("s = sinθ/λ (1/Å)"); ax[1].set_ylabel("f_e (Å)"); ax[1].legend(fontsize=7, ncol=2); ax[1].set_title("B. electron scattering factors")
# (c) Debye-Waller
d = json.load(open("f_dw.json"))
g = [r["g"] for r in d["rows"]]
ax[2].plot(g, [r["debye_waller_expected"] for r in d["rows"]], "ko-", label="Debye model, Au (Θ_D=165 K)")
ax[2].plot(g, [r["twin_ratio_cold_over_room"] for r in d["rows"]], "rs-", label="twin")
for r in d["rows"]: ax[2].annotate(r["hkl"], (r["g"], r["debye_waller_expected"]), fontsize=7, xytext=(2, 4), textcoords="offset points")
ax[2].axhline(1, c="gray", lw=0.5); ax[2].set_xlabel("g = 1/d (1/Å)"); ax[2].set_ylabel("ring intensity I(%.0f K) / I(%.0f K)" % tuple(d["T"])); ax[2].legend(fontsize=8); ax[2].set_title("C. Au rings: cryo vs room temperature")
# (d) dose
r = json.load(open("f_dose.json"))
ax[3].semilogx([x[1] for x in r if not x[0]], [x[3] / x[2] for x in r if not x[0]], "rs-", label="twin acquire(): rel. std")
dd = np.array([1, 40, 400, 4000.]); pix = 0.8929 ** 2
ax[3].semilogx(dd, np.sqrt(0.4113 ** 2 + 1 / (dd * pix)), "k--", label="with Poisson noise (contrast ⊕ 1/√N)")
ax[3].set_xlabel("dose (e/Å²)"); ax[3].set_ylabel("image std / mean"); ax[3].legend(fontsize=8); ax[3].set_title("D. acquire() vs dose (realistic on/off)")
plt.tight_layout(); plt.savefig("findings.png", dpi=110)
