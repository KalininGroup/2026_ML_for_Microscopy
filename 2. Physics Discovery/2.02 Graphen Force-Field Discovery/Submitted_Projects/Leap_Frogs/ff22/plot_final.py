"""Final figure: pair laws U(r), F(r) (bond-stretch terms of the VFF) and the image-space constraint on Si-C."""
import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
p = json.load(open("params_mace.json"))["mace_vff"]; fx = json.load(open("fit_exp_r4.5.json")); s = json.load(open("fit_si_r0.json"))
morse = lambda r, D, a, r0: D * (1 - np.exp(-a * (r - r0))) ** 2 - D
force = lambda r, D, a, r0: -2 * D * a * np.exp(-a * (r - r0)) * (1 - np.exp(-a * (r - r0)))
r = np.linspace(1.2, 3.0, 400); fig, ax = plt.subplots(1, 3, figsize=(14, 4))
ax[0].plot(r, morse(r, p["D_CC"], p["a_CC"], p["r0_CC"]), "k", label="C-C (MACE force-matched)")
for t, ls in [("lo", ":"), ("hi", ":"), ("d", "-")]:
    ax[0].plot(r, morse(r, p["D_SiC"], p["a_SiC"], s[t]["r0_SiC"]), "C3" + ls, label="Si-C, r0 from image fit" if t == "d" else None)
    ax[1].plot(r, force(r, p["D_SiC"], p["a_SiC"], s[t]["r0_SiC"]), "C3" + ls)
ax[1].plot(r, force(r, p["D_CC"], p["a_CC"], p["r0_CC"]), "k")
ax[0].set(xlabel="r (Å)", ylabel="U (eV)", ylim=(-5, 3), title="bond-stretch U(r) (+ angle, out-of-plane terms)"); ax[0].legend(fontsize=8)
ax[1].axhline(0, c="gray", lw=.5); ax[1].set(xlabel="r (Å)", ylabel="F = −dU/dr (eV/Å)", ylim=(-15, 10), title="F(r); dotted: 68 % band")
ds, c = np.array(fx["ds"]), np.array(fx["chi2"]); ax[2].plot(ds, c / c.min(), "o-", label="buckled VFF family")
ax[2].plot(fx["ds_flat"], np.array(fx["chi2_flat"]) / c.min(), "s-", label="flat family")
ax[2].axvspan(fx["d_lo"], fx["d_hi"], color="C3", alpha=.2, label="bootstrap 68 %"); ax[2].axvline(1.582, c="k", ls="--", label="MACE")
ax[2].set(xlabel="projected Si-C (Å)", ylabel="χ² / min", title=f"image-space fit, {fx['n']} 3-fold Si"); ax[2].legend(fontsize=8)
plt.tight_layout(); plt.savefig("final_laws.png", dpi=120)
