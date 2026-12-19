"""Why is bare MoSe2 ten times cooler than literature values predict? One test per candidate. `python missing_heat.py`

Continuous light, 77 K mount, mid-range values of run.py. Writes results/missing_heat.txt.
"""
import numpy as np
from run import HALF, HOLE, KCW, OUT, build, case, checks, nominal

lines = []


def log(s):
    lines.append(s); print(s)


def slab_field(n=2.0, d=200e-9, lam=785e-9, deg=40.0):
    """Intensity at the top face of a free nitride film relative to the incoming light (s and p averaged): what a thin film on it sees."""
    c1 = np.cos(np.radians(deg)); c2 = np.sqrt(1 - (np.sin(np.radians(deg)) / n)**2)
    ph = np.exp(2j * 2 * np.pi * n * d * c2 / lam)
    out = []
    for pol in "sp":
        r = (c1 - n * c2) / (c1 + n * c2) if pol == "s" else (n * c1 - c2) / (n * c1 + c2)
        rs = r * (1 - ph) / (1 - r**2 * ph)
        out.append(abs(1 + rs)**2 if pol == "s" else abs(1 - rs)**2)      # field along the surface
    return float(np.mean(out))


v = nominal()
m = build(v, "mose2", False, True)
x = m.rise(np.inf, P=1e-3)
ref = x[0]
log(f"Literature values: {ref:.0f} K/mW; measured {KCW:.0f}. Needed: a factor {ref/KCW:.1f}.\n")

R30 = np.sqrt(np.sqrt(3) / 4 * 30**2 / np.pi) * 1e-6
f30 = build(v, "mose2", False, True, flake=R30).centre(np.inf, P=1e-3)[0]
log(f"1 Coverage. Crystal of 30 um edge (the thesis) instead of a full sheet: {f30:.0f} K/mW.")
log(f"  MoSe2 over the hole only: {build(dict(v, support_factor=0), 'mose2', False, True).centre(np.inf, P=1e-3)[0]:.0f} K/mW.")
fs = slab_field()
log(f"2 Interference in the nitride (n = 2.0, 200 nm, 40 degrees): a film on it sees {fs:.2f} of the light a free film sees -> "
    f"{build(dict(v, support_factor=fs), 'mose2', False, True).centre(np.inf, P=1e-3)[0]:.0f} K/mW.")
dT = 298 - 77
log(f"3 Weak absorption at 77 K. Once heated by {dT} K the crystal is at room temperature, where 5-7 % is the known value. "
    f"The literature model gets there at {dT/ref:.1f} mW, the published line at {dT/KCW:.0f} mW. So this cannot be the whole reason.")
log(f"4 Beam radii read as 1/e: {build(dict(v, w_um=v['w_um']*2**.5), 'mose2', False, True).centre(np.inf, P=1e-3)[0]:.0f} K/mW.")
drop = x[0] - x[m.s - 1]
hi = build(dict(v, k_mose2=77, A_mose2=0.05), "mose2", False, True).rise(np.inf, P=1e-3)
log(f"5 Heat sink. Centre minus hole edge alone: {drop:.0f} K/mW ({hi[0]-hi[m.s-1]:.0f} with the best conducting, least absorbing MoSe2). "
    f"So even a perfect heat sink under the film would not bring {ref:.0f} down to {KCW:.0f} with mid-range values.")
far = x[m.n:]
i = np.argmax(far < KCW)
log(f"6 Beam off target. The nitride is at {KCW:.0f} K/mW only {m.r[m.s:][i]*1e6:.0f} um from the beam centre.")
log("7 Less power on the sample. Wu 2018 sees this laser drive silver off and break up a metal film at a nominal 22.2 mW (their model: 890 C). "
    f"With a tenth of the power their film would be at {20 + 870/10:.0f} C. A different alignment in 2021 cannot be excluded.")
log(f"8 Wrong thermometer. {ref:.0f} K/mW would mean {77 + 27.5*ref:.0f} K at 27.5 mW, where the crystal still shows its exciton peaks.")

log("\nEffect on the 300 us / 10 ms ratio (9.2 mW, film on MoSe2, mid-range values)")
for name, kw in (("full sheet of MoSe2", {}), ("30 um crystal", dict(flake=R30))):
    mo, b = build(v, "mose2", **kw), build(v, "mose2", False, True, **kw)
    s = KCW / b.centre(np.inf, P=1e-3)[0]
    L, S = case(mo, s, 0, 9.2e-3, 1e-2)[0], case(mo, s, 0, 9.2e-3, 3e-4)[0]
    log(f"  {name}: {S/L:.2f}, rises {L:.0f} and {S:.0f} K; no calibration at all: {case(mo, 1, 0, 1, 3e-4)[0]/case(mo, 1, 0, 1, 1e-2)[0]:.2f}")

log("\nTwo cases outside the range given in the README (bare MoSe2 under continuous light; 300 us / 10 ms ratio after scaling to 17 K/mW)")
best = dict(v, k_mose2=77, A_mose2=0.05, h_mose2=3e7, k_sin=30 * v["k_sin"])
for name, u in (("nitride 30 times more conducting, best values for the film", best), ("beam radius 10 um", dict(v, w_um=10)), ("beam radius 20 um", dict(v, w_um=20))):
    b = build(u, "mose2", False, True).centre(np.inf, P=1e-3)[0]; mo = build(u, "mose2")
    log(f"  {name}: {b:.1f} K/mW before scaling, ratio {case(mo, 1, 0, 1, 3e-4)[0]/case(mo, 1, 0, 1, 1e-2)[0]:.2f}")
OUT.mkdir(exist_ok=True)
(OUT / "missing_heat.txt").write_text("\n".join(lines) + "\n")
