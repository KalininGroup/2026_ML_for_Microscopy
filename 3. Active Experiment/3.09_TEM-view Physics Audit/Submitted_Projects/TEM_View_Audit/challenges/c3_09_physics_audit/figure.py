"""Figure of the README: findings 1 and 2. python figure.py PARAMETER_FOLDER -> findings.png   (the folder holds lobato.json and kirkland.json of abTEM, as for reference.py)
The measurement of the phase is that of audit.py, unchanged."""
import contextlib, io
import numpy as np, matplotlib.pyplot as plt
with contextlib.redirect_stdout(io.StringIO()): import audit as A, reference as B
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlesize": 12})
fig = plt.figure(figsize=(13.5, 7.6), layout="constrained"); up, lo = fig.subfigures(2, 1, height_ratios=(1, 1.15)); ax = up.subplots(1, 4)
for x, f in zip(ax, (10, 20, 40, 80)):
    p, px = A.P[f]; h = p.shape[0] * px / 20; r = next(r for r in A.rows if r[0] == f); im = x.imshow(p - r[4], extent=(-h, h, h, -h), cmap="viridis", vmin=-.2, vmax=1.2); x.set_xlim(-5, 5); x.set_ylim(5, -5); x.set_title(f"field of view {f} nm"); x.set_xlabel("nm")
up.colorbar(im, ax=ax, label="phase (rad), carbon = 0"); up.suptitle("Finding 1: the same gold particle, phase from off-axis holography", fontsize=13)
x, y = lo.subplots(1, 2); F = np.array([r[0] for r in A.rows]); d = np.array([r[3] - r[4] for r in A.rows]); t = np.mean([r[5] for r in A.rows])
x.axhspan(A.SIG * 16.8 * t, A.SIG * 32.2 * t, color="#e7e7e7", label="from measured inner potentials of gold (16.8-32.2 V)"); x.axhline(A.SIG * A.V0 * t, color="#666666", lw=1.5, ls="--", label=f"from tabulated scattering factors ({A.V0:.1f} V)"); x.plot(F, d, "o-", color="#257de0", lw=2, ms=8, mec="white", label="TEM-view")
x.set_xlabel("field of view (nm)"); x.set_ylabel("phase of the gold (rad)"); x.set_ylim(0, 1.3); x.set_xlim(0, 85); x.set_title("The phase should not depend on the field of view"); x.legend(frameon=False, loc="upper left", fontsize=10.5)
s = np.linspace(0, .6, 80)
for e, c, dy in (("C", "#257de0", 0), ("Si", "#f47230", 0), ("Au", "#00b894", 0)): v = [B.twin(B.EL[e], q) / B.lobato(e, q) for q in s]; y.plot(s, v, color=c, lw=2, label={"C": "carbon", "Si": "silicon", "Au": "gold"}[e])
y.axhline(1, color="#666666", lw=1.5, ls="--"); y.text(.595, 1.03, "1 = correct", ha="right", color="#666666"); y.set_xlabel("scattering angle, s = sin θ / λ (1/Å)"); y.set_ylabel("TEM-view / published table"); y.set_ylim(0, None); y.set_title("Finding 2: scattering factors of three elements"); y.legend(frameon=False, loc="lower right")
for q in (x, y): q.spines[["top", "right"]].set_visible(False); q.grid(axis="y", color="#e7e7e7"); q.set_axisbelow(True)
fig.savefig("findings.png", dpi=105)
