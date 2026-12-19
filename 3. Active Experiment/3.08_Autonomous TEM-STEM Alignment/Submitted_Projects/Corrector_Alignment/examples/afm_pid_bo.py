# tune the AFM feedback gain I with bayesian optimization.
# objective = trace/retrace mismatch on a few lines, the thing an operator actually watches
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib.pyplot as plt
from mickit.scope import AFM
from mickit import bo

afm = AFM()
lines = [-1.5e-6, 0.0, 1.5e-6]


def mismatch(x):
    I = float(x[0])
    e = []
    for c in lines:
        f = afm.line(c, I=I, trace="forward")[0].ravel()
        b = afm.line(c, I=I, trace="backward")[0].ravel()
        e.append(np.mean(np.abs(f - b)))
    return np.log10(np.mean(e) * 1e9)  # log nm, the error spans decades


cands = np.logspace(np.log10(0.2), np.log10(60), 80)
# search in log(I) so the GP length scale makes sense
X, y, gp = bo.run(lambda lx: mismatch(10 ** lx), np.log10(cands), n_init=3, n_iter=8)
best = 10 ** X[np.argmin(y), 0]
print(f"best I = {best:.2f}, mismatch = {10**y.min():.3f} nm, {len(y)} evaluations")

# brute force on a coarse grid to check what BO found
grid = np.logspace(np.log10(0.2), np.log10(60), 15)
yg = [mismatch([I]) for I in grid]

lx = np.log10(cands)[:, None]
mu, sd = gp.predict(bo.scale(lx, gp.lo, gp.hi), return_std=True)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
ax[0].semilogx(cands, 10 ** mu, label="GP mean")
ax[0].fill_between(cands, 10 ** (mu - 2 * sd), 10 ** (mu + 2 * sd), alpha=0.3)
ax[0].semilogx(grid, 10 ** np.array(yg), "k.", label="grid")
ax[0].semilogx(10 ** X[:, 0], 10 ** y, "ro", label="BO samples")
ax[0].set_xlabel("I")
ax[0].set_ylabel("trace-retrace mismatch (nm)")
ax[0].legend()
for a, I in zip(ax[1:], [cands[0], best]):
    a.imshow(afm.scan(I=I)[0].T, cmap="cividis", origin="lower")
    a.set_title(f"I = {I:.2f}")
plt.tight_layout()
os.makedirs("runs", exist_ok=True)
plt.savefig("runs/afm_pid_bo.png", dpi=100)
