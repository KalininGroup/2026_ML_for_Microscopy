"""Control: run the image-space pipeline on synthetic data with known truth.
Synthetic frames: incoherent HAADF (Z^1.7, probe 100 kV/30 mrad + 0.45 Å source) of a truth structure, scaled to the
experimental template, Gaussian pixel noise matched to the experimental per-pixel scatter, centring jitter 0.08 Å and
orientation jitter 3°, then the same sampling, averaging (N = experimental) and fits as fit_exp.py."""
import sys, numpy as np
from ase.io import read
from bias_incoh import image
from patches import sample, PX
from imgmodel import family
exp = np.load("exp_patches.npz"); si_exp, U = exp["si"], exp["U"]; N = len(si_exp)
UU, VV = np.meshgrid(U, U, indexing="ij"); R = np.hypot(UU, VV)
noise_interp = si_exp.std(0)[(R > 2) & (R < 4.5)].mean()   # scatter of interpolated patches across instances
which = sys.argv[1]
truth = read("models/Si_sub3.extxyz") if which == "mace" else family([1.75], flat=True)[0]
img = image(truth)  # on PX grid, periodic
k = truth.get_chemical_symbols().index("Si"); c0 = truth.positions[k, :2]
# scale: Si peak and background like the experimental mean template
m_exp = si_exp.mean(0); bg = np.median(m_exp[R > 4]); pk = m_exp[R < 0.1].mean() - bg
img = bg + pk * (img - img.min()) / (img.max() - img.min())
L = truth.cell.diagonal()[:2]; reps = (np.ceil(30 / L)).astype(int)
big = np.tile(img, reps)  # sample() needs a non-wrapping image; tile and use a central copy
cc = c0 + L * (reps // 2)
sel = np.argsort(np.hypot(*(((truth.positions[:, :2] - c0 + L / 2) % L - L / 2).T)))[1:4]
th = np.arctan2(*(((truth.positions[sel, :2] - c0 + L / 2) % L - L / 2)[:, ::-1].T)); phi0 = np.angle(np.exp(3j * th).mean()) / 3
rng = np.random.default_rng(7); out = []
# pixel noise level so that the scatter of interpolated patches matches experiment: calibrate with one trial
def make(sd_pix):
    res = []
    for _ in range(N):
        nimg = big + rng.normal(0, sd_pix, big.shape)
        res.append(sample(nimg, cc + rng.normal(0, 0.08, 2), phi0 + np.radians(rng.normal(0, 3))))
    return np.array(res)
trial = make(0.1); sd = 0.1 * noise_interp / trial.std(0)[(R > 2) & (R < 4.5)].mean()
syn = make(sd); print(f"{which}: N {N}, pixel noise sd {sd:.3f} (exp interpolated scatter {noise_interp:.3f})")
np.savez_compressed(f"exp_patches_synth_{which}.npz", si=syn, meta=np.zeros((N, 2)), c=exp["c"][:1], U=U)
