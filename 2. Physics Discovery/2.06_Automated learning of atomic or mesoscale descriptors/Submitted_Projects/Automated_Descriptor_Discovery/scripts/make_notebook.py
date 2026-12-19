#!/usr/bin/env python
"""Build (and optionally execute) notebooks/walkthrough.ipynb.

    python scripts/make_notebook.py            # write the notebook
    python scripts/make_notebook.py --execute  # write + run it so outputs/figures are embedded (~5 min)
"""
import argparse, os
import nbformat as nbf

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip('\n')))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip('\n')))

# ---------------------------------------------------------------------------------------------
md(r"""
# Learning atomic descriptors from STM images: a plain-language walkthrough

**Microscopy Hackathon 2026, challenge 2.6** (Notebook 1, the FeSe$_x$Te$_{1-x}$ surface).

This notebook explains the problem and our solution step by step, with every step run live on a
simulated STM image. The detailed derivations are in `docs/THEORY.md`. The full benchmark numbers
are in `docs/RESULTS.md`, and they are summarised again at the end of this notebook.

**Contents**
1. The problem: a chessboard of two kinds of atoms
2. What a "pattern" is, and the physics answer (12 patterns)
3. The goal: read the interaction strength $w_0$ off the image
4. Step 1: reading the image (grid, brightness, Se or Te)
5. Step 2: which neighbours matter (the neighbour test)
6. Step 3: which symmetries hold (rotation and mirror matrices)
7. Step 4: fit $w_0$, with error bars
8. New physics: diagonal neighbours and x/y anisotropy
9. A neural-network alternative
10. Benchmark summary
11. Summary, limitations, next steps
""")

code(r"""
import os, sys, json, warnings
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display

sys.path.insert(0, os.path.abspath('..'))          # the isingdesc package lives one folder up
from isingdesc.simulate import kawasaki_mc
from isingdesc.render import render_stm
from isingdesc.lattice import detect_lattice, classify_species, image_to_lattice
from isingdesc.codebooks import physics_nn_codebook, pattern_codes, NN, NNN, d4_matrices, matrix_to_perm, orbit_bins
from isingdesc.discovery import AutoCodebook, cmh_test, symmetry_test, _shifted
from isingdesc.inference import Library, fit_params, statistical_distance, block_uncertainty, make_sample_set
warnings.filterwarnings('ignore')
plt.rcParams.update({'figure.dpi': 100, 'axes.spines.top': False, 'axes.spines.right': False})
SE_TE = plt.matplotlib.colors.ListedColormap(['#257de0', '#f47230'])   # Te = blue, Se = orange
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 1. The problem: a chessboard of two kinds of atoms

The FeSe$_x$Te$_{1-x}$ surface is a square grid of atoms. Each site holds either **Se** (shown bright
in STM) or **Te** (dark). Atoms prefer to sit next to their own kind, and one number, $w_0$, sets
how strong that preference is. Every Se–Te neighbour pair costs an energy $w_0$ (in units of $k_BT$).

* $w_0 = 0$: atoms are placed at random, like salt and pepper.
* $w_0$ large: atoms gather into big same-kind blobs. Above $w_0\approx0.88$ the surface
  phase-separates; this is the Ising phase transition.

This is a *physical model*, equivalent to the Ising model. A Monte Carlo simulation swaps atoms
until the surface reaches equilibrium. **The simulated surfaces and images are our data.**
The challenge provides no external data set.
""")
code(r"""
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a, w in zip(ax[:3], [0.0, 0.55, 1.0]):
    s, _ = kawasaki_mc(w0=w, seed=1)
    a.imshow(s, cmap=SE_TE, interpolation='nearest'); a.set_title(f'w0 = {w}  (orange = Se, blue = Te)')
    a.set_xticks([]); a.set_yticks([])
s055, _ = kawasaki_mc(w0=0.55, seed=1)
img = render_stm(s055, noise=0.12, rng=np.random.default_rng(0))
ax[3].imshow(img[:120, :120], cmap='gray'); ax[3].set_title('STM image, w0 = 0.55 (zoom)')
ax[3].set_xticks([]); ax[3].set_yticks([])
plt.tight_layout(); plt.show()
""")
md(r"""
**What the scientist has** is only the STM image on the right: a 384×384-pixel picture with 8 pixels
per atom, a slowly varying background and noise. **What they want** is $w_0$.
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 2. What a "pattern" is, and the physics answer

The method of Vlcek et al. (2017) describes an image by **counting small local patterns**.

**A pattern** is one atom together with its 4 nearest neighbours (up, right, down, left), each written
as Se = 1 or Te = 0. Five atoms with two choices each give $2^5 = 32$ possible patterns.

**The physics answer.** A pattern and its rotated or mirrored copy are counted as the same thing
(for example "one Te neighbour on top" and "one Te neighbour on the right"). This leaves **12 pattern types**.
A physicist chose this list because

1. the energy depends only on nearest-neighbour pairs, so the 4 neighbours of every atom determine
   the energy exactly, and these counts therefore contain *all* the information about $w_0$;
2. a square grid looks the same after a 90° rotation or a mirror.

**Both facts were put in by hand.** The challenge asks for a method that finds them by itself.
""")
code(r"""
phys = physics_nn_codebook()

def draw_pattern(ax, code, offsets, title=''):
    r = max(max(abs(a), abs(b)) for a, b in offsets)
    P = np.full((2 * r + 1, 2 * r + 1), np.nan)
    P[r, r] = code & 1
    for k, (dy, dx) in enumerate(offsets, start=1):
        P[r + dy, r + dx] = (code >> k) & 1
    ax.imshow(P, cmap=SE_TE, vmin=0, vmax=1); ax.set_title(title, fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

fig, ax = plt.subplots(2, 6, figsize=(12, 4.4))
for b in range(12):
    rep = int(np.flatnonzero(phys.bins == b)[0])         # one example pattern of each type
    draw_pattern(ax.ravel()[b], rep, NN, f'type {b}')
plt.suptitle('The 12 physics pattern types (centre + 4 neighbours; orange = Se, blue = Te)')
plt.tight_layout(); plt.show()
""")
md(r"""
**Turning an image into 12 numbers.** For every atom we find which of the 12 types it belongs to and
count. The *fractions* of each type form the **descriptor**. Different $w_0$ give clearly different
descriptors: clustering makes the "all same" types (all-Te and all-Se) much more common.
""")
code(r"""
r0, c0 = 10, 10
nb = [int(v) for v in (s055[r0 - 1, c0], s055[r0, c0 + 1], s055[r0 + 1, c0], s055[r0, c0 - 1])]
code0 = pattern_codes(s055[r0 - 1:r0 + 2, c0 - 1:c0 + 2], NN)[0]
print(f'atom ({r0},{c0}): centre = {int(s055[r0, c0])}, neighbours (up, right, down, left) = {nb}  ->  type {phys.bins[code0]}')

fig, ax = plt.subplots(figsize=(9, 3.2))
for k, w in enumerate([0.0, 0.55, 1.0]):
    s, _ = kawasaki_mc(w0=w, seed=1)
    ax.bar(np.arange(12) + (k - 1) * 0.27, phys.histogram(s), width=0.27, label=f'w0 = {w}')
ax.set(xlabel='pattern type', ylabel='fraction of atoms', xticks=range(12), title='the descriptor changes with w0')
ax.legend(); plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 3. The goal: read $w_0$ off the image

1. Simulate surfaces at many trial values of $w_0$ (the **library**) and compute their descriptors.
2. Compare the image's descriptor with each library descriptor using the **statistical distance**
   $s(p,q)=\arccos\sum_i\sqrt{p_iq_i}$. It is 0 for identical histograms and grows as they differ.
3. The $w_0$ with the smallest distance is the estimate. We refine it with a parabola through the
   points around the minimum.

**What is actually being judged** is the descriptor, meaning *what we count*. A good descriptor makes
nearby $w_0$ values easy to tell apart, so $w_0$ comes back accurately. Estimating $w_0$ is the test.
""")
code(r"""
grid = np.linspace(0, 1.2, 13)
lib = Library(grid, ('w0',), n_runs=1, seed=1, keep_images=False).build()      # 13 x 10 simulated surfaces
lib_phys = lib.histograms(phys.histogram, 'true')
est, s2 = fit_params(phys.histogram(s055), lib_phys, lib.grid)
plt.figure(figsize=(5.5, 3.2))
plt.plot(grid, s2, 'o-'); plt.axvline(0.55, color='k', ls='--', label='true 0.55')
plt.axvline(est[0], color='tab:orange', ls=':', lw=2, label=f'estimate {est[0]:.3f}')
plt.xlabel('trial w0'); plt.ylabel('distance$^2$'); plt.legend(); plt.title('matching against the library')
plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 4. Step 1: reading the image (no labels needed)

**(a) Find the grid.** The image repeats every 8 pixels. If we compare the image with a shifted copy of itself
(the *autocorrelation*), the match is strongest when the shift equals one grid step. The two
shortest such shifts are the grid vectors. Bright spots are then fitted to that grid to get every
atom's position.
""")
code(r"""
target = make_sample_set(dict(w0=0.55), 7)[-1]          # a new image (seed not in the library)
img = target['image'].astype(float)
from scipy import ndimage as ndi
x = ndi.gaussian_filter(img, 1) - ndi.gaussian_filter(img, 16)
ac = np.fft.fftshift(np.real(np.fft.ifft2(np.abs(np.fft.fft2(x)) ** 2)))
c = np.array(ac.shape) // 2
lat = detect_lattice(img)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].imshow(ac[c[0] - 20:c[0] + 21, c[1] - 20:c[1] + 21], cmap='magma', extent=[-20.5, 20.5, 20.5, -20.5])
ax[0].set_title('autocorrelation: peaks every 8 px'); ax[0].set_xlabel('shift x (px)'); ax[0].set_ylabel('shift y (px)')
ax[1].imshow(img[:96, :96], cmap='gray')
P = lat['positions'][:12, :12].reshape(-1, 2)
ax[1].plot(P[:, 1], P[:, 0], 'c+', ms=6); ax[1].set_title('fitted grid on the image (zoom)')
plt.tight_layout(); plt.show()
print('grid vectors (pixels):', np.round(lat['basis'], 3).tolist(), ' -> grid of', lat['positions'].shape[:2], 'atoms')
""")
md(r"""
**(b) Measure each atom's brightness.** The image is lightly smoothed (this averages away noise), the
slow background is subtracted, and the value is read at every atom position. That gives one number per atom.

**(c) Sort the atoms into groups.** A histogram of those numbers has **two humps**. We fit mixtures with 1, 2,
3 and 4 groups and let the BIC criterion (fit quality minus a complexity penalty; lower is better) choose.
It chooses **2**, so *the data says there are two kinds of sites*. The brighter group is called Se,
because in this material Se appears brighter (as in the paper). The image alone cannot tell you the
element's name. If a third element were present, BIC would choose 3. Our pattern code currently
assumes two kinds, which is a stated limitation.
""")
code(r"""
from sklearn.mixture import GaussianMixture
v = lat['intensity'].reshape(-1, 1)
bics = {k: GaussianMixture(k, n_init=3, random_state=0).fit(v).bic(v) for k in range(1, 5)}
labels, post, k = classify_species(lat['intensity'])
fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
ax[0].hist(v.ravel(), bins=60, color='gray'); ax[0].set_title('brightness of the 2304 atoms: two humps')
ax[1].bar(list(bics), list(bics.values()), color=['gray', 'tab:green', 'gray', 'gray'])
ax[1].set_title('BIC (lower = better): 2 groups wins'); ax[1].set_xlabel('number of groups')
ax[1].set_ylim(min(bics.values()) - 200, max(bics.values()) + 100)
ax[2].imshow(labels, cmap=SE_TE, interpolation='nearest'); ax[2].set_title('detected Se / Te'); ax[2].axis('off')
plt.tight_layout(); plt.show()
print(f'atoms classified correctly (vs the hidden truth): {100 * (labels == target["true"]).mean():.2f} %')
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 5. Step 2: which neighbours matter (the neighbour test)

**The physical idea (Markov property).** If atoms interact only with their 4 nearest neighbours, then
*once you know those 4, atoms farther away tell you nothing more about the centre atom.*
We test this directly on the image.

**The test, for one candidate position:**
1. Group the atoms by what their already-chosen neighbours look like.
2. Inside each group, build a 2×2 table: centre (Se/Te) against candidate (Se/Te).
3. If the candidate does not matter, the centre and the candidate are unrelated inside every group.
   If it does matter, "Se next to Se" is more common than chance.
4. The **Cochran–Mantel–Haenszel (CMH)** test combines all groups into one number and a p-value.

**The rule:** add the candidate if $p < 0.01/(\text{number of candidates left})$. This strict threshold
means we rarely add something by luck. We repeat until nothing passes, then re-check every chosen
neighbour and drop any that are no longer needed. The 12 candidate positions within 2 steps are tested.
""")
code(r"""
L = labels.astype(np.int64); r = 2
centre = _shifted(L, r, 0, 0).ravel(); shape = _shifted(L, r, 0, 0).shape
right = _shifted(L, r, 0, 1).ravel(); far = _shifted(L, r, 0, 2).ravel()
t = np.array([[np.sum((centre == a) & (right == b)) for b in (1, 0)] for a in (1, 0)])
print('2x2 table, centre vs RIGHT neighbour (no grouping yet):')
print('             right=Se  right=Te'); print(f'  centre=Se   {t[0,0]:6d}    {t[0,1]:6d}'); print(f'  centre=Te   {t[1,0]:6d}    {t[1,1]:6d}')
none = np.zeros_like(centre)
print('\nCMH for the right neighbour, nothing known yet:         %.1f' % cmh_test(centre, right, none, shape)[0])
strata = np.zeros_like(centre)
for o in NN:
    strata = strata * 2 + _shifted(L, r, *o).ravel()
print('CMH for the atom 2 steps right, GIVEN the 4 neighbours: %.1f   (about 1 = no extra information)'
      % cmh_test(centre, far, strata, shape)[0])
""")
code(r"""
ac = AutoCodebook(); cb = ac.fit(labels)
for row in ac.blanket_log_:
    verdict = 'shrink: REMOVE' if row.get('phase') == 'shrink' else ('ADD' if row['accepted'] else 'stop')
    print(f"  position {str(row['offset']):9s}  CMH = {row['G']:6.1f}   p = {row['p']:.1e}   threshold = {row['threshold']:.1e}  -> {verdict}")
print('\nchosen neighbourhood:', cb.offsets, ' = the 4 nearest neighbours, found by the test')
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 6. Step 3: which symmetries hold (rotation and mirror matrices)

**Origin:** the centre atom of each pattern. Neighbour positions are steps from it, written as
(row step, column step): right = (0, 1), up = (−1, 0), and so on.

**Symmetries are 2×2 matrices acting on those steps.** For example, the 90° rotation
$\begin{pmatrix}0&-1\\1&0\end{pmatrix}$ moves "right" to "up". The candidates are *not assumed*: we try every integer
matrix with entries in {−1, 0, 1} and keep those that preserve the **measured** grid lengths and
angles. A square grid gives the 8 below; a rectangular grid would give only 4.

**The test for one matrix.** If the symmetry is real, every pattern and its rotated copy occur
about equally often. We measure the total mismatch. To learn how large a purely random mismatch is,
we cut the image into 8×8-atom tiles, randomly rotate some of them, and recompute the mismatch 2,000 times.
A real mismatch much larger than those random ones means the symmetry is **rejected**.
""")
code(r"""
names = {(1,0,0,1): 'identity', (0,-1,1,0): 'rotate 90', (-1,0,0,-1): 'rotate 180', (0,1,-1,0): 'rotate 270',
         (1,0,0,-1): 'mirror left-right', (-1,0,0,1): 'mirror up-down', (0,1,1,0): 'mirror diagonal',
         (0,-1,-1,0): 'mirror anti-diagonal'}
s_iso, _ = kawasaki_mc(w0=0.55, seed=21)
s_ani, _ = kawasaki_mc(w0=0.3, dwx=0.5, seed=21)          # x-bonds stronger than y-bonds
print(f"{'symmetry':22s} {'matrix':18s} {'p (isotropic)':>14s} {'p (anisotropic)':>16s}")
for M in d4_matrices():
    key = tuple(M.ravel())
    p1 = symmetry_test(s_iso, NN, M, n_perm=2000); p2 = symmetry_test(s_ani, NN, M, n_perm=2000)
    print(f"{names[key]:22s} {str(M.tolist()):18s} {p1:14.4f} {p2:16.4f}")
print('\nrule: accept if p > 0.05/7 = 0.007.  In the anisotropic sample the 4 matrices that swap x and y are rejected.')
""")
md(r"""
**Merging.** Each pattern is merged with all its copies under the *accepted* matrices:
* all 8 accepted: 32 patterns → **12 types** (exactly the physics answer);
* only 4 accepted (x and y differ): 32 → **18 types**, so horizontal and vertical arrangements stay separate.
""")
code(r"""
print('auto codebook, isotropic sample  :', AutoCodebook().fit(s_iso).n_bins, 'types')
print('auto codebook, anisotropic sample:', AutoCodebook().fit(s_ani).n_bins, 'types')
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 7. Step 4: fit $w_0$, with error bars

We count the learned pattern types and match them against the library, as in Section 3. To get an
**error bar** we use the notebook's finite-area method: cut the image into 3×3 blocks, fit each block
separately, and take the spread. The error of the full-image estimate is roughly
(spread of the blocks) / √9.

The library images are rendered with the same noise and passed through the same detector as the target,
so classification mistakes happen equally on both sides and largely cancel.
""")
code(r"""
lib_auto = lib.histograms(cb.histogram, 'det')
est, s2 = fit_params(cb.histogram(labels), lib_auto, lib.grid)
blocks, se = block_uncertainty(labels, cb.histogram, lib_auto, lib.grid)
print(f'w0 = {est[0]:.3f} +/- {se[0]:.3f}   (true 0.55)')
plt.figure(figsize=(5, 3)); plt.hist(blocks[:, 0], bins=8, color='gray')
plt.axvline(0.55, color='k', ls='--', label='true'); plt.axvline(est[0], color='tab:orange', lw=2, label='full image')
plt.xlabel('w0 estimated from one block'); plt.legend(); plt.title('the 9 block estimates'); plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 8. New physics: where the fixed 12-pattern answer fails

**Diagonal neighbours interact** ($w_1\neq0$). The 12 physics patterns do not contain the diagonals, so surfaces
with different $w_1$ can give similar counts, and the fit confuses $w_0$ with $w_1$. Our neighbour test
**adds the diagonals by itself** (102 types) when the effect is strong enough to see in one image.
In the 5-image check below this happens in 4 of 5 images. The miss is an honest power limit.

**x and y behave differently** ($\delta w_x\neq0$). The 12 patterns merge horizontal and vertical
arrangements *by assumption*, so the difference is invisible to them. Our symmetry test **notices
and keeps them apart** (18 types).
""")
code(r"""
# 5 independent images per case (no cherry-picking): what does the method find each time?
for title, p in [('diagonals  w0=0.4, w1=0.3 ', dict(w0=0.4, w1=0.3)), ('anisotropy w0=0.3, dwx=0.5', dict(w0=0.3, dwx=0.5)),
                 ('normal     w0=0.55        ', dict(w0=0.55))]:
    found = []
    for seed in range(11, 16):
        t2 = make_sample_set(p, seed, keep_images=False)[-1]
        a2 = AutoCodebook(); c2 = a2.fit(t2['det'])
        found.append(f'{len(c2.offsets)} nbrs/{len(a2.group_)} sym/{c2.n_bins} types')
    print(title, '->', ' | '.join(found))
print('\n8 nbrs = diagonals added;  4 sym (18 types) = x and y kept apart;  4 nbrs/8 sym/12 types = the physics answer')
""")
md(r"""
The full benchmark with 2-parameter fits (24 and 18 test images) is in `docs/RESULTS.md`. The pictures
below come from `scripts/demo.py`.
""")
code(r"""
for f in ['demo_nnn.png', 'demo_aniso.png']:
    display(Image(os.path.join('..', 'figures', f), width=900))
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 9. A neural-network alternative

To answer the question "is this really learning?", we also trained a small convolutional
network (`isingdesc/neural.py`, about 25k weights, ~15 min on a laptop CPU):

* **Input:** the raw STM image. **Output:** for each atom site, a soft assignment to 12 learned "pattern
  types". Their average over the image is a 12-number histogram, a **learned codebook**.
* **No symmetry and no neighbourhood are built in.** Each site's "view" is 5×5 atoms wide, so the network
  could use diagonals or anything else it finds useful.
* **Training:** a small head must predict $w_0$ from the histogram, using simulated images at random
  $w_0$ (with seeds different from the test images). The training pushes the 12 types toward
  whatever helps tell $w_0$ apart.
* **Using it:** either (a) read $w_0$ straight from the head ("direct"), or (b) use the histogram like
  any other descriptor, with the same library fit ("soft codebook + fit").

**Difference from our statistical method:** the network needs training simulations of the model
family, meaning it must be told which parameters vary. The statistical method looks at one image
and needs no training. Both use the library for the final fit.

**What the figure below shows:** the learned types follow the domains, but they are hard to name.
The network also invented a special type for the image border (an edge effect of the convolutions).
Compare this with Section 2, where every pattern type of our method can be drawn and named.
""")
code(r"""
path = os.path.join('..', 'results', 'models', 'nn.pt')
if os.path.exists(path):
    from isingdesc.neural import NeuralCodebook
    net = NeuralCodebook.load(path)
    A = net.site_assignments(img)                     # (12, 48, 48)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].imshow(target['true'], cmap=SE_TE, interpolation='nearest'); ax[0].set_title('true atoms'); ax[0].axis('off')
    ax[1].imshow(A.argmax(0), cmap='tab20', interpolation='nearest'); ax[1].set_title('network: most likely learned type per site'); ax[1].axis('off')
    for k, w in enumerate([0.1, 0.55, 1.0]):
        t3 = make_sample_set(dict(w0=w), 77, keep_images=True, detect=False)[-1]
        ax[2].bar(np.arange(12) + (k - 1) * 0.27, net.histogram(t3['image'].astype(float)), width=0.27, label=f'w0 = {w}')
    ax[2].set(title='learned histogram changes with w0', xlabel='learned type', xticks=range(12)); ax[2].legend()
    plt.tight_layout(); plt.show()
    print('network direct estimate for the target image: w0 =', np.round(net.predict(img), 3), '(true 0.55)')
else:
    print('train the model first: python scripts/run_experiments.py --only nn --methods nn_direct nn_codebook')
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 10. Benchmark summary

All numbers come from `scripts/run_experiments.py` (independent test images, fixed seeds). "Error" is the
RMSE of the estimate in units of $k_BT$. $w_0$ spans 0–1.2, so 0.027 is about 2 % of the range.
""")
code(r"""
LBL = {'physics12_true': 'physics-12 (true atoms)', 'physics12_img': 'physics-12 (image)', 'kmeans12_img': 'k-means-12 (notebook)',
       'expert102_img': 'expert NN+NNN (told)', 'auto_img': 'OURS: auto codebook', 'auto_ms_img': 'OURS: auto + model selection',
       'nn_direct': 'neural net, direct', 'nn_codebook': 'neural soft codebook + fit',
       'auto_pool_img': 'OURS: auto + pooled shells', 'auto_suff_img': 'OURS: auto + sufficient stats',
       'ce_cv_img': 'cluster expansion + CV', 'pl_img': 'pseudo-likelihood (inverse Ising)'}
def table(name, params):
    p = os.path.join('..', 'results', name + '.json')
    if not os.path.exists(p): return
    S = json.load(open(p))['summary']
    print(f'--- {name}: RMSE of ' + ', '.join(params))
    for m, v in S.items():
        extra = f"   (error bar covers truth in {100 * v['coverage_2se']:.0f}% of images)" if 'coverage_2se' in v else ''
        print(f"  {LBL.get(m, m):32s}" + ''.join(f"{v[q]['rmse']:8.3f}" for q in params) + extra)
table('nn', ['w0']); table('nnn', ['w0', 'w1']); table('aniso', ['w0', 'dwx'])
table('k3', ['w0']); table('k3nnn', ['w0', 'w1'])
p = os.path.join('..', 'results', 'noise.json')
if os.path.exists(p):
    N = json.load(open(p))['by_noise']
    print('--- noise: RMSE of w0 at image noise', list(N))
    for m in N[list(N)[0]]['summary']:
        print(f"  {LBL.get(m, m):32s}" + ''.join(f"{N[k]['summary'][m]['w0']['rmse']:8.3f}" for k in N))
""")
code(r"""
for f in ['summary_rmse.png', 'nn_recovery.png', 'noise.png', 'distinguishability.png', 'nnn_recovery.png',
          'aniso_recovery.png']:
    display(Image(os.path.join('..', 'figures', f), width=950))
""")

# ---------------------------------------------------------------------------------------------
md(r"""
## 11. Summary, limitations, next steps

**Main message.** From one image alone, our method **rediscovers the textbook 12-pattern descriptor**
(28 of 28 test images), with the same accuracy. It **adapts automatically when the physics changes**:
it adds diagonal neighbours, or keeps x and y apart, exactly where the fixed 12-pattern answer fails.
It is fast (0.06 s per image), needs no training, and every decision it makes is an explicit, checkable
statistical test.

**How it compares**
* k-means (the notebook's automatic baseline) groups pixels by noise and brightness. It is 3× less accurate
  and collapses on noisy images.
* The **neural soft codebook is the most accurate method on the hard tests**. It ties with our method on the normal
  case and at moderate noise (0.029 vs 0.027), and it is better on very noisy images (0.038 vs 0.061 at noise 0.5), with diagonals
  (0.048 / 0.044 vs 0.053 / 0.055) and with anisotropy (0.039 / 0.061 vs 0.057 / 0.108).
* The price: it must be **trained** on simulations of the model family, so it has to be told which parameters
  vary (~15 min per family on a laptop CPU). Its 12 types are not interpretable, and it does not tell you
  *what* changed in the physics. Our statistical method needs no training, works on a single image, and
  states explicitly which neighbours and symmetries the data supports.
* **The two are complementary.** Use the statistical method to *discover* the structure (which interactions
  exist, which symmetries hold), then the network for the most *precise* numbers within that model.
* **Methods from the literature.** Pseudo-likelihood ("inverse Ising") needs no simulations and is the best on
  diagonal couplings (0.036 vs the expert's 0.043). It trusts every Se/Te decision, though, so it fails on noisy
  images (0.38 at noise 0.5) and with 3 species. Cluster expansion is solid everywhere but never the best.
* **Three species.** The same pipeline finds the 63-type codebook in 27/28 images and matches the physics
  codebook (0.030). The hand-made 2862-type NN+NNN codebook is 3.5× worse: too many types for one image.

**Limitations**
* Weak extra couplings (diagonal $|w_1|\lesssim0.15$, anisotropy $\lesssim0.2$) are usually missed in one 48×48
  image; larger images or several images would fix this.
* With 3 species, 4 % of atoms are read wrong, and diagonal couplings are found in only 3/24 images (11/24 with
  pooled shells).
* Above $w_0\approx0.88$ the simulation does not reach equilibrium, so estimates there are relative to the
  simulation protocol.
* At high image noise (≥ 0.3) misclassified atoms occasionally make the test add extra neighbours.

**Next steps:** combine several images (more power for weak couplings), use soft species probabilities
instead of hard labels, and apply the method to real STM data.
""")

nb = nbf.v4.new_notebook(); nb['cells'] = cells
nb['metadata']['kernelspec'] = dict(name='python3', display_name='Python 3', language='python')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--execute', action='store_true'); a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, 'notebooks'), exist_ok=True)
    out = os.path.join(ROOT, 'notebooks', 'walkthrough.ipynb')
    if a.execute:
        from nbclient import NotebookClient
        NotebookClient(nb, timeout=1800, kernel_name='python3',
                       resources={'metadata': {'path': os.path.join(ROOT, 'notebooks')}}).execute()
    nbf.write(nb, out); print('wrote', out)
