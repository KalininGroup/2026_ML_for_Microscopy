# Let the image choose its own descriptor
### Automated descriptor learning from STM images of lattice models

**Author:** Hamza Zerdoumi, Theory of Magnetic Materials Group, TU Darmstadt

Solution to **ML for Microscopy Hackathon 3 (2026), challenge 2.6: "Automated learning of atomic or
mesoscale descriptors"** (R. Vasudevan, ORNL; [challenge repo](https://github.com/ramav87/Microscopy-Hackathon-2026)),
Notebook 1: the Ising-type FeSe$_x$Te$_{1-x}$ surface model.



> **Challenge.** Learn descriptors from atomically resolved images that are competitive with the
> textbook physics codebook (12 symmetry-distinct NN configurations), *without imposing physics
> a priori*, and that still work in new situations such as next-nearest-neighbour interactions.
> Performance is judged by how well the descriptor distinguishes Ising parameters.

## The idea in one paragraph
A histogram of local configurations is a **sufficient statistic** for every parameter of a Gibbs
model if the configuration window contains the site's **Markov blanket**. Patterns can be merged into
orbits without losing information **only under symmetries that the data actually has** (proof in
[`docs/THEORY.md`](docs/THEORY.md) §3). So instead of hand-designing the codebook, we *infer* both
ingredients from the image:

```
STM image ─► lattice + species (autocorrelation, matched filter, BIC-selected Gaussian mixture; no labels)
          ─► Markov blanket   (greedy Cochran–Mantel–Haenszel conditional-independence tests,
                               block-robust variance, IAMB shrink phase)
          ─► symmetry group   (tile-randomisation tests of every isometry of the detected lattice)
          ─► codebook          = orbits of blanket patterns under the accepted group
          ─► parameters        (statistical distance to a simulation library, quadratic refinement)
```

On the notebook model the pipeline **rediscovers the 12-bin physics codebook in 28/28 images**,
without being told the neighbourhood, the symmetry or the range. With NNN interactions it
**grows to the 102-bin NN+NNN codebook**. With x/y anisotropy it **drops the symmetries the data
violates** (18 bins, D2) and halves the physics-codebook error on the anisotropy.

**New here?** Read the 2-page report [`docs/report.pdf`](docs/report.pdf), then run the walkthrough notebook
[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb). The submission summary is [`SUBMISSION.md`](SUBMISSION.md).

## Headline results (`docs/RESULTS.md` for everything)

RMSE of the estimated parameters on independent test images (units of $k_BT$; lower is better; **bold** = best).

| experiment | physics-12 (image) | k-means-12 (notebook) | **ours ①: statistical tests (no training)** | best variant of ① | pseudo-likelihood ℓ1 (no library) | **ours ②: neural network (trained)** |
|---|---|---|---|---|---|---|
| NN model (28 images): $w_0$ | 0.027 | 0.083 | 0.027 | **0.025** (sufficient stats) | 0.077 | 0.029 |
| noise σ = 0.5: $w_0$ | 0.054 | 0.519 | 0.061 | 0.061 (sufficient stats) | 0.382 | **0.038** |
| NN+NNN (24 images): $w_0$ / $w_1$ | 0.075 / 0.057 | 0.129 / 0.107 | 0.053 / 0.055 | 0.056 / 0.056 (pooled shells) | **0.036** / 0.045 | 0.048 / 0.044 (expert, told the answer: 0.043 / **0.043**) |
| anisotropic (18 images): $w_0$ / $\delta w_x$ | 0.090 / 0.206 | – | 0.069 / 0.162 | 0.057 / 0.108 (model selection) | 0.062 / 0.078 | **0.039 / 0.061** |
| 3 species, NN (28 images): $w_0$ | 0.030 (63 bins) | – | 0.030 | 0.034 (sufficient stats) | 0.178 | **0.030** |
| 3 species, NN+NNN (24 images): $w_0$ / $w_1$ | **0.048** / 0.049 | – | 0.056 / 0.048 | 0.068 / 0.088 (sufficient stats) | 0.075 / **0.039** | 0.049 / 0.051 (expert 2862 bins: 0.172 / 0.091) |
| distinguishability d′ ($w_0$ vs $w_0+0.1$) | 2.17 | 0.90 | 2.17 | – | – | **2.24** |

* **Error bars.** The notebook's 9-block error bars are implemented (`inference.block_uncertainty`). The ±2σ
  interval contains the true $w_0$ in 96 % of the test images.
* **Cost.** Learning the auto codebook takes 0.06 s per image (+0.5 s lattice detection) and needs no training.
  k-means takes 2.6 s per image. The neural network needs ~15 min of CPU training per model family.
* **Three kinds of method, three strengths.**
  * The statistical method **discovers the physics** (which neighbours interact, which symmetries hold) from one
    image, with no training, and every pattern type can be named.
  * The neural soft codebook is the most **accurate** under high noise and anisotropy, once trained on simulations
    of the right model family. It has to be told that family, and its types cannot be named.
  * Pseudo-likelihood ("inverse Ising") needs **no simulations at all**. It is the best on diagonal couplings, but it
    trusts every Se/Te decision, so it breaks down at high noise and with 3 species.
* **More than two species.** Everything works for $K$ species (base-$K$ pattern codes, a generalised CMH test with
  $(K-1)^2$ degrees of freedom). With 3 species the pipeline finds the 63-bin codebook in 27/28 images.
  Hand-built large codebooks fail here: the expert NN+NNN codebook has 2862 bins, most of them empty in one image,
  and is 3.5× worse than physics-12.

![summary](figures/summary_rmse.png)
![demo, anisotropic](figures/demo_aniso.png)

## Reproduce

```bash
git clone https://github.com/Hamza-Zerdoumi/auto-descriptor-discovery-stm.git && cd auto-descriptor-discovery-stm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # pinned versions used for the reported numbers
pip install -e .                         # optional: makes `import isingdesc` work anywhere

python -m pytest -q tests                # 8 correctness tests (~15 s), incl. exact enumeration of the MC
python scripts/make_notebook.py --execute  # build + run notebooks/walkthrough.ipynb (~1 min; needs results/)
python scripts/demo.py                   # one image, every decision printed; figures/demo_nn.png
python scripts/demo.py --w0 0.4 --w1 0.3 # NNN: the codebook grows to 102 bins
python scripts/demo.py --w0 0.3 --dwx 0.5# anisotropy: x<->y symmetries rejected, 18 bins
python scripts/run_experiments.py        # full benchmark behind every number (~2.5 h on a laptop CPU)
```

* **Determinism.** Every random number is seeded, so re-running gives identical `results/*.json` on the same
  software stack.
* **Software used.** Python 3.12, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, numba 0.68.1, torch 2.16.0 (CPU build). CPU only, no GPU.
  Install torch with `pip install torch --index-url https://download.pytorch.org/whl/cpu`.
* **Neural determinism.** The neural models are seeded, but multi-threaded CPU training can differ in the last digits between machines.
  The trained weights used for the reported numbers are in `results/models/`.
* **Data.** No external data is needed. Everything is simulated, exactly as in the challenge notebook.

## Repository layout
```
isingdesc/
  simulate.py         numba Kawasaki MC; NN (w0), NNN (w1), x-anisotropy (dwx); K species
  render.py           STM image model of the notebook (identical form, ~100x faster)
  lattice.py          unsupervised image -> lattice of species
  codebooks.py        base-K pattern codes, orbit codebooks, physics-12 and expert-102 references
  discovery.py        Markov-blanket (CMH / generalised CMH + IAMB, pooled shells) and symmetry discovery
  estimators.py       sufficient statistics, cluster expansion + CV, pseudo-likelihood (inverse Ising)
  kmeans_baseline.py  notebook k-means window codebook (pycroscopy windowing re-implemented)
  inference.py        simulation library, statistical distance, parameter fit, 9-block error bars
  neural.py           solution 2: neural soft codebook (PyTorch, CPU)
  methods.py          uniform wrappers for all compared methods
scripts/run_experiments.py   all benchmarks -> results/*.json, figures/*.png
scripts/demo.py              single-image walkthrough
scripts/make_notebook.py     builds notebooks/walkthrough.ipynb
tests/test_core.py           correctness tests
docs/THEORY.md               derivations (sufficiency, CMH, symmetry test, Fisher-Rao, Burnside, section 8: extensions)
docs/report.pdf              2-page report
docs/RESULTS.md              all results and comparisons
results/  figures/           outputs of the runs reported here (results/logs: run logs; results/models: trained networks)
```

## Using it on your own image
```python
from isingdesc.lattice import image_to_lattice
from isingdesc.discovery import AutoCodebook
labels, info = image_to_lattice(img)          # img: 2-D float array
ac = AutoCodebook(); cb = ac.fit(labels)
print(cb.offsets, len(ac.group_), cb.n_bins)  # discovered neighbourhood, symmetry, codebook size
hist = cb.histogram(labels)                   # the descriptor
```
To estimate parameters, build an `inference.Library` over your model's parameter grid and call
`inference.fit_params(hist, lib.histograms(cb.histogram), lib.grid)`.

## Notes on fidelity to the notebook
* **Simulation and rendering.** The Hamiltonian, Kawasaki moves, composition, lattice size, MC protocol and image model are those of
  `13_00_Knowledge_Extraction_FeSeTe.ipynb`.
* **What we re-implemented.** The pure-Python loops were replaced by numba and by an FFT convolution. pycroscopy's `ImageWindowing`
  is re-implemented as a strided window view: 24 px windows with an 8 px step.
* **Fairer physics baseline.** The notebook scores the physics codebook on the *true* lattice. We report that number and also the
  fair image-based version.
* **Fitting.** The notebook picks the grid minimum. We refine it with a local quadratic fit of $s^2$, justified in
  THEORY §6.1, for every method alike.

## References
* L. Vlcek et al., *Knowledge extraction from atomically resolved images*, ACS Nano 11, 10313 (2017).
* I. Tsamardinos, C. Aliferis, A. Statnikov, *Algorithms for large scale Markov blanket discovery*, FLAIRS (2003).
* N. Mantel, W. Haenszel, J. Natl. Cancer Inst. 22, 719 (1959).
* J. Besag, *Statistical analysis of non-lattice data*, The Statistician 24, 179 (1975) (pseudo-likelihood).
* P. Ravikumar, M. Wainwright, J. Lafferty, *High-dimensional Ising model selection using ℓ1-regularized logistic regression*, Ann. Stat. 38, 1287 (2010).
* J. M. Sanchez, F. Ducastelle, D. Gratias, *Generalized cluster description of multicomponent systems*, Physica A 128, 334 (1984).
* W. K. Wootters, *Statistical distance and Hilbert space*, Phys. Rev. D 23, 357 (1981).
* L. Onsager, Phys. Rev. 65, 117 (1944).
