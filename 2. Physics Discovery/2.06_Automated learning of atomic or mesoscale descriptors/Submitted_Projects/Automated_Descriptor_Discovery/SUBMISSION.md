# Submission: Challenge 2.6, Automated learning of atomic or mesoscale descriptors

**Event:** ML for Microscopy Hackathon 3 (15–17 December 2026)
**Challenge:** 2.6, R. Vasudevan (ORNL), Notebook 1: Ising-type FeSe$_x$Te$_{1-x}$ STM model
**Author:** Hamza Zerdoumi (Theory of Magnetic Materials Group, TU Darmstadt) · **Code:** https://github.com/Hamza-Zerdoumi/auto-descriptor-discovery-stm

## Abstract
We present a method that **learns the descriptor (codebook) of an atomically resolved image from the image
itself**, with no training and no symmetry or neighbourhood imposed in advance. It works in four steps:
1. It detects the lattice and atomic species without supervision.
2. It discovers which neighbours carry information, with conditional-independence (Cochran–Mantel–Haenszel) tests.
3. It discovers which rotations and mirrors the data obeys, with randomisation tests of lattice symmetry matrices.
4. It builds the codebook as the orbits of the discovered neighbourhood under the discovered symmetry group. Model
   parameters are estimated by statistical distance to a simulation library, with 9-block error bars.

**Results.**
* **Normal model.** On the notebook's model it rediscovers the textbook 12-configuration codebook in 28/28 images and
  matches its accuracy. It is 3× more accurate than the notebook's k-means baseline, and about 8× at high noise.
* **New physics.** It adapts automatically: it grows to the 102-type NN+NNN codebook with diagonal interactions,
  rejects the x↔y symmetries of an anisotropic surface (halving the error on the anisotropy with model selection),
  and finds the 63-type codebook for a 3-species surface.
* **Second solution.** We also built a neural soft codebook (a small CNN trained in ~15 min on a laptop): more precise on hard
  tests, but it must be told the model family and is not interpretable.
* **Benchmark.** We compare both with pseudo-likelihood "inverse Ising" and cluster
  expansion, and report where each one wins.

## How the expected outputs are met

| expected output (challenge README) | what we deliver | evidence |
|---|---|---|
| computationally efficient method that accepts images as input | image → lattice → codebook in 0.6 s per image on a laptop CPU; no GPU, no training | `results/timing.json`, README "Cost" |
| competitive with traditional physics-based descriptors | equal to physics-12 on its own model (RMSE 0.027 vs 0.027; d′ 2.17 vs 2.17) | `docs/RESULTS.md` §1–3 |
| learns without imposing physics a priori (e.g. symmetry) in new situations (e.g. NNN) | discovers neighbourhood and symmetry: 102 types with NNN, 18 types (D2) with anisotropy, 63 types with 3 species | `docs/RESULTS.md` §5, 6, 6d, 7 |
| performance gauged by distinguishability across Ising parameters | d′ for $w_0$ vs $w_0+0.1$, plus parameter-recovery RMSE on independent images | `figures/distinguishability.png`, `figures/summary_rmse.png` |

## Where to look

| for | open |
|---|---|
| a 5-minute overview | `README.md` |
| the 2-page report | `docs/report.pdf` |
| a runnable walkthrough | `notebooks/walkthrough.ipynb` |
| all numbers and comparisons | `docs/RESULTS.md` |
| derivations | `docs/THEORY.md` |

## Reproduce

```bash
git clone https://github.com/Hamza-Zerdoumi/auto-descriptor-discovery-stm.git && cd auto-descriptor-discovery-stm
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests                  # 8 tests, ~5 s
python scripts/demo.py                     # one image, every decision printed
python scripts/run_experiments.py --quick  # reduced benchmark, ~40 min (incl. training small neural nets)
python scripts/run_experiments.py          # full benchmark, ~2.5 h on a laptop CPU
```

No external data is needed: as in the challenge notebook, all images are simulated with fixed seeds.

## Limitations
* **No real STM data.** None was provided, so everything is tested on simulations.
* **Weak couplings.** A single 48×48 image does not reliably reveal weak extra couplings
  ($|w_1|\lesssim0.15$, $\delta w_x\lesssim0.2$).
* **Trade-off with the neural network.** It is more accurate on the hard tests, but it needs training on the right
  model family and cannot name what it learned.
