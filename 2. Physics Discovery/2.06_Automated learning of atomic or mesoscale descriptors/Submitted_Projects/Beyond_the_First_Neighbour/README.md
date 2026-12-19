# Microscopy Hackathon 2026
## Beyond the First Neighbour: How Far Must a Learned Descriptor Look?
**Ehtesham Anwar and Soham Pal**

*Challenge 2.6: Automated learning of atomic or mesoscale descriptors*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anwarehtesham/Team-Disorder-Beyond-the-first-neighbor-/blob/main/notebooks/Which_Neighbours_Matter_Colab.ipynb)

- **2-page summary:** [Beyond_the_First_Neighbour.pdf](Beyond_the_First_Neighbour.pdf)
- **~2-minute video:** *(https://youtu.be/YmsvbZj-s9Y)*
- **Run it yourself:** click the Colab badge above (no downloads or uploads needed)

**How far from an atom should we look to measure an interaction?** We tested this on simulated scanning tunnelling microscopy (STM) images. When atoms a knight’s move apart interacted, extending the descriptor from one lattice step to two raised accuracy from **52% to 86%** for identifying the sign of that interaction. A third step brought accuracy to 87%.

We then asked when a descriptor learned on one set of images can be reused.

- **Different interacting neighbours.** Switching between diagonal and knight’s-move interactions reduced accuracy to 53–58%. Refitting the descriptor on unlabelled images of the new system restored it to 91–95%.
- **Same neighbours, noisier images.** In the [noise validation](#noise-validation), replacing a hard cutoff with soft weights raised knight’s-move accuracy from **73.3% to 84.1%** at σ = 0.30. When we knew the noise level, updating only the reference simulations performed about as well as refitting the descriptor.

## What can a first-neighbour cross see?

Inferring interactions from arrangements of atoms is an inverse Ising problem [1, 3]. The physics-based descriptor in Challenge 2.6 [2] counts patterns formed by a central atom and its four nearest neighbours. Grouping rotations and reflections gives 12 bins.

Two adjacent arms of that cross form a diagonal pair (1, 1). Opposite arms are two steps apart (2, 0). **No two sites in the cross form a knight’s move (2, 1).** Such an interaction can still change the pattern counts indirectly, through the atoms in between. We tested how much sensitivity we gain by measuring the pair directly.

## How we tested reach

We simulated two atom types on periodic 30 × 30 lattices. Swapping atoms kept the fraction of bright sites at 45%. The energy counted unlike pairs, weighted by a nearest-neighbour coupling and one hidden coupling. We varied which pairs the hidden coupling connected, rendered noisy STM images and reduced each registered atomic site to one amplitude using a mean spot profile learned from unlabelled images.

**Reach** is the largest displacement we allow along either lattice axis. At reach 2, the 5 × 5 window around each atom contains 24 neighbours. Counting opposite displacements together gives 12 distinct pair correlations. We choose the reach and include every offset within it, without specifying which ones interact.

For each coupling setting, we averaged the descriptors of labelled reference simulations. The nearest reference mean predicted whether the hidden coupling was negative, zero or positive. Chance accuracy was 33%.

| Hidden pair (row, column) | 12-bin cross | Reach 1 | Reach 2 | Reach 3 |
|---|---:|---:|---:|---:|
| Diagonal (1, 1) | 94% | **96%** | 94% | 92% |
| Knight’s move (2, 1) | 67% | 52% | **86%** | 87% |
| Long jump (3, 1) | 44% | 41% | 49% | **83%** |

These are mean accuracies over two seeds at Gaussian noise σ = 0.12 (experiment 2). Bold marks the first reach that includes each pair. For the long jump, accuracy stayed below 50% until reach 3.

## Which neighbours matter?

Pair correlations tell us how similar two sites look. A second question is how much one neighbour helps predict the centre **given all the others**. For each unlabelled image, we used ridge regression to predict each site from its 24 neighbours. When we switched on the knight’s-move interaction, the four distinct knight offsets accounted for **72% of the absolute change in regression weights**, compared with **52% of the change in pair correlations** (experiment 8).

To use that information for classification, we centred the regression weights across fitting images and applied singular value decomposition (SVD). Each resulting direction describes a combination of offsets whose weights vary together. We projected the pair correlations onto these directions. The original filter kept only directions that cleared a threshold estimated by shuffling sites within each image.

### Do learned directions transfer to a different interaction?

At σ = 0.12, directions learned on diagonal interactions scored 53% on knight’s moves (experiment 3). Refitting on unlabelled images with knight’s-move interactions raised that to 91%. In the reverse direction, accuracy rose from 58% to 95%.

At σ = 0.30, the same refit for knight’s moves scored **61 ± 16%** across the two original seeds, while the full set of pair correlations scored 79%. We repeated the experiment with more seeds to find out when the cutoff discarded useful information.

## Noise validation

Page 2 of the [report](Beyond_the_First_Neighbour.pdf) follows the diagonal and knight’s-move interactions separately across **31 Gaussian noise levels** from σ = 0 to 0.60 in steps of 0.02. We used 24 new seeds per family (22–45). Each seed supplied 54 unlabelled fitting images, 54 labelled references and 90 independent test images. We reused each lattice and scaled the same noise draw across levels.

### What went wrong with the cutoff?

At σ = 0.30, the hard filter kept just one direction in 17 of 24 knight fits. All 24 retained at least one direction, so a fallback for empty fits could not help at this noise level. At σ = 0.40, 13 fits retained no directions and the sweep used all pair correlations for those fits.

We replaced the keep-or-drop decision with a **soft weight**. For a singular value $s_k$, we multiply the projected coordinate by $s_k^2 / (s_k^2 + \tau^2)$. Both filters use the same threshold $\tau$, set to 1.25 times the 95th percentile of the largest singular value from 50 within-image shuffles. A direction exactly at the threshold now retains half its amplitude.

With both filters refitted at each level, the difference was small at low noise. At σ = 0.30, soft weighting improved both accuracy and consistency across the **24 new seeds**.

| Knight’s-move classification | Hard cutoff | Soft weighting |
|---|---:|---:|
| Mean accuracy at σ = 0.12 | 90.9% | 91.1% |
| Mean accuracy at σ = 0.30 | 73.3% | **84.1%** |
| Standard deviation across seeds at σ = 0.30 | 15.9 points | **3.8 points** |

Averaged over the 11 levels from σ = 0.30 to 0.50, soft weighting gained **7.86 percentage points** for knight’s moves (95% CI 5.50–10.35) and **6.50 points** for diagonals (4.55–8.43) over the hard cutoff with fallback.

### What needs updating when only noise changes?

We fitted the atomic template and soft filter at σ = 0.12. We then kept everything fixed, updated only the simulated reference means at the known test noise, or refitted the entire pipeline. The table gives mean accuracy over σ = 0.30–0.50.

| Hidden pair | Everything fixed | Only references updated | Full refit |
|---|---:|---:|---:|
| Knight’s move | 77.08% | **78.99%** | 78.30% |
| Diagonal | 79.04% | **83.59%** | 82.99% |

Updating the references gained 1.91 points for knight’s moves (95% CI 0.76–3.13) and 4.55 points for diagonals (3.19–6.05) over freezing everything. Both averages came within one percentage point of a full refit. **When the interaction geometry stays fixed and the noise level is known, start by matching the reference simulations to that noise.**

We computed the 95% confidence intervals with 10,000 paired bootstrap samples. Each draw kept a seed’s results together across methods and noise levels.

## The eight notebook experiments

The original notebook used two seeds and the hard cutoff for learned directions. The plots below show those runs. Where given, ± indicates the standard deviation across seeds. The separate 24-seed sweep above tests the soft filter.

<details>
<summary>1. How weak an interaction can we detect?</summary>

This test asks whether an interaction is present or absent (50% chance). Total strength is the magnitude per bond times the number of neighbours in the hidden class. At σ = 0.12, learned directions reached 80% detection accuracy for knight’s moves at a total strength of about 0.45. Pair correlations reached it at about 0.58. The 12 bins stayed below 80% through 1.0.

![Detection accuracy as diagonal and knight couplings increase](figures/fig_1_sensitivity.png)

</details>

<details>
<summary>2. How far should the descriptor reach?</summary>

At σ = 0.12, extending reach from 1 to 2 raised knight’s-move accuracy by 34 percentage points. The long jump gained the same amount when reach increased from 2 to 3.

![Accuracy by pair displacement and descriptor reach at two noise levels](figures/fig_2_window_reach.png)

</details>

<details>
<summary>3. Do learned directions transfer between interactions?</summary>

Both interactions fit inside reach 2. Even so, directions fitted to one geometry lost sensitivity to the other. The large variation after refitting at higher noise motivated the separate sweep.

![Frozen and refitted directions compared with the cross and full correlations](figures/fig_3_frozen_vs_refit.png)

</details>

<details>
<summary>4. How do the challenge baselines compare?</summary>

At σ = 0.12, the cross and reach-2 correlations tied for diagonals. For knight’s moves the difference was 19 percentage points. We fitted k-means once on unlabelled 3 × 3 atom windows and froze the codewords across test images. The challenge notebook refits k-means on each target image [2].

| Descriptor | Diagonal | Knight’s move |
|---|---:|---:|
| 12-bin cross | 94 ± 4% | 67 ± 4% |
| k-means, 12 codewords | 66 ± 1% | 42 ± 1% |
| k-means, 100 codewords | 72 ± 1% | 50 ± 2% |
| Reach-2 pair correlations | 94 ± 3% | 86 ± 1% |

![Classification accuracy for the cross, k-means, correlations and regression weights](figures/fig_4_baselines.png)

</details>

<details>
<summary>5. Can we estimate intermediate coupling strengths?</summary>

We withheld intermediate knight’s-move strengths from the ridge regression used to estimate couplings. Reach-2 correlations gave R² = 0.72 at σ = 0.12 and 0.59 at σ = 0.30. The 12 bins gave 0.35 and 0.18 respectively. This tests interpolation within the training range.

![Estimated versus true hidden couplings and R² at two noise levels](figures/fig_5_unseen_couplings.png)

</details>

<details>
<summary>6. Can the descriptor distinguish horizontal from vertical interactions?</summary>

Pair correlations identified the stronger axis in 100% of tests. The rotation-invariant bins scored 54%, close to chance. The mean horizontal and vertical regression weights were similar for equal couplings (0.115 and 0.104) and separated for unequal couplings (0.176 and 0.038).

![Axis classification and learned weights for equal and unequal couplings](figures/fig_6_symmetry.png)

</details>

<details>
<summary>7. How long does descriptor extraction take?</summary>

On the original benchmark machine, extracting reach-2 correlations from an image took 0.52 ms, compared with 0.58 ms for the cross and 6.3–7.3 ms for the k-means codebooks.

![Time per image for each descriptor](figures/fig_7_efficiency.png)

</details>

<details>
<summary>8. Where does the signal appear?</summary>

The four knight offsets make up one third of the 12 distinct offsets at reach 2. Their share of the absolute change in regression weights remained high at σ = 0.30 (66% versus 51% for correlations). We averaged over both signs of the hidden interaction.

![Spatial distribution of changes in correlations and regression weights](figures/fig_8_which_neighbours.png)

</details>

## Limits and next tests

The simulations assume a registered lattice, one hidden pair interaction at a time and additive Gaussian noise. The original experiments used coarse coupling grids and only two seeds, so small differences in those results deserve caution. The larger sweep tests noise changes within each interaction family. It leaves open how well the soft filter transfers between geometries.

On the challenge’s FeSeTe scans, we would need to account for uncertain atom positions and estimate noise from the images. Splitting a scan into regions could help quantify uncertainty [1]. Simulations with multiple simultaneous interactions or four-spin terms could test where a pair descriptor breaks down.

## How to run

All images are simulated in the code. The self-contained `notebooks/Which_Neighbours_Matter_Colab.ipynb` and `src/colab_all_in_one.py` run the eight original experiments. The separate noise sweep uses the saved counts below.

**In Colab.** Click the badge at the top, then *Runtime > Run all*. Allow 10–15 minutes for the default two seeds on Colab’s free CPU. For a quicker run, set `SEEDS = [0]` in the first code cell. The notebook reuses any completed seeds in `results/`.

**Locally.**
```bash

git clone https://github.com/anwarehtesham/Team-Disorder-Beyond-the-first-neighbor-.git
cd Team-Disorder-Beyond-the-first-neighbor-
pip install -r requirements.txt
python3 src/colab_all_in_one.py        # reuses the saved results/ and redraws every figure (a few seconds)
```
To rerun the eight experiments from scratch, move the saved `results/*.json` files to a backup directory first.

### Supplementary pilot validation

`src/beyond_first_shell.py` runs directly on the unchanged `src/pilot.py`. The three-seed run takes about three minutes. Add `--quick` for a 30-second check. Saved outputs are in `results/supplementary/` and `figures/supplementary_*.png`.

```bash
python3 src/beyond_first_shell.py --out results/supplementary
```

### Noise sweep and report

[Per-seed counts](results/noise_sweep.csv) give correct predictions out of 90. `matched` refits at each noise level, `frozen` keeps the model and references from σ = 0.12, and `recalibrated` updates only the references. `rank` counts the directions retained by the hard cutoff.

```bash
python3 src/noise_sweep.py  # summarize saved counts and paired intervals
python3 src/noise_sweep.py --simulate rerun.csv --workers 4  # optional fresh simulation
typst compile report.typ Beyond_the_First_Neighbour.pdf
```

The [editable source](report.typ) reads the saved counts and experiment 8 maps. The PDF was built with Typst 0.15.1 and Source Sans Pro. The original notebook and its saved outputs are unchanged.

## Repository structure
```
README.md
Beyond_the_First_Neighbour.pdf        2-page summary
report.typ                            editable report source
requirements.txt
notebooks/Which_Neighbours_Matter_Colab.ipynb   main notebook (8 experiments, plots)
src/colab_all_in_one.py               same code as one script
src/pilot.py                          feasibility pilot by Ehtesham Anwar (unchanged)
src/beyond_first_shell.py             supplementary validation built on pilot.py
src/noise_sweep.py                    noise validation and paired bootstrap
results/noise_sweep.csv               per-seed counts for the noise sweep
figures/                              fig_1 ... fig_8 (experiments), paper/ (original summary figures), supplementary_*.png
results/                              saved outputs of our run (JSON per seed, summary.csv, supplementary/)
```

## References
[1] Valleti, M., Vlcek, L., Ziatdinov, M., Vasudevan, R. K. and Kalinin, S. V. "Reconstruction and uncertainty quantification of lattice Hamiltonian model parameters from observations of microscopic degrees of freedom." *J. Appl. Phys.* 128, 214103 (2020).

[2] Vasudevan, R. K. "Challenge 2.6: Automated learning of atomic or mesoscale descriptors." Microscopy Hackathon 2026, challenge materials and FeSeTe notebook (2026).

[3] Nguyen, H. C., Zecchina, R. and Berg, J. "Inverse statistical problems: from the inverse Ising problem to data science." *Adv. Phys.* 66, 197-261 (2017).

## Credits

Rama K. Vasudevan (ORNL) provided the challenge and FeSeTe notebook [2]. The statistical-distance framework comes from Valleti et al. [1]. Ehtesham Anwar developed the pilot pipeline, original experiments, notebook and write-up. Soham Pal contributed the noise validation and report update.

The authors used Claude (Anthropic) and GPT-6.3 (OpenAI) to help develop parts of the code and write-up and ran and checked the experiments themselves.
