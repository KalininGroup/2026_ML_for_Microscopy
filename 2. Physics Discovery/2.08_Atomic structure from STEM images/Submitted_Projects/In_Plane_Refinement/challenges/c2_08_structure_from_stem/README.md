# 2.8 Atomic structure from STEM images

> **In one sentence:** from one simulated STEM image and the chemical formula (an input), we pick a known crystal type and fit its cell and in-plane positions to the image; the heights come from known crystals. On the official test set 348 of 352 structures match. The mean position error is 0.063 Å with the leaderboard's matching rules and 0.070 Å when our own cell size counts too (on the 343 crystals where this can be done; target: below 0.1 Å).

| | |
|---|---|
| Status | Solved on the organisers' data. Leaderboard files ready, not submitted |
| Answer files | [`submission/`](submission): the two leaderboard files for the 352 test crystals, structures (`...-rmse.csv.zip`) and lattice parameter *a* (`...-mae.csv.zip`) |
| Data | Simulated images of 2D crystals from the C2DB database: 3155 for training, 352 for the test ([dataset](https://huggingface.co/datasets/knc6/microscopygpt-c2db-stem)) |
| Please check first | Where would it fail to infer the heights of the atoms from known crystals? An image from above does not show them |
| Checked by a microscopist of the team | taking the heights from known crystals is fine; the main thing to consider is the lattice parameters (the spacing of the atoms) |

## The problem
A STEM image shows where the atoms are in the plane. A simulation needs the complete crystal: cell, elements and three coordinates per atom. Today an expert builds it by hand. The challenge asks for the cell side *a* within 0.3 Å and atom positions within 0.1 Å (RMSD, the typical distance between predicted and true atoms).

## What we did
1. **Lattice.** The shifts that leave the image unchanged give the cell, without any chemistry.
2. **Arrangement.** Training crystals with the same stoichiometry (for example AB2) are the candidates, with the elements of our formula on their sites. Each is turned into an image and compared with the real one.
3. **Refinement.** Cell and positions in the plane are fitted to the image.
4. **Choice.** A small learned model picks among the fitted candidates, from image misfit and chemical similarity.
5. **Heights.** All training crystals that look the same from above propose heights, from their bond lengths scaled by atomic size. A learned model weighs the proposals.
6. **Empty space.** The cell height includes vacuum above the layer. It is learned too.

To simulate an image we need to know how brightness grows with the atomic number Z. Our fit to the training images gives Z^1.91, with a probe made of two Gaussians. This is an effective value, not the law behind the images: the [public code of the generator](https://github.com/atomgptlab/atomgpt/blob/main/atomgpt/inverse_models/vision_dataset.py) uses Z^1.7 and a probe made of a Gaussian plus a Lorentzian. The other probe shape may explain the difference; we have not proved it. On real single layers no single exponent fits: the exponent is 1.7-1.9 from graphene to MoS2 and 1.3 from MoS2 to WS2 ([Yamashita 2018](https://doi.org/10.1038/s41598-018-30941-5)). A real microscope needs its own calibration.

We chose physics plus small models, not a large neural network, because the image can then be simulated and compared.

## Results
Official test set, 352 crystals. "Matched": pymatgen's structure matcher, with the leaderboard's tolerances, recognises the same structure. RMSD counts matched structures only. Low is good for errors.

| | Mean error on *a* | Matched | RMSD, mean / median | RMSD, leaderboard unit |
|---|---|---|---|---|
| **Ours** | **0.025 Å** | **98.9 %** | **0.063 / 0.031 Å** | **0.016** |
| No image: closest known crystal, scaled | 0.343 Å | 67.6 % | 0.420 / 0.249 Å | 0.103 |
| Ours, formula never seen in training (157) | 0.022 Å | 99.4 % | | 0.019 |
| Ours, formula also in training (195) | 0.028 Å | 98.5 % | | 0.014 |

![Example and errors](example.png)
*Left: a test image of GaS and the atoms we find (median quality; GaS was chosen because it is a real layered material, while most C2DB crystals are computed only and have never been made). Right: share of test crystals with an error below a given value. 309 of 352 (88 %) are below 0.1 Å.*

**Our scoring and the leaderboard's.** We ask for the right element on each site (`get_rms_dist`). The [leaderboard's program](https://github.com/usnistgov/jarvis_leaderboard/blob/main/jarvis_leaderboard/rebuild.py) calls a looser function that lets elements trade places (`get_rms_anonymous`). On our file it counts the same 348 crystals and gives 0.0161 instead of 0.0162.

**What both leave out.** The matcher compares positions as fractions of one common cell, so a wrong cell size costs nothing; switching off its volume scaling changes no error by more than 0.0003 Å (and loses 2 matches). We therefore also laid each of our cells on the true one, each with its own size (`own_size.py`, 343 crystals whose two cells hold the same atoms):

| Same 343 crystals | Mean | Median | Below 0.1 Å |
|---|---|---|---|
| Matcher, leaderboard's tolerances | 0.062 Å | 0.031 Å | 305 |
| Each structure in its own cell | **0.070 Å** | 0.031 Å | 290 |

Most of the difference is not cell size. In 10 crystals with a rectangular cell our atoms fit only if the two sides, 11-24 % different, are exchanged. The matcher allows that; the real error is 0.14-0.27 Å. In the one we looked at (Cl2Os2S2) the raised and lowered atoms alternate along the wrong side, which an image from above does not show.

## Why we believe it
- 350 training crystals were held out and never used as references. They give the same quality as the test set: RMSD 0.060 Å, 98.9 % matched.
- Formulas that never occur in training do about as well as the others, so the result is not a memory of the formula.
- The answers were scored again from the final files, with the leaderboard's matching settings.

One caution: an earlier version of the method had already been run on the test set (RMSD 0.126 Å, 346 matched). The final version was chosen on the held-out training crystals, and the earlier test errors were not used; still, this is the second look at the test set.

## Limits and open doubts
- **A new arrangement cannot be found.** The method starts from known crystals. If no training crystal has the stoichiometry and the arrangement, the answer is wrong. This matters most for a real discovery, and this dataset hardly tests it: 348 of the 352 test crystals have their arrangement, with the same or other elements, in the training data. Of the 4 others 3 match, with a mean error of 0.44 Å.
- **The formula is an input.** The dataset gives it; this is not an image-only method.
- **Part of the gain is not physics.** The height of the empty space is a convention of the database. Learning it lowered the validation error from 0.088 to 0.077 Å. An unknown crystal has no such convention.
- **The leaderboard unit flatters everyone.** It divides by the size of the cell per atom, vacuum included. We therefore quote Å as well.
- **The mean hides failures.** Four structures do not match at all (ScS2, ScTe2, PbO, ReCu2F6) and are not in the RMSD. The worst matched ones are off by 0.7-0.8 Å (GeCl2 0.82, SiS, OsF, ReAu2F6).
- **One answer is physically impossible.** In SiS we put Si and S 0.86 Å apart; the true crystal has no two atoms closer than 2.3 Å. Nothing in the method forbids this.
- **Five crystals got no answer from the image.** For them we submit the closest known crystal.
- **Simulated images only.** No drift, contamination, tilt or defects. Nothing was tried on a real image.

## How to run it
Put the two parquet files of the dataset in `data/2.08/data/` at the repository root. With Docker, in this folder:

```
docker build -t c208 .
docker run --rm -v "$PWD/../../data:/w/data:ro" -v "$PWD/../../outputs:/w/outputs" c208 16
```

or install `environment.yml` and run `./run.sh 16` (number of processes). The result is two files `outputs/2.08/AI-AtomGen-*.csv.zip`. The whole run took 51 minutes with 8 processes; the first 30 prepare the training data of step 4.

**Checked: one full run in the container, from empty outputs.** It ends without errors and gives the same quality, but not the same files:

| 352 test crystals | Files in `submission/` | New full run |
|---|---|---|
| Matched | 348 | 347 |
| RMSD, mean / median | 0.0628 / 0.0308 Å | 0.0626 / 0.0311 Å |
| Below 0.1 Å | 309 | 308 |
| RMSD, leaderboard unit | 0.0162 | 0.0161 |
| Mean error on *a* | 0.0254 Å | 0.0282 Å |

Ids and true structures are the same. 329 of the 352 predicted structures are identical (within 0.0001 Å) and 348 agree within 0.1 Å. One good answer is lost (CoS2, 0.04 Å in our files, not matched in the new run).

The cause is the small learned model of step 4. Its training examples are saved in the order in which the parallel processes finish, and for close calls the choice depends on this order. Changing only the order changes the chosen crystal for 8-16 of the 352. Tiny differences in the fits (2 of 2805 training crystals got another list of candidates) have an effect of the same size. With the saved inputs the choice is repeated exactly. So the last digit of our numbers is partly chance, and on *a* our files are on the lucky side: expect 0.025-0.028 Å. We hand in the files of the first run and did not pick between the two.

From saved answers, `export.py` gives the first table, `python own_size.py submission/AI-AtomGen-structure-c2db_stem-test-rmse.csv.zip` the second and `figure.py` the figure.

Validation on the held-out crystals: `solve.py val 16`, then `choose.py`, `transfer.py`, `final.py` with `val` (see the first lines of each file). The `look_*.py` files are the first explorations.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Challenge and dataset: K. Choudhary; his method, a vision-language model: [MicroscopyGPT, 2025](https://doi.org/10.1021/acs.jpclett.5c01257). It reports no mean test error, so we do not claim to beat it.
- [AutoMat, Yang et al. 2025](https://arxiv.org/abs/2505.12650) already uses the idea "known crystal as template, then refine". We keep many candidates and let the simulated image decide.
- Crystals: C2DB database. Matching: pymatgen. Element data: jarvis-tools.

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
