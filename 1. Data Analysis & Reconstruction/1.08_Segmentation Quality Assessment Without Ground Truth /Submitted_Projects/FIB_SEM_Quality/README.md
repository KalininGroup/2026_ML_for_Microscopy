# Segmentation quality assessment without ground truth

Challenge 1.8, Machine Learning for Microscopy Hackathon 3.

A per-candidate quality score `Q` for 2D segmentations that uses no ground
truth, no reference mask and no cohort statistics. It ranks the candidate
segmentations of an image, names the one most likely to be the human-corrected
mask, produces a per-tile suspicion map that says where a segmentation is not
supported by the image, and orders images for expert review.

## Headline, read this first

The frozen score **failed** on the real FIB-SEM data: top-1 0.219 at naming
the proofread mask against a chance of 0.250, n = 169 images. Two of its four
components did not fail: class contrast reaches 0.426 and reverse
classification 0.396, both more than four standard errors above chance. The
failure is in the equal-weight combination, and `results/real_component_spread.json`
says why: on real data the four candidates of an image are nearly the same mask
(`results/real_candidate_agreement.json`: each model candidate matches the
proofread one at a median Dice of 0.9873, n = 507, and the three differ among
themselves by a median of 0.0104 in that Dice), so each raw component varies far
more between images than between the candidates it must separate.

Nothing was retuned after the key was opened. The pre-registered rule was that
a real top-1 below chance is reported as a failure, and it is. Variants
measured after the key are in `results/real_variants.csv`, labelled as
hypotheses for the organisers' held-back set, not as results.

## How to run

Requirements: Python 3.12 with numpy, scipy, scikit-image, scikit-learn,
tifffile and matplotlib. CPU only; no GPU is used. Scripts are run with
`python3 -P`, which keeps the script's directory off `sys.path` so nothing is
imported out of a data folder. (`-I` would also drop the user site-packages
that hold scipy, scikit-image and scikit-learn on this machine.)

```bash
bash run_all.sh                    # planted-truth battery, about 8 minutes
bash run_all.sh /path/to/release   # also scores the real release, about 10 more
```

`/path/to/release` is the directory holding `labels.csv`, `key.csv` and the
`data/` tree unpacked from the Zenodo archive `data.zip`. Inspect it first
with `python3 -P src/preflight.py --labels <labels.csv> --root <dir>`, which
checks that the four per-slot copies of each image are identical and reports
shapes, dtypes and label values without opening the key.

Measured, not estimated. One candidate mask at `OMP_NUM_THREADS=3`: 0.54 s at
384 x 384, 1.05 s at 768 x 768, 2.20 s at 1152 x 1152. The real release is
1024 x 1536 and took 10.4 s per image of four candidates on one thread; all
169 images ran in 574 s wall as three shards of one thread each
(`src/score.py --shard k/n`). Everything here ran on one workstation CPU.
No number in this entry needed a cluster. A Slurm cluster was available and its
Python carries the same libraries, so the real 169-image run can be sent there
unchanged if the archive is large; nothing was uploaded to it.

## The score

`Q` is the equal-weight mean of four components, each in [0, 1], each with its
sign fixed before any data was scored:

| component | what it asks | sign |
|---|---|---|
| `bge` | do the predicted boundaries sit on image gradients? | + |
| `cnr` | does the labelling explain the intensity variation? | + |
| `rca` | can a cheap pixel classifier trained on this mask reproduce it on spatially held-out tiles? | + |
| `shp` | are the object sizes, fragmentation and boundary smoothness plausible? | + |

`cons`, the mean Dice agreement with the other candidates of the same image, is
computed and reported but is **not** inside `Q`. It was written down as a
secondary metric before any scoring, because three of the four candidates are model outputs, so a
consensus can be the models' shared error rather than the truth.

Degenerate and corrupt inputs are named and refused, never scored: empty mask,
single-class mask, noise mask, shape mismatch, non-finite image.

## Prior work

The `rca` component is inspired by reverse classification accuracy: V. V.
Valindria, I. Lavdas, W. Bai, K. Kamnitsas, E. O. Aboagye, A. G. Rockall, D.
Rueckert and B. Glocker, "Reverse Classification Accuracy: Predicting
Segmentation Performance in the Absence of Ground Truth", arXiv:1702.03407
(2017), noted on the arXiv page as accepted to appear in IEEE Transactions on
Medical Imaging 2017. Opened at <https://arxiv.org/abs/1702.03407>.

The difference matters and is stated here rather than buried: their method
trains a reverse classifier on the candidate segmentation and tests it against
a set of **reference images that have ground truth**. No such labelled atlas is
available in this challenge, so the test set here is **spatially held-out tiles
of the same image**. This measures whether the mask is learnable from local
image appearance. It is a weaker test than theirs and is not the same method.

## Data and licence

- Zenodo record 24786597, "Machine Learning for Microscopy Hackathon 3
  dataset: Ev..." (the title was supplied to this entry already truncated),
  2D cryo-plasma-FIB-SEM lamella milling images, 1024 x 1536 uint8, 4 or 5
  label values. Licence: CC BY 4.0. Files used: `labels.csv`, `data.csv`,
  `key.csv` and `data.zip` (1,072,167,412 bytes). The archive also holds
  `__MACOSX/` sidecar entries, which are excluded on unpacking.
- Zenodo records 24830753 (cryoET synaptic vesicles) and 24831145
  (synchrotron-CT placenta), both CC0, were not downloaded and were not used.
- All synthetic data in `data/planted/` is generated by `src/make_planted.py`
  in this repository and carries this repository's licence.

## Layout

```
run_all.sh              reproduces results/ and figures/
src/segqa.py            the score: components, validator, suspicion map
src/score.py            production entry point, index CSV in, scores CSV out
src/make_planted.py     synthetic images with planted truth and degradations
src/run_battery.py      controls P1-P5 with pass criteria and fail-ability
src/make_synth_key.py   planted roles into the release's key.csv format
src/triage_check.py     review-priority check against planted truth, no key
src/component_table.py  component ablation against planted truth, no key
src/preflight.py        inspect a real release before scoring it, no key
src/evaluate_key.py     the only script that opens a key; baselines; triage
src/real_variants.py    post-hoc combination variants, clearly labelled
src/component_spread.py within-image against between-image spread, no key
src/merge_shards.py     concatenate shard outputs with a duplicate check
src/figures.py          the four figures
results/                every number quoted anywhere comes from a file here
results/seed2/          the same battery on an independent re-draw of the data
figures/                fig1-fig4
SUMMARY.md, SUMMARY.pdf two pages
slides/deck.json        three slides, built to slides/segqa_1_8.pptx
LOG.md                  the working log, append-only
```

## Credits and AI-use statement

Built by Builder P of a virtual research team for this hackathon. The code,
the control battery and the text were written by Claude (Anthropic) under
human direction, working to the team's bootloops protocols: planted truth
before real data, independence bookkeeping for the held-out key, an acceptance
gate before any result is called done. Every number in `SUMMARY.md` and in the
slides is traceable to a file in `results/`. The prior-work citation was
checked against the arXiv page, which was opened.
