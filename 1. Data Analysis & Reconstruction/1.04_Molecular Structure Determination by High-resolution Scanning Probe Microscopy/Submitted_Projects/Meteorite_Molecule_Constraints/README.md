# Constrained molecular structure assignment from HR-AFM plus FT-ICR mass spectrometry

Entry for Challenge 1.4, "Molecular Structure Determination by High-resolution
Scanning Probe Microscopy", ML for Microscopy Hackathon 3.

## What this is

The sample is soluble organic matter extracted from the Murchison and Aguas
Zarcas meteorites. Two independent measurements exist on the same material:
single-molecule HR-AFM images, and 21 T FT-ICR mass spectra that give the
molecular formulas actually present. We use the second to turn the first into a
**ranked shortlist with a stated reduction factor**, rather than guessing a
single structure.

The link between them is the double-bond equivalent. DBE counts rings plus pi
bonds; an AFM image of a flat-lying molecule shows the rings directly. So:

* the image bounds the carbon skeleton (ring count, core carbons, side groups),
* the measured formula list bounds the composition,
* DBE connects the two, one-sidedly and rigorously (DBE can only exceed what
  the visible rings require, never fall below it).

We never generate formulas. We only remove formulas from the measured list that
the image excludes. That is what makes the reduction factor mean something.

## Headline results

| result | number | n |
|---|---|---|
| control battery passed before real data | 19 / 19 checks | 6 plants, 5 corruptions, 2 nulls |
| ring count recovered on clean simulated plants | 6 / 6 exact | 6 molecules |
| ring-core carbon count recovered on plants | 6 / 6 exact | 6 molecules |
| planted true formula retained in shortlist | 6 / 6 | 6 molecules |
| shortlist for a planted pyrene | 50,080 -> 15 formulas (3,338x) | 1 |
| **empty substrate frame, no molecule at all** | **up to 173 rings extracted** | 1 frame |
| **plants through the same preprocessing** | **over-count 4 of 5; modal count right 3 of 5** | 5 molecules |
| measured frames failing a gate all clean plants pass | 134 of 160 | 13 molecules |
| shortlist, M3 (read by eye, h = 7-11) | 50,079 -> 1,296 (39x); acetone 14,167 -> 2,629 (5.4x) | 1 |
| shortlist, M5 (read by eye, h = 4-6) | 50,079 -> 397 (126x); acetone 14,167 -> 506 (28x) | 1 |
| chemistry alone, no image (baseline) | 50,079 ions -> 24,837, i.e. 49,674 candidate neutrals | - |

**The negative result is a headline, not a footnote, and it is diagnosed.** Our
extractor recovers the planted ring count exactly on clean simulated images. It
fails on the measured maps, and a control shows the fault is in our own
preprocessing rather than in the data. Pushing the same plants through the same
2.5 A high-pass and local-amplitude normalisation the measured frames receive,
the extractor over-counts rings in 4 of 5 cases and gets the modal count right
in only 3 of 5; a frame containing no molecule at all, pure substrate noise,
yields up to 173 rings. The local-amplitude step lifts bare-substrate noise to
the amplitude of the molecule, and the hole counter then counts noise. Large
ring counts on measured frames are therefore not evidence about the data, and
the 134 of 160 measured frames that fail a stability gate all five clean plants
pass are failing for this reason. We report no structure from the automated
path. The skeletal features behind the two assignments above were **read by
eye** from the authors' own exported images and are labelled as such everywhere.

## Data

Zenodo record 10.5281/zenodo.18891055, licence **CC BY 4.0**, supplemental data
for: J. W. Frye-Jones, M. L. Aguilera, P. Zahl, A. G. Marshall and R. P.
Rodgers, *Direct Molecular-scale Insight into Soluble Organic Matter from the
Murchison and Aguas Zarcas Meteorites Enabled by 21T FT-ICR MS and
Single-molecule HR-AFM Imaging*, The Planetary Science Journal **7**, 213 (2026).

Files used (all from that record):

* `MurchisonAcetonHRAFMMaps.zip` (705 MB) - constant-height NC-AFM
  frequency-shift maps (`*-McBSP-FreqX1.nc`), tunnelling-current maps
  (`*-MixmIn-0mITunnel.nc`) and the authors' own PNG/PDF exports, for 13
  imaged molecules M0-M11 and M2b.
* `Murchison_combined_formulas_final.csv` - 50,079 positive-ESI formula
  assignments (C, H, N, O, S, Na, Mg, Fe).
* `Formulas-CnHnNnOn-DBE-Acetone.txt` - 19,706 rows, the acetone fraction,
  which is the fraction the AFM maps come from.
* The chloroform, negative-ESI and per-class `.mrt.txt` files were downloaded
  and are read by the loader but are not used in the headline numbers.

Downloads are not redistributed here: `data/` is git-ignored. `run_all.sh`
tells you exactly what to fetch.

## What is independent, and what is not

The AFM maps and the mass spectra are independent measurements of the same
material, which is the whole basis of this entry. The risk in the layer they
share: the maps are of the **acetone** fraction, while the richest formula list
is the combined positive-ESI list, and the two overlap by only 24% (3,338 of
14,167 unique acetone CHNO formulas appear among the 15,516 CHNO-only formulas
of the combined list; `results/05_list_overlap.json`). Every shortlist is
conditional on the imaged molecule having been ionised and detected.

Our forward model and our extractor share an author, so the plants test our own
code, not imaging physics. The 19-check battery was frozen before the first
measured image was opened; the threshold-stability sweep and the preprocessing
controls were not, and are labelled diagnostics rather than pre-registered
controls.

## A data finding worth recording

**Every one of the 50,079 rows in `Murchison_combined_formulas_final.csv` has
odd (H - N).** No closed-shell neutral molecule can. The list is therefore a
list of *ions*. Which hydrogen was added or removed is not stated anywhere in
the record, so we do not guess: for every row we admit both the protonated and
the deprotonated neutral and let the image rule one out.

Relatedly, the published DBE column in `Formulas-CnHnNnOn-DBE-Acetone.txt` is
**not reproducible from the listed formula under any single convention**: over
19,706 rows the offset from the neutral rings-plus-pi value is -0.5 for 13,903
rows, +0.5 for 5,440 and +1.5 for 363. We therefore do not use that column; we
recompute DBE ourselves from the formula. The record's ReadMe does not describe
this file.

## How to run

```bash
bash run_all.sh            # 34 s on 3 CPU cores, measured; no GPU
```

Measured wall time 34 s once the data are present. The script checks for the
data, then runs, in order: the DBE-convention
diagnostic, the frozen control battery, the real-image analysis, the stability
sweep plus constrained assignment, and the figures. Every number quoted in
`SUMMARY.md` is written by one of these scripts into `results/`.

Environment: Python 3.12, numpy 1.26, scipy 1.15, scikit-image 0.26,
matplotlib 3.10, Pillow. `OMP_NUM_THREADS=3`. CPU only. The 705 MB download was
fetched on a cluster login node because this workstation receives HTTP 403 from
Zenodo; nothing else needed a cluster.

## Layout

```
src/         formula_db.py, skeleton.py, constrain.py and the five numbered scripts
src/annotations.csv   the by-eye skeletal readings, recorded before any shortlist was run
CONTROLS.md  the control battery, frozen in writing before the first real image was opened
results/     every JSON a number in the text comes from.
             NOTE: results/03_real_images.json is the record of the automated
             run that FAILED on measured data (it reports 147 rings for M3).
             It is kept as evidence that the control fired, and its per-molecule
             shortlists are superseded by 04 and must not be used.
figures/     the four figures
```

## Prior work we are borrowing from

* **Kind & Fiehn**, *Seven golden rules for heuristic filtering of molecular
  formulas obtained by accurate mass spectrometry*, BMC Bioinformatics **8**,
  105 (2007). Our element-ratio filter is theirs. The whole shape of this entry
  (narrow a formula list with chemical rules rather than guess a structure) is
  their method, with the AFM image supplying extra constraints they did not have.
* **Van Krevelen / petroleomics practice**: DBE as rings-plus-pi and the H/C
  versus O/C plane are standard in FT-ICR MS of complex mixtures; Figure 4 is a
  van Krevelen diagram.
* **Chen et al.**, *Petroleum pitch: exploring a 50-year structure puzzle with
  real-space molecular imaging*, Carbon **161**, 456 (2020), and the challenge's
  own references, for HR-AFM structure elucidation of unknown mixtures.
* **PPAFM** (github.com/Probe-Particle/ppafm) is the simulator the challenge
  recommends. We did **not** run it: the hackathon brief forbids running
  downloaded code. Our forward model is our own and is deliberately crude; it
  tests our plumbing, not the physics, and we say so.

## AI-use statement

This entry was built by an AI agent (Claude) working from the challenge text and
the Zenodo data, under a human-written brief. All code here was written for this
entry. No downloaded code was executed. The two by-eye skeletal readings in
`src/annotations.csv` were made by the agent from the authors' exported images
and are labelled as manual readings, not automated measurements.

## Licence

MIT, see LICENSE. The data are CC BY 4.0 from the Zenodo record above and are
not redistributed in this repository.
