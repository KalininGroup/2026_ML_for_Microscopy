# Reading meteorite molecules twice: HR-AFM skeletons constrained by measured formulas

**Challenge 1.4 - Molecular structure determination by high-resolution scanning probe microscopy**

## Problem

An HR-AFM image shows a molecule's bonds but not which atoms they join. A mass
spectrum gives the formula but not how the atoms are connected. Challenge 1.4
asks for a procedure that combines the images, background knowledge of the
sample, and the rules of chemistry, and that attaches a confidence to its
answer.

## Idea

The Zenodo record for this challenge contains both measurements *on the same
material*: HR-AFM maps of 13 individual molecules from Murchison meteorite
extract, and 21 T FT-ICR mass spectrometry giving 50,079 formula assignments
for that extract. The two are linked by the double-bond equivalent, which
counts rings plus pi bonds, and the image shows the rings. We therefore do not
guess a structure. We take the measured formula list and delete from it every
formula the image forbids:

* **no metal adduct** - the imaged species is a covalent molecule;
* **element ratios** - the Kind & Fiehn filter;
* **a closed-shell neutral form must exist** - see the data finding below;
* **carbon count** - bounded by the ring core seen in the image, widened by the
  number of out-of-plane side groups visible;
* **heavy-atom count** - nothing invisible is allowed;
* **DBE >= h + n_core/2** - a one-sided bound. A Kekule-complete benzenoid with
  *h* six-membered rings and *n_core* sp2 carbons already owns that many rings
  and double bonds, and substituents can only add.

The result is a shortlist with a measured reduction factor, not a single
structure. That is the honest answer when a unique one is not available.

**Isomorphic source.** This is de novo molecular formula assignment (Kind &
Fiehn, *Seven golden rules*, BMC Bioinformatics **8**, 105, 2007) with one
extra constraint channel: an image that counts rings. The DBE-to-ring
correspondence and the H/C versus O/C plane of Figure 4 are standard
petroleomics practice.

## Evidence

**Controls were frozen in writing (CONTROLS.md) before the first measured image
was opened, and all 19 passed**: 6 planted molecules, 5 corruptions, 2 nulls.
Three of them failed first and found real bugs - a digital-curve-length bias in
the vertex count, a parity error, and a confusion between a molecule's total
carbon count and its ring-core count - all fixed at the root rather than by
moving a tolerance. One control, C2, was retired in writing as undetectable by
construction.

On clean simulated maps the extracted ring count matched the planted one in all
six cases (1/1, 2/2, 3/3, 4/4, 7/7, 4/4) and so did the ring-core carbon count
(6, 10, 14, 16, 24, 16). The planted true formula survived into the shortlist
in all six cases, with shortlists of 1, 1, 18, 15, 4 and 112 formulas out of
50,080: for pyrene that is a reduction of 3,338x with the truth kept.

**The automated image front end fails, and a control says exactly why.** This is
the part we most want a reader to see. Pushing the *same* plants through the
*same* preprocessing the measured frames get - a 2.5 A high-pass followed by
local-amplitude normalisation - the extractor over-counts rings in 4 of 5 cases
and gets the modal count right in only 3 of 5. Worse, a frame containing **no
molecule at all**, pure substrate noise, yields up to **173 rings**. The
local-amplitude step lifts bare-substrate noise to the amplitude of the
molecule, and the hole counter then counts noise. So the instability we see on
the measured frames (134 of 160 fail a gate that all 5 clean plants pass) is
**caused by our own preprocessing**, and the large ring counts on measured
frames are not evidence about the data. We report no structure from the
automated path.

**The constraint engine, which the plants do validate, still delivers.** Using
skeletal features read by eye from the authors' own exported images - labelled
as manual readings throughout, recorded in `src/annotations.csv` before any
shortlist was computed, with the reading uncertainty carried as an interval:

| molecule | rings read | combined posESI list | acetone fraction |
|---|---|---|---|
| M3 | 7-11, >= 4 side groups | 1,296 of 50,079 (39x) | 2,629 of 14,167 (5.4x) |
| M5 | 4-6, >= 1 side group | 397 of 50,079 (126x) | 506 of 14,167 (28x) |

The acetone fraction is the fraction the AFM maps actually come from, so both
lists are reported; the combined list is larger and richer in heteroatoms. The
baseline is the fair one: chemistry with no image at all narrows 50,079
measured ion formulas to 24,837, which expand to 49,674 distinct candidate
neutrals. The image is what takes that to 1,296 and 397.

**Confidence.** Each shortlist entry carries the fraction of skeletal
hypotheses, uniform over the ring interval read from the image, under which it
survives (`ranked` in `results/04_stability_and_assign.json`). For M3 the best
entries sit at 0.7 of 10 hypotheses, for M5 at 0.67 of 6. This is a support
fraction, not a calibrated posterior, and it is conditional on the molecule
appearing in the measured list at all.

## What is independent here, and what is not

The two channels are independent measurements: a scanning probe and a mass
spectrometer, neither produced by us. The layer they share is the sample. The
AFM maps are of the **acetone** fraction, yet only 3,338 of the 14,167 unique
CHNO formulas in the acetone table also appear among the 15,516 CHNO-only
formulas of the combined list, an overlap of 24%; every shortlist is
conditional on the imaged molecule having been ionised and detected. Our
forward model and our extractor were written by the same agent, so the plants
test our own code, not imaging physics; we did not run PPAFM, because the brief
forbids running downloaded code. The 19-check battery was frozen before any
measured image was opened, but the stability sweep and the preprocessing
controls were not: they were built after the first real run returned 147 rings,
so they are diagnostics, not pre-registered controls.

## Verdict, by claim

Constraint engine behaves as specified: **CLOSED** (nulls return the input
exactly, 50,079 in and 50,079 out; corruptions fire; planted truth retained 6
of 6). Ring and ring-core extraction from clean simulated maps: **CLOSED** for
simulation, 6 of 6 exact on both counts. Ring extraction from measured maps:
**OPEN and failing, with the cause identified** - our local-amplitude
normalisation invents rings, and an empty frame gives 173. Structure assignment
for M3 and M5: **OPEN** - the shortlists follow from the by-eye ring intervals,
which have no independent check, with n = 2 molecules.

## A data finding

All 50,079 rows of `Murchison_combined_formulas_final.csv` have odd (H - N),
which no closed-shell neutral can. The published list is of ions. We do not
guess the charge carrier: we admit both the protonated and the deprotonated
neutral for every row and let the image decide. Separately, the DBE column of
`Formulas-CnHnNnOn-DBE-Acetone.txt` is not reproducible from its own formula
under any single convention (offset -0.5 for 13,903 rows, +0.5 for 5,440, +1.5
for 363, n = 19,706), so we recompute DBE rather than use it.

## Limits

The automated image path is open with a diagnosed cause, and fixing it means
replacing the local-amplitude step with molecule-masked normalisation. The two
assignments rest on by-eye ring counts, so n = 2 molecules, not 13. The
benzenoid DBE bound holds for fully sp2 six-membered cores; a five-membered or
partly saturated ring breaks it, as acenaphthene (C12H10, h = 3, DBE 8) shows
against the h = 3 bound of 8.5. The side-group count is a lower bound from the
image but is used as an upper limit on the extra carbon, which is an assumption,
not a deduction. The tunnelling-current maps were downloaded but are not yet
used quantitatively. No unique structure is claimed for any molecule.
