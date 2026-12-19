# Slides outline: Multiscale registration for electron tomograms

Challenge 1.6, ML4Microscopy Hackathon 3. Target: about 13 slides, 7–8 minutes.
Each slide has a headline (the claim), the content, and the figure to use.

---

## 1. Title

- **Placing 14 high-mag tomograms inside one medium-mag tomogram, automatically, with a reliability label on every result**
- Name, challenge 1.6 (Rosalind Franklin Institute), link to the repo branch.
- Figure: crop of panel A of `results/final_summary_figure.png`.

## 2. The problem

- **Each magnification sees a different scale of the same sample; we need them in one coordinate frame**
- Low mag: 140 Å voxels, 14 µm field. Medium: 40 Å, 4.5 µm. High: 11 Å, 0.6 µm, 14 tomograms.
- Hard parts:
  - a 3.6× change in voxel size;
  - a thin specimen slab in the medium tomogram (about z 0–40);
  - the missing wedge;
  - repetitive texture (membranes and vesicles look alike everywhere).
- What the challenge asks for: automated registration, aligned 2D/3D outputs, and a measure of accuracy and reliability.
- Figure: the three scales side by side, or panel C.

## 3. Approach in one picture

- **Search everywhere in 2D, refine in 3D, then check the answer from several sides**
- The pipeline, as boxes and arrows:
  1. Make the high-mag tomogram the same voxel size as the medium one.
  2. Exhaustive FFT search over angle and position (masked NCC).
  3. Depth sweep, then a 7-parameter 3D refinement (Powell) on z(patch NCC) + z(NGF).
  4. Repeat the refinement from perturbed starting points to measure stability.
- Why FFT: it scores every position at once, so it can't get stuck in a local optimum.
- Figure: pipeline diagram.

## 4. Idea 1: the tomograms share one geometry (joint fit)

- **All high-mag tomograms came from the same microscope setup, so they share rotation and scale**
- Free fits that are confident: rotation 1.07° ± 0.17°, scale 1.035 ± 0.003, from 7 fits. Estimated leave-one-out, so no tomogram's estimate uses its own fit.
- Fixing these leaves only position to search, which is a much easier problem.
- Result: 9/14 accepted with free fits → 12/14 placed with the joint fit. ts_002 and ts_007 were rescued.

## 5. Idea 2: more than one kind of evidence

- **Membranes are a cleaner signal than raw intensity, and combining them is best**
- Evidence maps:
  - intensity, on a projection through the specimen slab;
  - membrane, from a ridge filter;
  - MIND, a 4-channel local self-similarity descriptor (contrast-invariant);
  - learned, from a small Siamese CNN trained on our own reliable placements (tested, not used).
- Fusion: average of the z-scored maps.
- How clearly the correct position wins (mean margin, in z-score units):

  | Evidence | Mean margin |
  |---|---|
  | intensity, full volume | 8.7 |
  | intensity, slab | 12.0 |
  | membrane, slab | 15.4 |
  | MIND, slab | 12.6 |
  | intensity + membrane | 17.8 |
  | intensity + membrane + MIND (used) | 22.6 |
  | learned (held out) | 6.6 |

- All 12 placed tomograms are found by every channel. Fusion makes the correct answer stand out more than twice as clearly as the baseline.
- Say clearly: in the full joint fit MIND changes no placement (margin 14.9 → 15.4 z); the 22.6 comes from the 2D comparison script, which measures margin differently.
- Figure: bar chart of the table above, with `results/ablation/check_006_008.png` as a backup slide.

## 5b. Idea 2b: compare edge directions in 3D (NGF)

- **Adding a gradient-direction term to the 3D objective halves the disagreement between reconstructions**
- NGF = mean (∇v·∇t)² / ((|∇v|²+ε²)(|∇t|²+ε²)): 1 where edges are parallel, whatever the contrast.
- Objective = ½ z(patch NCC) + ½ z(NGF), with NCC averaged over a 4 × 4 patch grid weighted by structure; each term is z-scored against 16 deliberately wrong poses.
- Worst cross-reconstruction shift, median: reliable 3.3 → 1.6 nm, uncertain 37 → 8.9 nm, unreliable 52 → 34 nm. Labels unchanged (8 / 4 / 2).
- Figure: `docs/figures/poster_ngf_effect.png`.

## 6. Idea 3: global layout (occupied-area exclusion)

- **The same area is not imaged twice at high magnification**
- A candidate position that overlaps an already-placed tomogram by more than 25% is ruled out.
- Honest result: for this dataset it changes nothing. It is a safeguard for larger datasets.

## 7. Results: where everything sits

- **9 reliable, 4 uncertain, 1 unreliable, each with a stated reason**
- Labels:
  - reliable: NCC ≥ 0.2, a clear winning candidate, repeated refinements agree within 1 voxel, and the learned CNN confirms the position;
  - uncertain: two of the three criteria hold, so the position is clear but its precision is lower;
  - unreliable: the result is shown as a candidate only.
- Figure: panel A of `results/final_summary_figure.png`.

## 8. Accuracy: does the answer depend on the reconstruction?

- **Run the same pipeline on raw, deconvolved and IsoNet reconstructions; reliable placements agree within 0.4–1.8 nm**
- 1.8 nm is under half a 4 nm medium-mag voxel. Uncertain placements disagree by 4.1–10.6 nm and the unreliable one by 8.5 nm, so the labels track real error.
- Figure: panel B.

## 8b. Ground truth: a benchmark with known answers

- **When we know the answer, "reliable" is always right: 22 of 22 within 2.33 nm**
- 24 synthetic high-mag tomograms cut from the deconvolved medium tomogram at known poses, with fine detail, a missing wedge and noise set so the true-pose NCC is 0.45 / 0.35 / 0.25. Aligned against the IsoNet tomogram.
- 23 / 24 within one voxel; the one miss is labelled unreliable.
- Null test: 28 tomograms that cannot match (mirrored / rotated) are all labelled unreliable; the largest margin is 1.4 z, against a 4 z threshold.
- Figure: `docs/figures/benchmark.png`.

## 9. All three magnifications

- **Medium → low is an easy, confident fit, so high-mag positions chain through to the low-mag overview**
- Medium → low: rotation 2.1°, scale 0.987, NCC 0.54, restart spread 0.3 nm.
- Outputs:
  - 4×4 transforms in voxel and physical (Å) units (`transforms.json`);
  - each high-mag tomogram resampled into the medium frame, and the medium tomogram into each high frame (MRC);
  - a mosaic volume with a label map.
- Figure: `results/low_frame/mosaic_preview.png` (medium and 14 high-mag tomograms in the low-mag frame).

## 10. Limits and next steps

- **What we can't claim yet**
- ts_008 has a candidate position only (3D NCC 0.16, margin 2.8 z); ts_006 is placed but uncertain because its 3D match is weak (NCC 0.11).
- No fiducials. True error comes from a synthetic benchmark (easier than real data) plus self-consistency across reconstructions.
- Learned channel: finds all 12 held-out positions, but its margins are weaker and it adds nothing to the fusion. It picks the same 006 and 008 candidates, but only by about 1 z.
- Next steps:
  - fiducial or manual spot-checks on a few tomograms;
  - sharpen the depth of the four uncertain tomograms (one broad depth peak each, 90% interval 12–16 nm);
  - non-rigid refinement;
  - running on more datasets so the learned channel has more training data.

## Backup slides

- Tested, not adopted: wedge-aware scoring and a multistart optimiser. They promote ts_005 / ts_010 to reliable, but the reconstructions then disagree by 55–90 nm: the depth flips between two solutions ~15 voxels apart. The uncertain label is the honest answer.
- Second round, aimed at depth: multi-slab 2.5D search, a physics transfer model, 3D MIND, a specimen mask and patch-robust NCC. Only patch NCC passed every rule (worst reliable cross-reconstruction 3.8 → 1.8 nm) and is now the default. A joint fit over all three reconstructions stabilises the uncertain ones (11 / 2 / 1) but removes the independent cross-check, so it is not used.

- The organiser's SSIM metric is unreliable for high↔medium (values are low even for correct placements), which is why we report our own measures.
- Compute: everything runs on CPU through GitHub Actions and Kaggle; GPU was used only for the learned channel (63 minutes).
- Reproduce: one command per step (see the README).
