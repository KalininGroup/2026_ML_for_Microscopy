# Multiscale Registration for Electron Tomograms

**Jonghun Lee, Dithik Ilapperuma, Alexander Bluff**

*ML4Microscopy Hackathon 3, challenge 1.6 (Rosalind Franklin Institute).*

## Abstract

Cryo-electron tomography is often recorded at several magnifications: a low- or medium-magnification
tomogram for context, and high-magnification tomograms for detail. Relating the two requires the 3D pose
of each high-magnification tomogram inside the lower-magnification one, which is usually found by hand. We
present an automatic pipeline that registers 14 high-magnification tomograms (11 Å voxels) into one
medium-magnification tomogram (40 Å voxels), and the medium tomogram into the low-magnification one. A
Fourier-domain masked correlation search on three evidence maps finds the in-plane position. A shared
rotation and scale is fitted for all tomograms of the session, and a 3D refinement of seven parameters
(patch-robust correlation plus normalised gradient fields) finds the depth and tilt. Every placement
receives a reliability label from four tests, one of them a CNN trained without any high-magnification
data. On the real data, 9 placements are reliable, 4 uncertain and 1 unreliable. Reliable placements move
by 0.4–1.8 nm when the whole pipeline is rerun on independently processed reconstructions. On 24
synthetic tomograms with a known pose, 23 are placed within one medium voxel (4 nm), and all 28 tomograms
that cannot match are labelled unreliable. Everything runs on CPU.

![data](docs/figures/paper/fig1_data.png)
*Figure 1. (a) The medium-magnification tomogram, projected through the specimen. (b) The region in the red
box. (c) The high-magnification tomogram of that region (ts_003).*

## Required outputs and where to find them

The challenge asks for three outputs. Each is delivered as follows.

| expected output | what we deliver | where |
|---|---|---|
| **1. Automated registration of multiscale datasets** | one command registers all 14 high-mag tomograms into the medium one, and the medium into the low one, with no manual input; a 4 × 4 transform and a reliability label per tomogram | Section 3; `scripts/run_joint_fit.py`; `results/joint_final_isonet/aligned/transforms.json` |
| **2. Aligned 2D images and 3D volumes** | each high-mag tomogram resampled into the medium (and low) frame, the medium tomogram on each high-mag grid, a mosaic volume, 2D overlays and projections | Section 4, Figures 5–7; `scripts/export_aligned.py`; `results/joint_final_isonet/aligned/`, `results/low_frame/` |
| **3. Quantitative assessment of accuracy and reliability** | true error on 48 synthetic tomograms with known pose, a null test on 28 that cannot match, consistency across three reconstructions, restart spread, and a reliability label for every placement | Sections 3.5 and 5, Figures 8–9; `results/benchmark/`, `results/hard_bench_final/` |

## 1. Introduction

Correlating tomograms across magnifications lets a high-resolution view be interpreted in its cellular
context. The registration is difficult for four reasons:

- the scale differs by about 3.6×, so fine structure in the high-mag tomogram has no counterpart at 40 Å;
- the two reconstructions differ in contrast, noise and missing-wedge artefacts;
- the depth is poorly constrained, because the specimen is only about 50 medium slices (200 nm) thick and
  resolution along z is worst;
- there are no fiducials, so there is no ground truth for the real data.

Our aims were therefore twofold: place every tomogram automatically, and say how much each placement can be
trusted. We favoured classical, physically interpretable steps, and use learning only as an independent
check.

## 2. Data

The same region of a vitrified murine-cell lamella (G04_L15) was imaged at three magnifications
(Zenodo community vcc01, CC-BY-4.0). Each tilt series was reconstructed three ways: IsoNet (missing-wedge
filling, the main input), raw (WARP back-projection) and deconvolved.

| | voxel | size (z × y × x) | width |
|---|---|---|---|
| medium magnification | 40 Å | 150 × 1122 × 1122 | 4.5 µm |
| high magnification (14 tomograms) | 11 Å | 68 × 552 × 552 | 0.6 µm |

The specimen occupies slices 0–50 of the medium tomogram, and several high-mag tomograms hang partly over
its top or bottom surface. A transform is a 4×4 *pull* matrix in (z, y, x) order that maps a high-mag voxel
to a medium-mag voxel, as in the starter code; `transforms.json` gives it in voxel and in Å units.

## 3. Methods

![architecture](docs/figures/paper/fig2_architecture.png)
*Figure 2. Architecture. Each box is one step, shown on real data (ts_003 unless noted) with the equation it computes. Top row (2D, where on the medium image): the inputs; resampling and projection; the FFT search over every shift u on three evidence maps, fused into one score S(u) whose single peak (circle) is the 2D placement u*; one rotation and scale shared by all 14 tomograms. Bottom row (3D, depth, tilt and scale, then trust): the score J as the box is swept through depth and the 4 × 4 patches of the patch-robust NCC; the label rule on all 14 tomograms; the placed box. The dashed box is the learned check: a Siamese CNN trained only on medium-mag data finds its own peak (circle) independently; it must land within 16 nm of the placement (+) for a reliable label.*

![method](docs/figures/paper/fig2b_method.png)
*Figure 3. Each step on real data (ts_003) with its equation. (a) Resampled and projected high-mag tomogram.
(b) The three evidence maps. (c) The fused score S(u) over every position of the medium image; the circle marks
the single peak (z ≈ 21). (d) In-plane rotation and scale of the confident free fits; the dashed lines are the
shared values. (e) The 3D score J as the box is swept through depth. (f) The 4 × 4 patch weights of the
patch-robust NCC. (g) The two label thresholds on the 14 real tomograms. (h) The placed box on the medium image.*

**3.1 Preparation.** Each high-mag tomogram is resampled to 40 Å (factor 0.275). Both volumes are projected
along z through the specimen slab, giving two top-down images.

**3.2 2D search.** A masked normalised cross-correlation (NCC) scores every in-plane position for every angle
in a ±3° window. It is computed with the FFT, so no starting guess is needed. The search runs on three
evidence maps of both images:
- intensity;
- a membrane (ridge) filter;
- MIND, a self-similarity descriptor that is insensitive to contrast (Heinrich et al. 2012).

The three score maps are z-scored and averaged. The *margin* is how many standard deviations the best peak
stands above the best competitor more than one template radius away.

**3.3 Shared geometry.** All 14 tomograms come from one session, so they share one rotation and scale relative
to the medium tomogram: 1.07° ± 0.17° and ×1.035 ± 0.003. These are estimated from the confident free fits,
leaving each tomogram out of its own estimate, and then held near that value. This raised the number of
placed tomograms from 9 to 12 in early tests.

**3.4 3D refinement.** A depth sweep, then Powell optimisation of seven parameters (in-plane angle, two tilts,
x, y, depth, scale), maximising

J = ½ z(NCC_patch) + ½ z(NGF).

- *NCC_patch* is the NCC of each of 4 × 4 in-plane patches, averaged with weights from the structure each
  patch holds (capped at twice the median), so empty or badly reconstructed patches count less.
- *NGF* (normalised gradient fields; Haber and Modersitzki 2006) scores whether edges point the same way,
  independent of contrast.
- Each term is z-scored against 16 deliberately wrong poses, so the two are on the same scale.
- The part of a box that hangs outside the medium volume counts as a mismatch at half weight.

**3.5 Reliability label.** A placement is labelled from four tests:
1. a strong 3D match: NCC ≥ 0.2;
2. a unique position: margin ≥ 4;
3. repeatability: four perturbed restarts agree within 4 nm (one medium voxel);
4. a learned check: a Siamese CNN, trained only on the medium tomogram against a second reconstruction of
   itself (never on a high-mag tomogram), finds its own best 2D position, which must lie within 16 nm.

The label is *reliable* if all four hold, *uncertain* if the CNN disagrees or one of tests 1–3 fails, and
*unreliable* otherwise. The CNN can only demote a placement; it never moves one.

**3.6 Outputs and medium → low.** The pipeline writes, for each tomogram:
- the transform and its label;
- the high-mag tomogram resampled into the medium frame, and the medium tomogram on each high-mag grid;
- a mosaic.

The medium tomogram is registered into the low-mag tomogram by the same search. High-mag tomograms are then
chained into the low-mag frame by M(high→low) = M(medium→low) · M(high→medium).

## 4. Results

### 4.1 Output 1: automated registration

![footprints](docs/figures/paper/fig3_footprints.png)
*Figure 4. Placements on the medium tomogram (IsoNet), coloured by label.*

| reconstruction | reliable | uncertain | unreliable | role |
|---|---|---|---|---|
| **IsoNet** | **9** | **4** | **1** | reported result |
| raw | 11 | 1 | 2 | consistency check |
| deconvolved | 10 | 3 | 1 | consistency check |

| tomogram | label | 3D NCC | note |
|---|---|---|---|
| 001, 003, 004, 007, 009, 011, 012, 013, 015 | reliable | 0.34–0.46 | restarts within 3.7 nm, reconstructions within 0.4–1.8 nm |
| 002, 005, 010 | uncertain | 0.32–0.50 | clear in-plane position, broad depth: restarts spread 4.3–25.5 nm |
| 006 | uncertain | 0.11 | consistent position, weak 3D match |
| 008 | unreliable | 0.16 | weak match and no clear 2D winner (margin 2.8); candidate position only |

### 4.2 Output 2: aligned 2D images and 3D volumes

![3d](docs/figures/paper/fig4_3d.png)
*Figure 5. (a) The placements as 3D boxes over the medium image (z stretched ×3). (b) The depth range of each
tomogram; the dashed lines mark the specimen slab.*

![aligned2d](docs/figures/paper/fig8_aligned2d.png)
*Figure 6. Aligned 2D image (ts_011): (a) the medium tomogram, (b) the high-mag tomogram resampled into the
same frame by its transform, (c) the mosaic. Membranes continue across the pasted edge.*

![orthoslices](docs/figures/paper/fig5_orthoslices.png)
*Figure 7. One aligned pair (ts_003) in three orthogonal cuts. Membranes line up between (a) and (b) and run
straight across the tiles of the checkerboard (c).*

<img src="docs/figures/paper/rotate3d.gif" width="70%">

<img src="docs/figures/paper/depth_sweep.gif" width="70%">

*Depth sweep through ts_003: the medium tomogram slice by slice, with the high-mag tomogram pasted in by its fitted 3D transform (red outline); the gauge shows the slice depth and the depth range of the box.*

**Medium → low.** Rotation 2.1°, scale ×0.987, NCC 0.54, restart spread 0.3 nm. The medium tomogram and the
high-mag tomograms are exported into the low-mag frame (`results/low_frame/`).

**Runtime.** About 3–5 minutes per tomogram on a GitHub Actions CPU runner (4 restarts included).

## 5. Output 3: accuracy and reliability

There is no ground truth for the real data, so accuracy is assessed in three complementary ways.

**5.1 Known-answer benchmark.** We cut 24 synthetic high-mag tomograms from the *deconvolved* medium tomogram
and aligned them against the *IsoNet* one. Each was built as follows:
- the pose (position, depth, rotation, tilt, scale) is drawn from the real shared geometry;
- sub-40 Å detail is added, with the fine-scale variance share measured on a real high-mag tomogram;
- a ±60° missing wedge is applied;
- noise is added so that the NCC at the true pose is 0.45, 0.35 or 0.25 (8 each). The real placements have
  0.34–0.49.

Results:
- 23 of 24 are placed within one medium voxel (4 nm).
- All 22 labelled reliable are within 2.33 nm (median 0.8 nm).
- The one miss is labelled unreliable.

**5.2 Null test.** 28 real tomograms mirrored in x or rotated by 90° cannot match. All 28 are labelled
unreliable (NCC ≤ 0.12, margin ≤ 1.4 against the threshold of 4).

**5.3 Harder benchmark.** 24 more synthetic tomograms add the following:
- a smooth displacement field (up to 3 voxels);
- dose-like blur with ±15% contrast drift;
- shallow depths.

21 are labelled reliable, and 19 of those are within 4 nm; the worst reliable placement is 5.8 nm off.

![benchmark](docs/figures/paper/fig6_benchmark.png)
*Figure 8. True error of every synthetic tomogram, by label. Dashed line: one medium voxel.*

**5.4 Consistency across reconstructions.** The whole pipeline was rerun on the raw and deconvolved
reconstructions, and the worst-corner displacement of each box was measured against IsoNet. Reliable
placements move 0.4–1.8 nm, under half a medium voxel; uncertain ones move 4.1–10.6 nm. This measures
precision, not distance to the truth.

![crossrec](docs/figures/paper/fig7_crossrec.png)
*Figure 9. Placement change between reconstructions, per tomogram. Dashed line: one medium voxel.*

## 6. What we tried

Every change was run on all three reconstructions and both benchmarks, and judged against rules fixed before
the run:
- reliable placements agree across reconstructions within 4 nm;
- at least 23 of 24 synthetic tomograms within 4 nm;
- no worse largest reliable synthetic error;
- all 28 null tomograms unreliable.

| change | outcome |
|---|---|
| MIND in the 2D search | adopted: mean margin 17.8 → 22.6 z |
| NGF in the 3D score | adopted: reliable cross-reconstruction disagreement halved (3.3 → 1.6 nm median) |
| half-weight overhang term | adopted: ts_001 becomes reliable |
| patch-robust NCC | adopted: worst reliable disagreement 3.8 → 1.8 nm |
| learned CNN as a label check | adopted: confirms 14/14 real and 24/24 synthetic, 0/28 null |
| wedge-aware scoring, multistart optimiser | rejected: reliable placements moved 88–92 nm between reconstructions |
| full outside penalty, depth profile, affine polish | rejected: benchmark or labels worse |
| learned CNN in the 2D score | rejected: one reliable placement moved 53 nm |
| multi-slab 2D, physics transfer, specimen mask, 3D MIND | rejected: reliable disagreement 6.5–51 nm |
| patch-agreement check, Laplace error bars, 3D membrane term | rejected: missed warped cases or labelled inconsistent placements reliable |

A recurring pattern: changes that labelled more tomograms reliable usually did so by making the depth of
ts_005 or ts_010 look certain while it still moved 8–90 nm between reconstructions. We kept the stricter
labels. Details are in `NOTES.md` and `results/`.

## 7. Discussion and limitations

- **Depth is the weakest axis.** For 002, 005 and 010 the in-plane position is solid but the depth has one
  broad peak (90% interval 12–16 nm, against 4–8 nm for reliable ones), so they stay uncertain.
- **Weak matches.** 006 and 008 have candidate positions that beat every null tomogram, but their 3D match is
  too weak (NCC 0.11 and 0.16) to claim.
- **Rigid plus scale only.** Under non-rigid warping a placement can be biased while its restarts still agree:
  on the harder benchmark a reliable label can be up to about 1.5 voxels off. Three checks aimed at this
  (Section 6) did not pass.
- **Synthetic tests are easier than real data.** The benchmark measures true error, but on tomograms derived
  from the medium volume, so it likely understates the error on real high-mag data.
- **No tilt series.** The archives hold reconstructions only, so tilt-series (parallax) methods were not
  possible.

## 8. Reproducibility

```bash
pip install -e ".[test,learned]"   # Python ≥ 3.11, CPU only; torch is needed only for the learned check
python scripts/fetch_zenodo.py --sets medium_isonet high_isonet --out data   # streams ~5 GB
LOW=$(ls data/medium_isonet/*.mrc)
python scripts/run_alignment.py --low "$LOW" --high "data/high_isonet/*.mrc" --out results/free
python scripts/run_joint_fit.py --low "$LOW" --high data/high_isonet/*.mrc \
    --free-results results/free/results.json --evidence fused --slab 0 50 --out results/joint_final
python scripts/export_aligned.py --low "$LOW" --high "data/high_isonet/*.mrc" \
    --results results/joint_final/results.json --out results/joint_final/aligned
# medium -> low, and the chain into the low-mag frame
python scripts/fetch_zenodo.py --sets low_isonet --out data --max-gb 40
python scripts/run_alignment.py --low data/low_isonet/*.mrc --high "$LOW" --out results/medium_to_low
python scripts/chain_to_low.py --low data/low_isonet/*.mrc --medium "$LOW" --high "data/high_isonet/*.mrc" \
    --m2l results/medium_to_low/results.json --h2m results/joint_final/results.json --out results/low_frame
# known-answer benchmark and null test (needs --sets medium_deconv)
python scripts/make_benchmark.py --source data/medium_deconv/*.mrc --target "$LOW" \
    --high-real "data/high_isonet/*.mrc" --free-results results/free/results.json --out bench
python scripts/run_joint_fit.py --low "$LOW" --high bench/tomograms/*.mrc --free-results results/free/results.json \
    --reference bench/truth_shard0.json --evidence fused --slab 0 50 --out results/benchmark/run
python scripts/analyse_benchmark.py --runs results/benchmark/run --out results/benchmark
# figures in this README
python scripts/make_paper_figures.py
```

`pytest tests/` runs 27 unit tests (about 2 min). The GitHub Actions workflows in `.github/workflows/` run every
fit and benchmark above. `clean-copy.yml` installs from a fresh clone, runs the tests and reproduces the
committed placements of ts_003 and ts_012 to 0.000 nm.

**Code.**

| path | content |
|---|---|
| `src/hackathon_alignment/align.py` | 2D search, 3D refinement, joint fit, stability |
| `src/hackathon_alignment/channels.py` | evidence maps (intensity, membrane, MIND) and fusion |
| `src/hackathon_alignment/depth_ideas.py` | patch-robust NCC and the tested depth variants |
| `src/hackathon_alignment/learned.py` | Siamese CNN and the learned check |
| `src/hackathon_alignment/export.py` | resampling and mosaic |
| `scripts/` | command-line entry points, benchmark, figures |

**Results.**

| path | content |
|---|---|
| `results/joint_final_isonet/` | final fit (`results.json`, `summary.csv`); `aligned/transforms.json` |
| `results/joint_final_{raw,deconv}/` | the same fit on the other reconstructions |
| `results/benchmark/`, `results/hard_bench_final/` | known-answer and harder benchmarks |
| `results/low_frame/` | everything in the low-mag frame |

The aligned MRC volumes (about 2 GB) are not in git; `export_aligned.py` rebuilds them.

**Documents.**
- `docs/project_summary.pdf`: 2-page summary.
- `docs/video_deck.pptx` and `docs/video_script.md`: video slides and script.
- `docs/technical_writeup.docx`: full write-up.
- `NOTES.md`: lab notebook.

## References

- Haber E, Modersitzki J (2006). Intensity gradient based registration and fusion of multi-modal images. *MICCAI*.
- Heinrich MP et al. (2012). MIND: Modality independent neighbourhood descriptor for multi-modal deformable registration. *Medical Image Analysis* 16:1423–1435.
- Liu YT et al. (2022). Isotropic reconstruction for electron tomography with deep learning. *Nature Communications* 13:6482.
- Padfield D (2012). Masked object registration in the Fourier domain. *IEEE Transactions on Image Processing* 21:2706–2718.
- Powell MJD (1964). An efficient method for finding the minimum of a function of several variables without calculating derivatives. *The Computer Journal* 7:155–162.

Data: Zenodo community vcc01 (CC-BY-4.0). Starter code and `example.ipynb` from the challenge organisers.
