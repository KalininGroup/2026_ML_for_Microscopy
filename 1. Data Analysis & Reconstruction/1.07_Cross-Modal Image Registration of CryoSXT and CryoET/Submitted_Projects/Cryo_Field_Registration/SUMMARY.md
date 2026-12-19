# Cross-modal registration of cryoSXT and cryoET — Challenge 1.7

## The problem

A cryo soft X-ray tomogram sees a wide field at low resolution; a cryo-electron
tomogram sees a narrow field at high resolution, after thinning. Where does the
small field sit inside the large one? The two modalities share no contrast
mechanism, so matching on grey level does not work, and the challenge also asks
for a number saying how far the alignment can be trusted.

## The idea, and where it is borrowed from

Match a *modality-independent* representation instead of intensity. Both images
are band-passed, then converted to the MIND descriptor (Heinrich et al., Med.
Image Anal. 16 (2012) 1423), which encodes each pixel by the self-similarity
pattern of its neighbourhood and is therefore unchanged by contrast inversion or
by any smooth re-mapping of grey level. The descriptor fields are matched with
Padfield's masked normalised cross-correlation (IEEE TIP 21 (2012) 2706), which
scores every translation at once by FFT while counting only pixels valid in both
images. The masks matter: both modalities arrive padded with black where the
montage has no tile, and without masking every measure, mutual information
included, aligns the black borders and reports high confidence. The baseline is
Mattes mutual information (Viola and Wells 1997; Maes et al. 1997).

## What was measured

Ground truth was planted before any real pair was registered. One honesty note
first: the frozen battery tested a *searched* pose and failed; the
pose-given experiment below was designed afterwards, once that failure was
understood, and is therefore a weaker control than a pre-registered one. The
pass criterion and the corruption controls were carried over unchanged, and the
amendment in `results/CONTROL_BATTERY.md` records exactly what was decided when. A cryoSXT mosaic is
re-sampled through a known transform, its grey levels re-mapped, then blurred,
striped, spotted with contamination blobs and noised. Accuracy is the RMS
distance, in fixed-image pixels, between the four corners of the moving image
mapped by the true matrix and by the recovered one. That measure cannot be
rescued by an axis or sign convention. The controls are in
`results/CONTROL_BATTERY.md` and the thresholds in it were never moved.

**Plumbing first.** 36/36 transform cases agree with the resampler to under 1 px
(`results/affine_consistency.json`); this caught a rotation sign error worth up
to 62 px. 5/5 null tests pass, including a deliberate break that fires
(`results/nulls.json`).

**Headline result — localisation with the pose approximately known** (n = 15 per
row, `results/translation_summary.json`). This is the realistic correlative case. Stage
coordinates and the two pixel sizes give the rotation and scale to within a
degree or two, and the open question is the position.

| planted condition | median corner error | within 2 px |
| --- | --- | --- |
| no contrast change | 1.03 px | 13/15 |
| gamma 2.5 | 0.95 px | 13/15 |
| contrast inverted | 0.98 px | 11/15 |
| **non-monotonic re-map (hardest)** | **0.79 px** | **15/15** |
| only 45 % of the field overlaps | 1.06 px | 9/15 |
| noise swept, SNR 8 down to 0.4 | 0.98 px | 12/15 |
| **baseline:** Mattes mutual information | **31.65 px** | **2/15** |
| *ablation:* gradient magnitude | 104.59 px | 1/15 |
| *ablation:* raw intensity | 104.44 px | 0/15 |
| *control:* scrambled input | 81.39 px | 0/15 |
| *control:* pure noise | 81.16 px | 0/15 |
| *control:* wrong slab | 70.58 px | 0/15 |

Sub-pixel accuracy survives a contrast change severe enough to destroy any
intensity correlation, and the same code run on raw intensity is off by two
orders of magnitude — so the descriptor carries the result, and the
correlation machinery does not. The mutual-information baseline was given the same planted images, the
same masks, the same band-pass and the same known pose, and 81 translation starts
with ITK's multi-resolution optimiser (`results/baseline_mi_plants.json`); it
reaches 31.65 px against 0.79 px here (at 9 starts instead of 81 it reaches
31.54 px, so the gap is not a matter of how many starts it is given). Part of that gap comes from the search
rather than the measure: mutual information cannot be evaluated at every
translation at once, so it needs a local optimiser, while the masked correlation
gets an exhaustive FFT sweep for free. That is a practical advantage of this
formulation. It is not evidence that mutual information is the worse similarity
measure. All three corruption controls fail on accuracy and the clean twin passes it
(0.92 px, 15/15), so the controls are capable of both outcomes. On the
*reliability* criterion the clean twin also fails, 0/15, for the quadrant-check
reason given below.

**How good the pose prior must be.** Median error against the rotation error
handed in: 0.79 px at 0°, 3.86 px at 2°, 12.55 px at 5°, 63.80 px at 10°
(n = 15 each). Sub-pixel within about 1°, unusable beyond about 3°.

**Confidence** (n = 165 trials, `results/reliability.json`). Against the planted
truth, the masked-NCC peak ranks correct above incorrect registrations with AUC
0.926, the peak-to-sidelobe ratio 0.865, the quadrant-consistency check 0.579
(near chance). **The frozen PASS rule passes nothing.** Its PSR floor of 6.0
fires on 8 of 165 trials and all 8 were correct, so that part is conservative but
sound; its quadrant ceiling of 12 px is met by 0 of 165 (smallest 34.9 px), and
that is what rejects everything. The quadrant check runs with a 0.10 overlap
floor, the setting already shown here to favour placements hanging off the edge,
so this is a defect in the check, not a property of the data. The thresholds were
left as set. An AUC is only a ranking: this entry has no working pass/fail
threshold.

## Negative results, stated plainly

1. **Searching the pose does not work on these data, even with a prior.** When
   rotation and scale are searched rather than given, planted recovery collapses:
   median corner error 102.1 px with a realistic ±20° and 0.8–1.25 prior (n = 24)
   and 136.7 px with rotation free over ±180° and scale over 0.6–1.6 (n = 12;
   `results/plants_summary.json`). None of the frozen criteria pass, including
   the clean twin (96.2 px, n = 6). Scored at the true pose the same images give
   0.79 px, so the measure is sound and the failure is in ranking candidates
   across different rotations and scales, where the correlation peak of a small,
   heavily rotated field is not comparable with that of a large one. Two corrections were tried
   and logged: ranking by raw NCC drives the search to the smallest scale in the
   range, rescaling by √n drives it to the largest.
2. **Every real registration is wrong, and the independent checks say so.**
   The frozen rule rejects all of them, but since that rule rejects every planted
   trial too, its rejection here carries no information and is not evidence of
   anything. The checks that do carry information all fail. The loop ET to mosaic
   against ET to tomogram to mosaic closes to 171, 303 and 331 px when it
   should close to a few. The mosaic pixel size implied by the same-modality
   tomogram-to-mosaic registration comes out at 123.1, 72.5 and 75.0 nm for three
   images from one instrument, where two agree to 3.4 % and the third does not.
   And registering each cryoET map against all three mosaics (n = 9) gives the
   matching mosaic 0 wins in 3 rows; the scores within a row span only 0.27, 0.29
   and 0.71 PSR, so with 3 rows that is weak on its own, and we read no mechanism
   into it, but it does rule out any claim that the correct pairing stands out.
   The challenge's registration is not solved on real data here.
3. **The real-data ablation does not reproduce the planted ordering.** Gradient
   magnitude scores at or above MIND on 2 of the 3 real registrations (PSR
   4.86 / 6.76 / 5.41 against 5.14 / 4.79 / 4.66). All six are failed
   registrations, so this compares two wrong answers and carries no weight, but
   it is recorded because the planted ablation is a main claim here and the real
   data does not corroborate it.
4. **No 3D cryoET data was used.** The two Zenodo records holding the 15–34 GB
   cryoET volumes were not downloaded. Everything cross-modal here is a 2D cryoET
   SearchMap against a 2D cryoSXT mosaic or a tomogram projection. No claim in
   this entry about 3D cryoET rests on real 3D cryoET data.

## Limits

n = 3 real slabs, one specimen. The one-degree pose requirement is untested
against real stage metadata: the TIFF exports carry neither pixel size nor stage
position. The quadrant-consistency check was kept despite measuring near chance,
because removing a control after seeing it perform badly is how control
batteries stop meaning anything. `run_all.sh` reproduces everything in about 35
minutes on 3 CPU cores.
