# Segmentation model (SAM fine-tuning): work log

A record of what was actually done, in order, with enough detail to explain or repeat it.
Ideas that were only discussed are not listed. Owner: Varrun Prakash.

**Status (2026-12-17):** a SegFormer-B1 model covers all four specimens (entry 24). Earlier status (2026-12-16): the soimems trial model was tested on sandbox images recorded with the four MEMS challenges' tilt, rotation and beam settings. It finds bodies, anchors and fingers well; it mixes up the two finger types, which a simple touch rule mostly fixes. The other three specimens have no training data yet.

## Background

**Goal.** Fine-tune a segmentation model that finds and outlines the structures the 16 challenges ask about
(for example comb fingers, bond pads and pillars). It says *where* a feature is. The submitted number still
comes from precise edge fitting on the raw pixels, because the tolerance is only 1-4 %.

**Terms**

| Term | Meaning |
|---|---|
| SAM | Segment Anything Model: outlines an object given a point or box |
| micro_sam (μSAM) | Microscopy version of SAM, with fine-tuning code |
| ViT-B | The SAM size we use, about 94 million parameters |
| Mask | An image marking which pixels belong to which object |
| Specimen | The virtual sample: `soimems`, `photonic`, `asic` or `metalens` |
| Seed | A number selecting one version of a specimen |
| L0 / L1 | Stitched recordings: L0 = whole-stage map (300x), L1 = close-up of the stage centre (2000x) |

## Log

### 1. Read the paper (2026-12-15)

Archit et al., "Segment Anything for Microscopy", *Nature Methods* 22, 579-591 (2025),
https://doi.org/10.1038/s41592-024-02580-4. Read: main text, methods, captions and the main results figures.
Not read: the separate supplementary file.

Findings that matter here:
- Fine-tuning clearly improves SAM, and most of the gain came from 2-5 % of the training data (LIVECell dataset).
- Training the whole model worked best; the image encoder mattered most.
- The electron microscopy model is reliable only for mitochondria, nuclei and other roundish organelles.
  The paper tests nothing like our chips, MEMS, photonics or metalenses.
- ViT-B or ViT-L are the recommended sizes.

### 2. Checked the computer (2026-12-15)

Apple M5, 10 cores, 16 GB memory, 227 GB free disk. PyTorch can use the Mac's GPU ("MPS").

### 3. Installed the model software (2026-12-15)

Installed in its own conda environment, `microsam`, so the team's `pyproject.toml` and `uv.lock` are unchanged:

```bash
conda create -y -n microsam -c conda-forge --override-channels python=3.11 micro_sam=1.9.1
```

| Item | Version |
|---|---|
| Python | 3.11.18 |
| micro_sam | 1.9.1 |
| PyTorch | 2.10.0 |
| torch_em | 0.10.11 |
| Default SAM ViT-B weights | `sam_vit_b_01ec64.pth`, SHA-256 `ec2df627...eb8c912` |

micro_sam 2.0.2 was available. 1.9.1 was chosen to stay closer to the paper's version (1.1.1).

### 4. Looked at the existing recordings (2026-12-15)

The only real recordings available were the four small ones in `fixtures/mini/` (seed 1, shrunk 4x).
The GitHub release `fixtures`, which should hold the full recordings, did not exist.

| Specimen | Clearly visible | Not clearly visible |
|---|---|---|
| soimems | Comb fingers, pads, etch holes | - |
| photonic | Pads, ring, heater lines | Grating teeth, buried spiral |
| asic | Bond pads, metal track area | Individual M1-M4 tracks |
| metalens | Whole lens, square test field | Individual pillars |

The asic L1 close-up shows no structures, because it covers only the stage centre.
**Conclusion:** the standard recordings are not enough; each target needs its own close-up.

### 5. First run of untrained SAM: stopped early, no results (2026-12-15)

`runs/sam/baseline.py` (local only, not in git) was written to test untrained models on the four recordings.
Default SAM ViT-B loaded and ran on the Mac's GPU, but the script then crashed because it passed an option
this micro_sam version does not accept (`amg`). It was not rerun, so there are **no accuracy numbers**.

### 6. Set up the branch (2026-12-15)

- Created branch `segment/sam-finetune` in the team repo, up to date with `main` at `d9282f4`.
- `No module named 'microscopy'` on this Mac: macOS keeps marking the package's `.pth` link file as hidden, and
  Python ignores hidden `.pth` files. Clearing the flag (`chflags nohidden`) worked only briefly, so scripts are
  run with `PYTHONPATH=src` instead.

### 7. Scouting in the sandbox, seed 1 (2026-12-15, in progress)

`scripts/scout.py` visits a list of places, runs the sandbox's automatic focus, stigmator and contrast at each one,
and saves the image with all its settings. It resumes where it left off.

| Specimen | Images | Result |
|---|---|---|
| soimems | 6 of 6 | All clear, 89 s, 47 requests |
| photonic | 2 of 9 | Grating teeth clear at 60 um wide; then the server became busy |
| asic, metalens | none yet | Waiting for the server |

The server answered `503 busy` to new sandboxes. `/v1/info` still worked and no old session was open, so the
cause was not on our side.

Findings (soimems):
- Moving fingers attach to the block with holes; fixed fingers attach to the anchor.
- At 120 um wide the attachment is visible. At 30 um wide the two types look almost the same.
- At 0.5 rad tilt the finger side walls are visible.

### 8. Masks for soimems seed 1 (2026-12-15, finger types and outlines approved by Varrun)

Each structure is described once in real-world micrometres (`segmentation/geometry/soimems-1.json`), then
`scripts/make_masks.py` projects it onto every flat image. One correction therefore fixes all images.

```bash
PYTHONPATH=src uv run python scripts/make_masks.py segmentation/geometry/soimems-1.json runs/sam/scout
```

- Classes: 0 background, 1 moving finger, 2 fixed finger, 3 anchor, 4 moving body (the block with holes).
  "Moving body" was added to the team's list because it tells the two finger types apart.
- Springs, leads, pads and the outer frame are background.
- 5 images masked. The tilted image was skipped, because flat shapes do not describe side walls.
- Check against the bright edge lines in the images: 95 % of finger edges within 0.18-0.32 um on the four
  close-ups (a finger is about 3.3 um wide). On the overview the automatic check was unreliable, because fingers are
  only about 8 pixels thick; it was checked by eye.
- The left anchor's outer edge lies outside every image and is assumed to mirror the right one.

### 9. Training-frame generator (2026-12-15)

`src/microscopy/segment/crops.py` turns one clean image plus its geometry into many challenge-like frames:
random zoom (60-220 um wide), any rotation, tilt, blur, noise, contrast and half-resolution scans, in three levels
(mild, medium, severe). The mask is painted from the geometry at the same positions, so it stays exact and sharp.

```bash
PYTHONPATH=src uv run python -m microscopy.segment.crops segmentation/geometry/soimems-1.json runs/sam/scout runs/sam/crops --n 30
```

- 30 sample soimems frames were made; the first 9 were checked by eye and line up with their masks.
- Frames with fingers must also show part of the anchor or moving body, otherwise the finger type can't be told.
- Tests: `tests/test_segment.py` (3 pass). The approved soimems masks are unchanged by the code move.
- Not modelled: side walls seen when tilted, and how contrast changes with beam voltage or detector.

**Challenge start settings** (from `docs/challenges.json`): 2.5-8 kV, standard detector in 10 challenges and
backscatter in 6, 88-170 um wide, tilt 0.39-0.59 rad, any rotation. The first scouting images used 15 kV and mostly
the standard detector, so images at challenge-like voltages are needed too.

### 10. Scouting rounds 1 and 2 (2026-12-15)

Round 1: all 28 seed-1 images taken. Every target is visible, including the buried spiral, M1-M4 and single pillars.
M1 and M3 tracks run sideways, M2 and M4 up and down, and their thickness differs.

**Problem found:** images were taken while the first scan with new settings was still running, so the top rows could
be stale (blurred or differently lit). `scripts/scout.py` now waits for a fresh full scan. The round 1 images are
fine for finding targets but should not be used for training. The sample frames from step 9 used them too, so they
must be regenerated. The masks are not affected.

Round 2 (`runs/sam/scout/shots2.json`, 20 images, finished) and a voltage test (`shots3.json`, 11 images, finished)
brought the total to 59 images.

**Seeds differ in layout.** Seeds 2 and 3 of soimems have the same kinds of parts as seed 1, but different positions,
sizes, spacings and numbers of fingers and holes. The seed 1 mask, placed on seeds 2 and 3, clearly did not fit.
Each seed therefore needs its own geometry file. It also means that testing on an unseen seed is a fair test.

**Voltage and detector change the look, not the positions** (soimems at 2.5, 4 and 8 kV, standard and backscatter):
thin edges at low voltage, bright anchor metal with backscatter. One geometry file covers all settings of a seed.

**Surface charging** (the `charging` readout) affects photonic and metalens, which have insulating surfaces. Images
wash out, go black or shift slightly. It never appeared on soimems or asic.

| Specimen | What worked |
|---|---|
| photonic (grating, 20 um wide) | 2.5 kV standard detector: sharp, no charging. 5 kV backscatter: no charging, fainter |
| metalens (pillars, 8 um wide) | 5 kV: pillars clear with either detector, but still charging. 2.5 kV standard: no charging, but pillars hard to see |
| asic | 15 kV standard and 5 kV backscatter both clear, no charging |

**Bond pad:** at 15 kV (standard detector) a fainter border is visible around the bright pad. At 5 kV backscatter only
the bright square is visible. The border is probably the metal under the passivation, which the pad challenge counts.

### 11. soimems training images (2026-12-15)

Recorded 96 images: 6 seeds (1, 2, 3, 4, 6, 7) x 4 views x 4 settings. All succeeded on the first try.

- Views: whole device (600 um wide), left comb, body, right comb (240 um wide each).
- Settings: 15 kV, 8 kV and 2.5 kV with the standard detector (ETD), and 5 kV with backscatter (BSE).
- Seeds 1-4 are for training, 6 for validation, 7 for the final test.
- Shot lists: `segmentation/shots/soimems-find.json` (wide shots used to aim) and `soimems-train.json`.

### 12. Masks for seeds 2, 3, 4, 6, 7 (2026-12-15)

Each seed has a different layout, so each needs its own geometry file. `scripts/fit_soimems.py` drafts it from the
15 kV images, starting from rough positions read off the overview by eye (`soimems-guess.json`):

- Edges are found where brightness jumps between the dark surroundings and a structure's bright rim.
- A finger touching the body is "moving"; one touching an anchor is "fixed".
- Fingers are fitted as an evenly spaced comb. Worst misfit 0.29 um (seed 3), at most 0.09 um on the other seeds.
- On seed 7 the comb is taller than the close-ups, so the outer rows were added from the overview.
- Etch holes are assumed to be 7.2 um, the size measured on seed 1.

Check: run on seed 1, the script overlaps the approved hand-made masks by 96-98% (IOU) for every class.

| Seed | Moving / fixed fingers per side | Finger spacing (um) | Holes |
|---|---|---|---|
| 2 | 9 / 9 | 19.96 | 9 x 9 |
| 3 | 12 / 12 | 14.48 | 11 x 9 |
| 4 | 9 / 9 | 13.48 | 9 x 9 |
| 6 | 8 / 8 | 15.97 | 9 x 7 |
| 7 | 12 / 12 | 16.48 | 9 x 11 |

Seeds 3 and 7 have extra thin arms running under the fingers and behind some holes. They are labelled background.

### 13. Training script and speed tests (2026-12-15)

`src/microscopy/segment/train.py` fine-tunes Meta's original SAM ViT-B (94.0M parameters, all trainable) to give every
pixel one of the 5 soimems classes. Training frames are generated on the fly; validation uses 24 fixed frames from seed 6.
It saves the best and the latest checkpoint and can resume.

| Test | Speed | GPU memory |
|---|---|---|
| Full model, as is | 33.8 s per step (Mac ran out of memory and swapped; stopped) | 11.8 GB |
| Full model, recomputing encoder blocks instead of storing them | 4.4-6.6 s per step | 4.9-5.2 GB |

The second version is used, so the image encoder does not have to be frozen. Stopping and resuming was tested and works.
The speed-test models (30-50 steps) are far too short to mean anything and are not results.

Check by Varrun: asked about one spot on seed 7 (fingers looking merged, a white line behind two of them). Compared with
the close-up: the fingers are separate and the outlines fit; the line is the edge of an extra arm under the fingers.
Varrun then gave the go-ahead for training.

### 14. Overnight trial run `soimems-trial` (started 2026-12-15 19:43)

Full ViT-B, nothing frozen, 1024x768 frames, batch size 1, learning rate 1e-5 (1e-4 for the new output layers), 480
minutes, trained on seeds 1-4, scored every 250 steps on 24 fixed frames from seed 6.

`scripts/train_supervised.py` runs it and restarts it from the last checkpoint after a crash or 20 minutes without
output, always with the same settings. Tested beforehand on a throwaway run with a forced crash, a forced freeze and a
damaged checkpoint: it recovered from all three. `scripts/watch_training.sh` reports when it ends or needs help.

```bash
caffeinate -is <microsam python> scripts/train_supervised.py --name soimems-trial --minutes 480 \
  --train-seeds 1 2 3 4 --val-seeds 6 --val-every 250 --val-frames 24 --workers 2
```

### 15. Results of `soimems-trial` (2026-12-16)

Finished at 03:44 after 480 minutes and 5892 steps, with no crashes, restarts or skipped frames. The last checkpoint
was also the best on seed 6. It was then scored once on 60 generated frames from seed 7, which was not used for training
or for choosing the checkpoint (`src/microscopy/segment/evaluate.py`). Scores are IOU (overlap, 1.0 = perfect).

| Part | Seed 6 (24 frames, used to pick the checkpoint) | Seed 7 (60 frames, test) |
|---|---|---|
| Moving body | 0.978 | 0.978 |
| Anchor | 0.943 | 0.953 |
| Moving finger | 0.851 | 0.651 |
| Fixed finger | 0.881 | 0.667 |
| Average of the four | 0.914 | 0.812 |

Seed 7 by difficulty: mild 0.967, medium 0.754, severe 0.736. 41 of the 60 frames score 0.9 or more; 10 score below 0.75.

What goes wrong on seed 7: 15.6% of moving-finger pixels are called fixed and 10.6% of fixed-finger pixels moving; a
further 7-8% of finger pixels are missed. In the worst frame (0.015) the finger outlines are right but every type is
swapped: only a sliver of the body is in view and the model took it for an anchor. Other bad frames are very noisy.

Limits: these are generated frames, made by cropping, rotating and adding noise to clean recordings. The model has not
been tested on images recorded directly at the challenge settings, or on tilted views.

### 16. Shared with the team (2026-12-16)

Added `src/microscopy/segment/predict.py` (runs the model on any image) and `segmentation/README.md` (how to use the
model and what each file is for). The model is too big for git, so a folder was prepared for Google Drive: the model,
test results, an example, and a zip of the 96 training recordings with their masks.

### 17. Test on tilted, challenge-like sandbox images (2026-12-16)

Sandbox only, seed 6 (so seed 7 stays clean). No challenge was started.

**How tilt and rotation move the picture.** Seven wide calibration images (`soimems-tilt-calibration.json`), each
matched to the known outlines. The measured 2x2 matrices agree with this rule to within about 0.002-0.006:

`image = R(srot) * squash_y(cos tilt) * R(rot) * (world + stage) + slide`

- `srot` (scan) and `rot` (stage) turn the picture the same way, but tilt acts between them.
- Tilting slides the view "up" (before scan rotation) by 84.5 um * sin(tilt): 40.5 um at 0.5 rad.
- `src/microscopy/instrument/scene.py` (the team's simulator) uses a guess that adds both rotations together and has no
  slide, so it differs from the real instrument when tilted. Not changed; Brendan still has to be told.

The rule is in `segment/geometry.py` (`view_matrix`, `frame_world_um`).

**Test images.** 24 images (`soimems-challenge-like.json`): the hv, detector, spot, dwell, resolution, working distance,
zoom, tilt and both rotations of the four MEMS challenges, at 3 places, each tilted and untilted. Focus, stigmation and
contrast were set by the auto procedures, so the images are sharp. The challenges lock those autos and start misaligned.

**Scores** (IOU, `scripts/test_real_views.py`). The correct mask is placed with the rule and nudged by at most 1.2 um.

| | Moving finger | Fixed finger | Anchor | Body |
|---|---|---|---|---|
| Tilted, model alone | 0.64 | 0.67 | 0.95 | 0.96 |
| Tilted, with touch rule | 0.82 | 0.80 | 0.95 | 0.96 |
| Untilted, model alone | 0.72 | 0.74 | 0.97 | 0.96 |
| Untilted, with touch rule | 0.86 | 0.85 | 0.97 | 0.96 |

Counting both finger types as one class, fingers score 0.86 tilted and 0.92 untilted: they are found, the type is the
problem. 26% of moving-finger pixels were called fixed when tilted (20% untilted), but only 1-3% the other way round.

- **Touch rule** (tried on the same predictions): take the biggest anchor or body region in view; fingers touching it get
  its type, all others the other type. It rescues the images where nearly every finger was called fixed (0.06 -> 0.80),
  but makes some already good images worse (worst: 0.96 -> 0.78). The cause of those has not been checked.
- **Majority vote per finger** helped less (tilted 0.66 / 0.69): it cannot fix a finger that is mostly the wrong type.
- First scoring attempt discarded: the automatic matching had slid two correct masks 3 and 9 um off. Limited since.

Limits: one device, the same one used to pick the checkpoint, and the touch rule was designed on these images. Side walls
count as background, so this says nothing about measuring finger height.

### 18. Finger-type rule improved, then checked on seed 7 (2026-12-16)

`src/microscopy/segment/fingers.py` replaces the touch rule of section 17. New: a finger whose attached end is outside
the picture takes the opposite type of its nearest decided neighbour, because the types alternate.

| Finger IOU (moving / fixed) | Model alone | With rule |
|---|---|---|
| Seed 6, 12 tilted sandbox images (rule designed on these) | 0.64 / 0.67 | 0.86 / 0.85 |
| Seed 6, 12 untilted sandbox images (rule designed on these) | 0.72 / 0.74 | 0.93 / 0.92 |
| Seed 7, 60 generated frames (check) | 0.65 / 0.67 | 0.60 / 0.62 |

**The rule helps on sharp images but fails the check on noisy ones.** On seed 7 the average of the four classes goes
0.967 -> 0.968 on mild frames, 0.754 -> 0.777 on medium, and 0.736 -> 0.668 on severe. 12 frames got worse (10 of them
severe) and 4 better. Why has not been checked. It is therefore not applied by `predict.py`. Seed 7 has now been used to
judge the rule, so further tuning needs another unseen seed for its final check.

### 19. Recording photonic, asic and metalens (2026-12-16)

- 24 wide shots (`other-find.json`) to locate the parts on seeds 1, 2, 3, 4, 6, 7.
- 14 test shots (`other-charging-test.json`) at 100-240 um wide, seed 1: the `charging` readout stayed off in all of
  them, at 2.5-15 kV. The charging seen in section 10 was in much tighter views.
- The buried spiral is not visible at 7 kV (backscatter) but clear at 15 kV.
- Single metalens pillars cannot be made out at 100-130 um wide.
- Training lists: `asic-train.json` (96 images), `photonic-train.json` (96), `metalens-train.json` (90), recorded one
  after another by `scripts/record_all.sh`. All recorded.
- **24 metalens images retaken.** The 10 um pillar close-ups burned a dark mark into the test lattice, which showed in the
  later 5 kV and 6.5 kV images of the same device. Those images were set aside (`runs/sam/burned/`) and retaken on fresh
  devices. The shot list now takes the close-ups last.

### 20. asic masks (2026-12-16, approved by Varrun)

96 images recorded (4 views x 4 settings x 6 seeds), all on the first try. `scripts/fit_asic.py` drafts the geometry.

- The passivation window is a staircase of five equal 48 um steps, x = 300 to 540 um, in the same place on all 6 seeds:
  M1, M2, M3, M4, empty. Track sizes and pad sizes differ between seeds.
- **Whole steps are labelled (m1_band ... m4_band), not single tracks.** At challenge zoom a track is a few pixels wide,
  finer than SAM's mask output (1/4 of the image resolution). Single track edges are left to the measuring code.
- `bond_pad` is the full aluminium square including the fainter rim under the passivation, as the challenge defines it.
  Measured sides: 67.0, 70.0, 80.9, 62.1, 70.0, 80.9 um (seeds 1, 2, 3, 4, 6, 7). The lead below it is background.
- `open_window` is the empty fifth step.

### 21. photonic masks (2026-12-16, approved by Varrun)

`scripts/fit_photonic.py` drafts the geometry. Classes: cladding_window, nitride (block and tapers), grating, heater, spiral.

- Windows, block and grating outer ends are in the same place on all 6 seeds. The heater, the spiral and the length of the
  grating differ.
- Grating and spiral are labelled as whole areas, not single teeth or turns (too fine for SAM's mask output).
- The spiral is two interleaved arms around the heater's centre, starting at a radius of 60, 70 or 80 um, with 4 turns
  (seeds 1, 2, 4) or 6 (seeds 3, 6, 7). Seed 6 needed a start value read by eye.
- The spiral is only labelled in images taken at 10 kV or more. At 7 kV it is faint on some seeds and invisible on others.
- **The picture moves when the beam voltage changes**: in the heater images by up to about 1.2 um at 7 kV and 3 um at 5 kV,
  relative to 15 kV (seed 7: hardly at all). The shifts are measured by matching the heater's edges, stored in the
  geometry files, and used for the masks and the training frames. On seeds 2, 3 and 7 no heater bend is in view, so their
  up/down shift is not known and not corrected. Shifts of the other specimens were not corrected.
- On seeds 2, 3 and 7 the heater's top and bottom were read from the blurred wide images (about 1.5 um uncertain); they lie
  outside the training images.

### 22. metalens masks (2026-12-16, approved by Varrun)

`scripts/fit_metalens.py` drafts the geometry. Classes: lens, test_lattice. Both are whole areas, not single pillars.

- Lens radius: 218.5, 200.5, 155.6, 188.5, 205.6, 154.7 um (seeds 1, 2, 3, 4, 6, 7), from 630-800 edge points each, which
  typically lie 0.25 um from the fitted circle.
- The lattice is a square of about 59.8 um on every seed. The alignment cross is background.

### 23. Four specimens in one model, handed over for training (2026-12-16)

The full training will be done by Brendan on a GPU: instructions in `segmentation/TRAINING.md`.

- `train.py`, `evaluate.py` and `predict.py` now handle several specimens: 18 classes in one shared list. Scores and
  predictions only allow the classes of the specimen in the picture. An NVIDIA GPU is used if there is one (not tested).
- **54 wider pictures added** (280 um, seeds 1-4, 6, 7: 36 photonic couplers, 18 metalens lattices). The first close-ups were so
  tight that rotated training views rarely fitted. Out of 30 frames per device, the lattice went from 1-9 to 15-17 and the
  grating from 2 to 7-8. The approved geometry was used unchanged and fits the new pictures.
- Checked: the trial model gives exactly the same mask as before; a supervised run starts and finishes; resuming, batch 2,
  the holdout-seed guard and the guard against mixing different class lists work.
- **Learning check** (21 min, 165 steps on the Mac, 5.7-7.3 s/step, 4.9 GB): loss fell from about 4.1 to about 2.5 by step 90.
  Mean score on seed 6 (24 frames) was 0.139, 0.161 and 0.158 at steps 60, 120 and 165. The model outlines the right shapes on
  all four specimens but mostly gives them the wrong class. Far too short to judge the final quality: the trial took 5,892
  steps for one specimen. This run only shows that the code works.

### 24. SegFormer-B1 instead of SAM, all four specimens (2026-12-16/17, Brendan)

**Why.** SAM ViT-B is a 96M-parameter model built to outline one prompted object; here it is used to give every pixel a
class, and its masks are 1/4 of the image size. SegFormer (Xie et al., NeurIPS 2021) is built for exactly that, with 14M
parameters and an ImageNet-trained encoder. Same frames, loss, validation, checkpoints and supervisor: only the model differs
(`--arch segformer`; needs `transformers` in the `microsam` env, 5.27.1 used).

**Speed on an Apple M4 Pro (24 GB):** SAM 1.86 s/step, SegFormer 0.32 s/step (5.2-5.8 GB). Batches above 1 fail in the
backward pass on MPS (PyTorch 2.10), so the code refuses them there.

**Run `segformer`.** Batch 1, lr 6e-5 (10x for the new decoder), constant; validation every 1,000 steps on 144 seed-6
frames; 480 minutes in two parts (240 + 240), 80,124 steps, no restarts. Checkpoint picked on seed 6: step 77,000 (0.869).
Mean of the seed-6 checks per 10,000 steps: 0.74 (20-30k), 0.78, 0.81, 0.83, 0.82, 0.83 (70-80k): flat after about 50k.

**Test on seed 7** (60 generated frames per specimen, scored once, `evaluate.py`; nothing was chosen by it):

| Specimen | Mean IOU | Classes | Frames below 0.75 |
|---|---|---|---|
| soimems | 0.865 | moving finger 0.80, fixed finger 0.77, anchor 0.91, body 0.98 | 7 of 60 |
| asic | 0.656 | bond pad 0.96, open window 0.72, M4 0.70, M3 0.68, M2 0.60, **M1 0.28** | 27 of 60 |
| photonic | 0.783 | nitride 0.90, cladding window 0.85, heater 0.75, grating 0.71, spiral 0.70 | 12 of 60 |
| metalens | 0.955 | lens 0.98, test lattice 0.93 | 2 of 60 |

**Against the soimems trial (SAM), same 60 seed-7 frames:** 0.865 vs 0.812; fingers 0.80 / 0.77 vs 0.65 / 0.67. Finger-type
mix-ups fell from 15.6 % / 10.6 % of finger pixels to 4.7 % / 5.8 %. SAM is still better on anchors (0.95 vs 0.91) and on
the noisiest frames of seed 6. On seed 6 (60 frames, used to pick both checkpoints) the step-40k model scored 0.905 vs 0.890.

**Weak spots.** M1 band: 40 % of its pixels called background, 18 % M3 (both run sideways). The bands sit in the same place
on every recorded seed (entry 20), so choosing M1-M4 by stage position may be more reliable than the model. Severe frames:
0.44 (asic) to 0.90 (metalens).

**Not done.** No test on real challenge-start images (misaligned, tilted, 1.5 kV), no inference-time measurement inside the
pipeline, and the uv environment that runs the pipeline has no PyTorch.

Model: `runs/sam/models/segformer/best.pt` (55 MB) on Brendan's Mac.

## Where things are

| What | Where | In git? |
|---|---|---|
| This log | `docs/SAM_LOG.md` | yes |
| Recordings | `fixtures/<specimen>/<seed>/` | no (too big) |
| Mask geometry | `segmentation/geometry/` | yes |
| Scouting shot lists (rounds 1-3) | `segmentation/shots/` | yes |
| Scouting images, masks, overlays | `runs/sam/scout/<specimen>/<seed>/` | no |
| Training images, masks, overlays | `runs/sam/train/<specimen>/<seed>/` | no (zip on the team's Drive) |
| Trained models | `runs/sam/models/<name>/` | no |
| Experiments and outputs | `runs/sam/` | no |
| Model software | conda environment `microsam` | no |
| Downloaded model weights | `~/Library/Caches/micro_sam/models/` | no |

## Recreating the images (they are not in git)

The 59 scouting images and the sample training frames are too big for git and exist only on Varrun's laptop.
To make them again you need your own API key in `.env`. The scouting script closes any sandbox you have open.

```bash
# 1. Scouting images (sandbox only, nothing is submitted). Safe to rerun: finished images are skipped.
for n in 1 2 3; do
  PYTHONPATH=src uv run python scripts/scout.py segmentation/shots/shots$n.json runs/sam/scout
done
# 2. Masks and overlays for soimems seed 1
PYTHONPATH=src uv run python scripts/make_masks.py segmentation/geometry/soimems-1.json runs/sam/scout
# 3. Sample training frames
PYTHONPATH=src uv run python -m microscopy.segment.crops segmentation/geometry/soimems-1.json runs/sam/scout runs/sam/crops --n 30
```

The same structures appear in the same places, but the images will not be pixel-for-pixel identical. In particular,
the original round 1 images (`shots1.json`) were taken before the stale-scan fix, so new ones may look different:
cleaner on soimems and asic, but possibly more washed out on photonic and metalens because of charging.

## Rules followed

- Sandbox only: never start, submit or give up a scored challenge.
- Seeds divisible by 5 are never used for training or tuning.
- `/samples/*` and `/designer/*` are off limits.
- API keys are never printed or committed.
