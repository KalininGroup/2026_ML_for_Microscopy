# Multiscale Registration for Electron Tomograms — working notes

This is the running log, oldest first. For the finished method and results see `README.md`.
Paths in the first sections (`scripts/stream_index.sh`, `colab/`, `data/`) are outside this repo, in its parent folder.

## Layout
- `ML4MicroscopyHackathon3/` — clone of the RFI starter repo; venv at `.venv` (`pip install -e .`)
- `scripts/stream_index.sh` — streams a Zenodo `.tar.zst` without saving it: writes a full listing
  and extracts only small metadata (mdoc/star/xml/...). Usage: `scripts/stream_index.sh <rec> <file> <outdir>`
- `data/<set>/listing.txt` + `data/<set>/meta/` — output of the above

## Activate
    source ML4MicroscopyHackathon3/.venv/bin/activate
    jupyter lab ML4MicroscopyHackathon3/example.ipynb   # needs %matplotlib widget (ipympl)

## Dataset (Zenodo community vcc01, CC-BY-4.0, murine cells)
| record   | content                    | size     |
|----------|----------------------------|----------|
| 24986409 | Isonet HighMag (.tar.zst)  | 41.1 GB  |
| 24981332 | Isonet MediumMag (.tar.zst)| 23.2 GB  |
| 24980867 | Isonet LowMag (.tar.zst)   | 37.7 GB  |
| 24967910 | WARP all mags (.tar.xz)    | 116.7 GB |

URL: `https://zenodo.org/records/<rec>/files/<file>?download=1` (~3.7 MB/s measured).
Archive layout (MediumMag): `MediumMag/warp_tiltseries/reconstruction/{deconv/,...}/*.mrc`, ~755 MB per tomogram.

**Disk: only ~13 GB free.** Never download whole archives. Once listings are in, extract only the
chosen tomograms by streaming: `curl ... | zstd -dc | tar -xf - --include '<path>'`.
Priority is high↔medium registration (14 high-mag tomograms vs 1 medium).

## Starter-code findings
- No `align` function exists yet: only scoring (`compare.py`) and IO helpers (`utils.py`).
- 3D scoring (`check_correlations_3d`) works on mock data: SSIM 0.81 at the true transform, dropping with shift.
- Convention: matrices are scipy `affine_transform` *pull* matrices in (z, y, x) order mapping
  high-mag voxel -> low-mag voxel (scale = pixel_high/pixel_low, translation = offset in low-mag voxels).
- **Bug in example 2D cell:** 3D->2D conversion takes `M[:2,3]` (z,y translation) instead of `M[1:3,3]` (y,x),
  and the `M[:2,:2]` block instead of `M[1:3,1:3]`. With the fix the true transform scores best (0.36 full-Z
  projection, 0.59 when projecting only the matching Z slab).
- `compare_structural_similarity_2d` normalises its inputs in place (`-=`, `/=`): pass copies / float arrays.
- `pyproject` setuptools_scm writes `src/et_tools/_version.py` (stale name, harmless).

## Initial geometry (from metadata, to fill in)
Use mdoc `StagePosition`/`ImageShift`/`PixelSpacing` (`utils.get_mdoc_info`) + MRC voxel size for an initial
scale+translation guess, then refine (e.g. phase correlation on projections → 3D intensity-based refinement).

## Getting the data (Colab → Google Drive)
Laptop is too slow/small for the archives, so `colab/download_data.ipynb` streams MediumMag + HighMag on a Colab
machine, keeps only `*/reconstruction/*` + metadata, and copies them to `My Drive/ET_hackathon/isonet/`
(plus full `*_listing.txt` of each archive). Set `INCLUDE_LOWMAG = True` in cell 1 to add LowMag.
Known so far: HighMag tomos 11 Å/px, ~83 MB each (ts_001…015, 14 total); MediumMag ts_014 at 40 Å/px, 755 MB
(`corrected_tomos/*_iter30.mrc` = final Isonet output). Initial high→medium scale ≈ 11/40 = 0.275.

**Chosen route: Kaggle** — `kaggle/download_data_kaggle.ipynb` (Internet On, Accelerator None, Save & Run All).
Unpacks to scratch, then saves to `/kaggle/working/isonet` in priority order under 19 GB:
metadata → high-mag tomos → medium `corrected_iter30` → other medium/low → deconv → masks.
Turn the output into a Kaggle Dataset to attach it to the alignment notebooks. No GPU needed for download or (likely) alignment.

## Alignment code (in ML4MicroscopyHackathon3/)
- `src/hackathon_alignment/align.py` — `align_volumes(low, high, scale)` / `align_mrc(low_path, high_path)`.
  Returns a 4x4 matrix (high voxel → low voxel, z,y,x; same convention as `check_correlations_3d`) plus quality
  numbers: final NCC, coarse PSR + angle contrast (is the match unique?), stability from perturbed restarts (nm).
  Steps: resample high onto low grid → 2D masked NCC over all in-plane angles → z sweep → 3D refine
  (in-plane angle, 2 tilts, shift, scale), coarse-to-fine. `flips=` option tests mirrored handedness.
- `src/hackathon_alignment/synthetic.py` — synthetic pairs with known transform; `tests/test_align.py` (pytest, 5 pass).
  Recovers 37°/211°/120° rotations + tilts to ~0.1 low voxel (~0.4 nm at 40 Å).
- `src/hackathon_alignment/report.py` — overlay PNG (footprint on low projection, high vs warped low, checkerboard).
- `scripts/run_alignment.py --low <medium.mrc> --high "<glob>" --out <dir>` — batch run → results.json,
  summary.csv, PNGs, organiser SSIM. ~6 s per volume on synthetic data (CPU).
- Fixed the 2D axis bug in `example.ipynb` (uses the y/x block now).
- Not yet handled: 2D tilt-series/micrograph registration; non-rigid distortion; medium↔low (same code should work).

## Download result (2026-12-15, Kaggle `et-multiscale-download` v2)
Both IsoNet archives streamed fully (~75 min at ~4.5 MB/s/stream). Reconstruction folders held 110k files / 72 GB
(mostly IsoNet training subtomograms + model .h5). Saved 19 GB by priority; all tomograms kept.
Per high-mag ts (14, ts_001…015): `HighMag/warp_tiltseries/reconstruction/{G04_L15_ts_XXX_11__00Apx.mrc, deconv/…,
corrected_tomos/…_corrected_iter{10,20,30}.mrc, isonet_mask/…}` (83 MB each); duplicates under `warp_selected_tiltseries/`.
Medium: `MediumMag/warp_tiltseries/reconstruction/{deconv/, corrected_tomos/…_iter{10,20,30}}` ts_014 (755 MB).
**No .mdoc/.xml/.star metadata in the IsoNet archives** (probably only in the WARP archive).
Gotcha: `kaggle kernels output --file-pattern` only searches the first page of output files → unusable with 110k files.
→ Alignment runs on Kaggle: `kaggle/align_v5/` (notebook `et-multiscale-align`, reads the download output as input,
writes a clean `/kaggle/working/data` copy + `results/isonet_high_to_medium/`).

**Update (17:30):** the download notebook's output can't be reused. When attached to another notebook it's mounted via
gcsfuse, which can't reach files 6+ folders deep (0/118 tomograms readable). New approach, in `kaggle/align_v5/` (v5):
the alignment notebook streams Zenodo itself and **stops early**, because all needed files sit at the start of the
archives (high: IsoNet iter30 by 7.3 GB, raw/deconv by 2.3 GB of 46 GB; medium: iter30 by 1.9 GB of 26 GB).
Saves flat folders `/kaggle/working/data/{high_isonet,high_raw,high_deconv,medium_isonet,medium_deconv}` (~5 GB),
then aligns high_isonet → medium_isonet.

## v5 free-fit results (2026-12-15) → results/v5_free_isonet/ (in this repo)
- Early-stop streaming worked: all 44 tomograms in ~28 min (7.3 GB read of 72 GB). Alignment ~2 h CPU.
- 9/14 consistent: in-plane ~1°, relative scale ~1.034, small tilts, NCC 0.34–0.50.
  Confident (restarts agree): 003, 004, 009, 011, 012, 013, 015. Unstable: 001, 005, 010.
  Failed (wrong angle 82–303°, NCC ≤0.27): 002, 006, 007, 008.
- Organiser SSIM is low everywhere (0.07–0.25) and ranks failed ts_002 highest → not usable alone.

## Joint fit (kaggle/jointfit/, Kaggle et-multiscale-jointfit)
- `shared_parameters()` in align.py: median rotation/tilt/scale of confident free fits
  (leave-one-out per tomogram). From v5: angle 1.07 ± 0.17°, scale 1.035 ± 0.003.
- `align_volumes_constrained()`: angle ±3°, tilts ±4°, scale ±1.5% around the prior;
  top-6 positions from the 2D search refined in 3D; margin = NCC gap best vs runner-up.
- `scripts/run_joint_fit.py`: labels each tomogram reliable / uncertain / unreliable
  (NCC ≥ 0.2, margin ≥ 0.03, restart median ≤ 1 vox) and reports free-vs-joint distance.
- Notebook reads tomograms from the v5 output (falls back to Zenodo streaming), 4 CPU processes.
- Regenerate notebook: `.venv/bin/python kaggle/jointfit/make_notebook.py`

## Joint-fit results, intensity evidence (2026-12-15) → results/joint_isonet/
- 8 reliable (003, 004, 007, 009, 011, 012, 013, 015), 4 uncertain (001, 002, 005, 010), 2 unreliable (006, 008).
- Rescued vs free fit: 002 and 007, which had the wrong angle in the free fit.
- Robustness (`joint_raw`, `joint_deconv`): reliable tomograms land within 1–7 nm of the IsoNet positions.

## Multi-evidence design (agreed plan)
- Evidence channels on a slab projection of the medium tomogram (z 0–50; the specimen sits in about z 0–40):
  intensity, membrane (skimage `sato`, black ridges, sigmas 1/1.5/2), learned (Siamese CNN).
- Fusion = mean of z-scored maps (`channels.fuse`). Position comes from the 2D fused map; 3D only polishes (±3 vox).
- Global step: `--occupied-from` excludes candidates overlapping a placed footprint by >25%.
- Fused-mode margin is in z units: `MIN_MARGIN_Z = 4.0`. **Chosen after seeing the data:** placed tomograms have
  7.4–22.7, ts_008 has 2.1. Say this in the write-up.

## 2D ablation → results/ablation/ablation_2d.csv
Mean margin_z over the 12 placed tomograms: intensity_full 8.7, intensity_slab 12.0, membrane_slab 15.4,
fused 17.7. Every channel finds the reference position for all 12. Slab alone helps; membrane helps more.

## Fused-evidence joint fit (GitHub Actions, overnight 2026-12-15/16) → results/joint_fused_{isonet,raw,deconv}/
- Same 8/4/2 split. Placed positions are within 12 nm of the intensity fit, except 005, which moved 56 nm.
- The uncertain ones all fail on restart spread alone (5–59 nm; limit 1 voxel = 4 nm); margins are fine.
- 006 → (y 961, x 145), 008 → (268, 133). The three reconstructions agree within 17–69 nm, and the two form a
  left-hand column with 015 and 007, but their 3D NCC is weak (0.12 / 0.25), so they stay unreliable candidates.
- Occupied-area exclusion doesn't change 006 or 008.

## Medium → low (GitHub Actions `low-medium.yml`) → results/free_medium_to_low/
- Low-mag ts_016: 982×1004×1004 at 140 Å. Free fit, all angles in 2° steps.
- Result: angle 2.1°, scale 0.987, NCC 0.544, PSR 14.1, angle contrast 0.45, restart spread 0.02 vox (0.29 nm),
  organiser SSIM 0.49. Overlay matches by eye.
- High→low = `M_lm @ M_mh` (used in panel C of the summary figure).

## Final outputs (2026-12-16)
- `scripts/make_final_figure.py` → `results/final_summary_figure.png` (footprints, cross-reconstruction
  agreement, three-magnification view).
- Re-exported volumes from the fused fit → `results/joint_fused_isonet/aligned/` (2.2 GB MRC, local only;
  `transforms.json` and `mosaic_preview.png` committed). In the mosaic, membranes run continuously across box edges.
- `docs/slides_outline.md`.

## Learned channel (Kaggle GPU, `kaggle/learned/`, notebook et-multiscale-learned)
- `learned.py`: two small CNN encoders (8 ch, width 32, dilations 1/2/4/2), correlation over ±32 px offsets,
  cross-entropy on the true offset, trained on our own reliable placements. Leave-one-out over the 12 placed
  tomograms, then a final model scores 006 / 008.
- The first attempt on a GitHub CPU runner hit the 340-min limit. Its log was empty because grep buffered the
  piped output, so now logging is line-buffered and each fold writes `learned_channel.partial.csv`.
- GPU budget: ≤3 h of the remaining ~4 h Kaggle quota; started ~10:57 on 2026-12-16, finished 12:01
  (3772 s on cuda, about 63 GPU minutes). Outputs in `results/learned/`.
- Training anchors were the 8 reliable tomograms: leave-one-out over those, and the final model scored the
  4 uncertain ones plus 006/008 (none of these were in training). 2000 steps per fold.
- Reference positions for scoring came from the intensity joint fit (`joint_isonet`), so the classical numbers
  differ slightly from `ablation_2d.csv` (fused 17.8 here vs 17.7 there).
- **Result:** the learned channel alone hits 12/12, but its mean margin is 6.6 z (intensity 12.0,
  membrane 15.4). fused_all 17.5 vs fused_classical 17.8 → **no gain; not used in the final pipeline.**
  The weakest folds were 002 (0.8), 007 (3.8) and 009 (3.9).
- 006: every channel, learned included, picks (960, 145). 008: learned and membrane pick (267–268, 132–133);
  intensity alone picks (318, 633). The learned margins there are only ~1 z (006: 7.0 vs 6.0;
  008: 6.3 vs 5.4), so this is weak independent support, not confirmation.
- Training accuracy reaches 1.00 on the anchors by step ~1000 (it memorises 8 tomograms). More data is the
  obvious fix.

## MIND + NGF (GitHub Actions `joint-fit-mind.yml`, run 49812744995, 2026-12-16) → results/joint_mind{,_ngf}_{isonet,raw,deconv}/
- **MIND** (`channels.mind`, Heinrich 2012): 4 offsets (0, ±2), (±2, 0), Gaussian patch distance, exp(−D/V), each
  channel standardised. `channel_map` averages the per-channel NCC maps. Added as a third fused channel.
- **NGF** (`align.ngf_similarity`, Haber & Modersitzki 2006): mean (∇v·∇t)² / ((|∇v|²+ε_v²)(|∇t|²+ε_t²)),
  ε² = 0.5·mean|∇|². Raw contrast is weak (0.124 at the match vs ~0.10 off target), so the 3D objective is
  J = ½ z(NCC) + ½ z(NGF), z-scored against 16 off-target poses (in-plane shifts 6–20 vox) per tomogram and level.
  Reported `ncc` stays plain NCC; `ngf_3d`, `objective` are extra columns.
- Result, MIND alone: placements identical to the fused fit (0.0 nm); joint-fit mean margin 14.9 → 15.4 z.
  The 2D comparison script (20 px exclusion) gives 17.8 → 22.6 z — a different margin definition, don't mix them.
- Result, MIND + NGF: IsoNet labels still 8 / 4 / 2. Placements move 2–71 nm vs the NCC-only fit (005 most).
  Worst cross-reconstruction shift, median (max): reliable 3.3 (6.9) → 1.6 (3.8) nm; uncertain 37 (61) → 8.9 (27);
  unreliable 52 (69) → 34 (59). Raw: 7/6/1, deconv: 8/5/1.
- **Adopted MIND + NGF as the default** (`run_joint_fit.py`: NGF weight 0.5 when `--evidence fused`).
  Final results → `results/joint_mind_ngf_isonet/` (+ `aligned/`). The NCC-only `joint_fused_*` are kept for comparison.

## Ground-truth benchmark, null test, low-frame export (GitHub Actions `benchmark.yml`, run 49838293008)
- `make_benchmark.py`: synthetic high-mag tomograms cut from the *deconvolved* medium tomogram (source) at
  known poses (prior ± its spread; centres y, x 100–1022, z 3–25), aligned against the *IsoNet* one (target).
  Fine detail: 0.28 of a real high-mag tomogram's variance is at medium-visible scales, the rest added as
  σ = 0.8 px noise; independent noise at 1 and 3 medium voxels, bisected per tomogram to hit a true-pose NCC
  of 0.45 / 0.35 / 0.25 (8 each); ±60° missing wedge about y. Null: 14 real tomograms mirrored in x + 14
  rotated 90°. 4 shards × 13 fits, about 30 min.
- First try with a fixed noise level gave true-pose NCC 0.78–0.90 (too easy), hence the calibration.
- Result: 23/24 within 4 nm; 22 reliable, all ≤ 2.4 nm (median 0.8); 1 uncertain (2.3 nm, margin 3.9 z);
  1 unreliable = the only miss (262 nm, fitted NCC 0.05). Null: 28/28 unreliable, margin max 1.4 z, NCC ≤ 0.17.
  Real 006 (5.9 z) and 008 (2.8 z) beat every null margin.
- `chain_to_low.py`: crop of the low volume around the medium footprint (start zyx 467, 463, 330; shape
  114 × 379 × 377), medium + chained high-mag tomograms, mosaic (finer pasted over coarser), preview along
  the tilted specimen plane (medium is ~3° tilted in the low frame, so a flat slab cuts it). Low-mag cache
  was on the old branch, so the job re-streamed it (80 min) and cached it on justin.

## Wedge-aware scoring and multistart (GitHub Actions `joint-fit-v2.yml`, run 49842969705) → results/v2_*, results/variants/
- Wedge measured on the data: tilt axis y; power in kz–kx falls off past ~50–60° at both 11 Å and 40 Å;
  IsoNet filled in little (power at 80–90° ≈ 0.03–0.06 of the kx axis). So the two wedges nearly coincide.
- `wedge_tilt`: both volumes filtered to the commonly measured region before NCC / NGF. `n_starts` = 6 coarse
  Powell starts; `restart_continuation`: stability restarts run coarse → fine like the fit.
- Labels 8/4/2 → 9/3/2 (wedge), 9/4/1 (multistart), 10/2/2 (both). Synthetic: 23/24 in every variant.
  But the worst cross-reconstruction among reliable goes 3.8 → 88–92 nm: ts_005 and ts_010 get promoted
  while IsoNet/raw and deconv pick different depths (z ≈ 2–7 vs ≈ 18–19 medium voxels); y, x agree < 1 voxel.
- **Not adopted.** The uncertainty of 005/010 is a real depth ambiguity; the options only made the
  restart test agree with itself. Kept as opt-in flags.

## Overnight improvements (GitHub Actions `improvements.yml`, run 49942416591) → results/improvements/
- Adoption rule fixed before the runs: reliable cross-reconstruction max ≤ 4 nm; ≥ 23/24 synthetic within 4 nm;
  synthetic reliable max error no worse than before (2.44 nm); 28/28 null unreliable.
- Partial outside penalty (`--outside-weight λ`): NCC × √(E_in/(E_in + λE_out)), NGF × f/(f + λ(1 − f)).
  λ = 0.5 passed every check: 9/3/2 (ts_001 → reliable: stability 11 → 1.1 nm, cross-rec 6.1 → 1.2 nm),
  reliable cross-rec max 3.78 nm, synthetic 23/24, reliable max 2.37 nm, null 28/28. Costs: ~2× slower; ts_005 and
  ts_010 cross-rec 1.6 → 10.4 and 27 → 45 nm (still uncertain); ts_007 / ts_015 stability 0.6 / 1.6 → 3.7 / 3.4 nm.
  λ = 0.25 failed (reliable cross-rec max 10.4 nm).
- **Adopted λ = 0.5 as the default** (library and CLI). Final results → `results/joint_final_{isonet,raw,deconv}/`
  (+ `aligned/`, re-exported); low-frame chain redone (run 50030341092).
- Depth-profile term (per-slice std profile correlation, z-scored on depth-shifted poses): 7/5/2, synthetic 22/24,
  reliable max 4.95 nm. Affine polish (±2% stretch/shear): 5/8/1, reliable cross-rec median 4.1 nm. Both removed.
- Harder benchmark (distortion 3 px, dose 1.5, z 0–12, seed 2, previous pipeline): 19 reliable, all ≤ 3.0 nm
  (median 1.3); 5 uncertain, 4 of them 13–29 nm off. No wrong placement labelled reliable.
- Learned channel v2, trained on medium-vs-medium pairs only (isonet medium vs deconvolved medium + 3 degraded
  copies, 3000 steps, 3.8 h CPU): all 12 placed found; mean margin 23.2 z alone, 26.7 z fused with intensity +
  membrane (vs 17.8). Top peak for 006 and 008 = their current candidate positions. Not yet in the fused score.
- Depth posterior from the depth scans: T calibrated so the IsoNet 90% interval covers 16/16 raw/deconv depths of
  the reliable ones (T = 1 overlap-only, T = 4 full overhang). 001 sharp (0.98 within 8 nm); 005, 010 bimodal.
- Layout: the reliable centres fit a lattice only loosely (RMS 113 nm); inconclusive for 006 / 008.

## Learned channel in the fused 2D score (GitHub Actions `learned-fusion.yml`, run 50030341092)
- `--channels intensity membrane mind learned --learned-model m.pt`. Real data: the v2 model. Benchmark: two
  half-image models (templates from x < 401 or x ≥ 721), each synthetic case scored by the model that never saw
  its region (the synthetic tomograms are cut from the same medium tomogram); null tomograms: the v2 model.
- Same adoption rule, against the final pipeline (synthetic reliable max ≤ 2.37 nm + 0.05).
- **Result on real data: not adopted** (results/learned_fusion_{isonet,raw,deconv}). Labels 10/3/1 and margins
  up 3–5 z everywhere, but ts_009 stays "reliable" while moving 52.8 nm across reconstructions (3.8 nm before):
  on raw/deconv the learned channel pulls it to a different spot with a worse 3D match (NCC 0.37 vs 0.43 raw,
  0.27 vs 0.35 deconv). ts_005 turns reliable but still moves 10.3 nm. Shared geometry unchanged. Fails the
  ≤ 4 nm rule regardless of the benchmark, so the learned channel stays a separate cross-check.
- Benchmark (finished, results/learned_fusion_bench, report results/variants_learned/learned_report.md):
  23/24 within 4 nm, reliable max 2.37 nm (same as final), synthetic labels 23/0/1 (the miss unreliable),
  null 0/0/28. Fails only on the real-data ts_009 cross-reconstruction check.

## Learned channel as a reliability check (GitHub Actions `learned-check.yml`)
- `scripts/learned_check.py`: placements unchanged. For each final-pipeline fit, the learned model scores the
  floor plan alone (same angles, flip, slab); **agree** = its best peak within 4 medium voxels (16 nm) of the
  placed box centre (the hit criterion of learned_channel.py). A reliable fit it disagrees with becomes
  uncertain. Benchmark: half-image models (results/learned_fusion_models), null tomograms the full model.
- Rule fixed before the run: adopt as a label condition only if (1) no real reliable tomogram with
  cross-reconstruction ≤ 4 nm is demoted (any of the three reconstructions) and (2) at most 1 of the
  correct (≤ 4 nm) reliable synthetic cases is demoted. Also reported: agreement rate on null tomograms
  (high agreement there = the check discriminates little).
- IsoNet, run locally before the GitHub run (51 s, CPU): all 14 agree (0.6–2.4 voxels), labels unchanged.
- **Result (run 50058841320): passes the rule, no label changes.** Real: all 14 agree on IsoNet, raw and
  deconvolved (max 2.5 voxels), nothing demoted. Synthetic: all 24 agree (median 0.7, max 1.9 voxels), 0 of
  22 correct reliable demoted. Null: 0 of 28 agree (learned peak 108–1100+ voxels from the placed box, median
  539), so a placement with no real match would be caught. Limit: the one synthetic miss (bench_c25_03,
  261 nm off, unreliable) is also the learned model's best peak, so it does not catch a look-alike spot
  that fools both.
- **Adopted (17 Dec):** `run_joint_fit.py` now runs the check by default (`learned.learned_check`,
  `--learned-check-model`, `--no-learned-check`; skipped with a warning without torch) and writes
  `learned_check`, `learned_agree`, `learned_dist_vox`. The committed joint_final_* results were given the check
  fields from results/learned_check (labels unchanged, so no re-run). 18 tests.
- Clean-copy check re-run on the final pipeline (run 50064076184; README install with torch): 18/18 tests,
  ts_003 / ts_012 within 0.007 / 0.011 nm of the committed final results, same labels, learned check 1.73 / 0.97 vox.

## Depth-bottleneck variants (GitHub Actions `depth-ideas.yml`, run 50077335503)
- Bottleneck found before the run: x/y agree within ~3 nm across reconstructions for all 14; the
  disagreement is depth (ts_010 20 nm in z). Ideas from docs/registration_bottlenecks_and_next_steps.docx plus a
  physics forward model, each a flag on top of the final pipeline (`depth_ideas.py`): multi-slab 2.5D evidence
  (`--channels ... slab`), physics transfer (`--spectral-match`), 3D MIND (`--mind3d-weight 0.33`), specimen mask
  (`--specimen`), patch-robust NCC (`--patch-ncc`), joint registration across reconstructions
  (`--joint-high-dirs`). Labels with the three tests only (`--no-learned-check`), like the baseline rows.
- Same adoption rule as before: reliable cross-rec max ≤ 4 nm, ≥ 23/24 synthetic within 4 nm, synthetic
  reliable max ≤ final (2.37 nm), 28/28 null unreliable. Report: results/depth_ideas/depth_report.md.
- **Only patch-robust NCC passes**: 9/4/1, reliable cross-rec max 1.77 nm (final 3.78), placed-12 median 1.26 nm
  (2.06), ts_010 cross-rec 45 → 5.9 nm, ts_006 8.0 → 4.1 nm (unreliable → uncertain), synthetic 23/24, reliable
  max 2.33 nm, nulls 28/28, 6.1 min/tomogram. ts_010 restart spread still 25 nm (stays uncertain).
- Fail: multi-slab 10/3/1 (cross-rec 10.4 nm), physics 10/3/1 (8.0 nm; synthetic max 3.37), specimen 9/4/1
  (6.5 nm; 2.96), 3D MIND 8/5/1 (50.8 nm; 3.53; 22 min/tomogram). The 10-reliable variants again make ts_005
  confident while it still moves 8–10 nm between reconstructions.
- Joint across reconstructions: 11/2/1, every final-reliable tomogram within 3.7 nm of its final place,
  uncertain restart spreads 4.5 → 0.2 (005) and 23 → 0.0 nm (010). Not adoptable: the cross-reconstruction check
  is no longer independent and the benchmark has one reconstruction only.
- Physics fit (all 14): blur ~0.6 voxel in-plane and in z, missing cone ±70–80°: the medium is not blurrier in
  depth, so z-blur does not explain the depth problem.
- Two-peak test (depth posterior of the final placements, j_pad, T 0.5): one mode for every tomogram (p ≥ 0.88);
  the uncertain ones have a broad single peak (90% interval 12–16 nm vs 4–8 nm), not two depths. ts_010
  deconvolved sits ~20 nm shallower, outside its interval.
- Archive listing jobs broke off after 8–14 GB each (stream dropped); what was read holds reconstructions and
  IsoNet files only, no tilt stacks (.st/.mdoc/.xf). Partial: results/depth_ideas/archive_listing.
- **Adopted (17 Dec, user approval): patch-robust NCC is the default** (`--patch-ncc`, `--no-patch-ncc` for the
  previous pipeline; `align_volumes_constrained(patch=True)`). Results swapped: joint_final_* = patch NCC,
  previous final moved to joint_prepatch_*; learned check re-run (adopt-patch.yml, run 50114180571): real 14/14
  agree on all three reconstructions (max 2.45 vox), synthetic 24/24 (max 1.89), nulls 0/28 (min 106 vox), no label
  changes. Final: IsoNet 9/4/1 (raw 11/1/2, deconv 10/3/1); reliable cross-rec 0.4–1.8 nm (median 1.0);
  benchmark 23/24, reliable max 2.33 nm, labels 22/1/1, nulls 28/28 (NCC ≤ 0.12). 27 tests.
  Clean-copy on the patch-NCC final (run 50118710772): 27/27 tests, ts_003 / ts_012 reproduced to 0.000 nm, same
  labels, NCC and learned check (1.72 / 0.97 vox).
  Harder benchmark with patch NCC (results/hard_bench_final, run 50114180571, --no-learned-check): 21/1/2,
  reliable median 1.7 nm but max 5.8 nm (c35_03 5.8, c35_06 4.1 nm: 19/21 reliable within 4 nm; before patch NCC
  19/19 within 3.0 nm). Three cases improved (21 → 6.3, 13.5 → 5.8, 21 → 4.1 nm), c25_06 lost (1.4 → 549 nm) and
  c45_06 worse (29 → 65 nm), both labelled unreliable. Kept by user decision (17 Dec) and documented as a limit:
  under ~3-voxel warps "reliable" can be off by up to ~1.5 voxels.

## Patch-agreement check (patch-check.yml, not part of the pipeline)
- patch_check.py: at the fitted pose, best local 3D shift (±3 medium voxels, sub-voxel) of each of the 4×4 patches;
  disagreement = weighted RMS of the shifts about their weighted mean. Can only demote reliable → uncertain.
- Smoke test before the run (IsoNet): ts_003 disagreement 5.9 nm (z 5.4) although it reproduces to 0.4 nm across
  reconstructions; ts_010 9.1 nm. Per-patch depth is noise-limited. So three rule variants were fixed before the run:
  V1 total ≤ 4 nm; V2 in-plane only ≤ 4 nm; V3 total ≤ 95th percentile of the standard benchmark's reliable cases
  within 4 nm. Adoption: no reliable > 4 nm left on the harder benchmark, ≤ 1 correct reliable demoted on the
  standard benchmark, no IsoNet reliable demoted (all 9 agree across reconstructions to ≤ 1.8 nm).
- **Result (run 50121034027; results/patch_check): all three variants fail. Dropped.** V1: misses hard_c35_06
  (4.1 nm off, disagreement only 2.0 nm) and demotes 8/9 IsoNet reliable. V2: misses c35_06 and demotes ts_001
  (4.01 nm). V3 (tol 2.1 nm from 22 standard cases): misses c35_06, demotes 2 correct standard cases and 9/9 IsoNet.
  Catches c35_03 (6.2 nm). Real patches disagree 5–10 nm (mostly depth), synthetic 0.8–3.2 nm: per-patch depth on
  real data is noise-limited, and the synthetic benchmark is cleaner than real data. ts_008 (no real match) has the
  lowest disagreement (2.6 nm: 15/16 patches pinned at the search edge together), so a low value is not evidence.

## Calibrated error bars (approach 3; uncertainty-check.yml, run 50123125514) — not adopted
- uncertainty.py: Hessian of the final 3D objective (stored calibration, overhang 0.5, patch grid; reproduces the
  fit's J exactly) by central differences in the 7 pose parameters; Laplace covariance T(-H)^-1 → sampled
  worst-corner 90% bar. T calibrated on the standard benchmark (90% coverage): T = 0.073, 20/23 covered.
- Rules fixed before the run (analyse_uncertainty.py). Result: FAIL. Hard c35_03 / c35_06 keep reliable (bars
  2.1 / 1.4 nm for 5.8 / 4.1 nm true error); 5/9 IsoNet reliable demoted (ts_003, 009, 011, 012, 013: bars 5–8 nm,
  cross-rec 0.1–0.4 nm); standard benchmark fine. Bar vs true error correlation ≈ −0.2 (standard and hard).
  Curvature = repeatability, not bias. Report: results/uncertainty/report.md.

## 3D membrane-surface term (approach 2, CPU only; membrane3d.yml) — tested, NOT adopted
- depth_ideas.membrane3d: Hessian sheetness (dark sheet: l1 - max(|l2|,|l3|), sigma 1 and 1.5, scale-normalised),
  top 8% → mask → blur 1 voxel → standardised; scored as NCC in the 3D objective's MIND slot,
  `--membrane3d-weight 0.33` (same weight as the 3D MIND test). No deep-learning segmenter (would need a GPU).
- Local smoke test (IsoNet ts_010): reliable, restart spread 0.68 nm (final: 25.5), but depth 9.6 vs 16–17 in all
  three final reconstructions (corners 46–49 nm from them). Either a correction or a confident wrong depth.
- Rules fixed before the run: reliable cross-rec max ≤ 4 nm; ≥ 23/24 standard synthetic within 4 nm; standard
  reliable max ≤ 2.33 nm; 28/28 null unreliable; harder benchmark: no reliable placement > 4 nm off.
- Result (run 50128123401): **fails rules 1 and 5; dropped.**
  - Real data: IsoNet labels 8/5/1 (final 9/4/1); 007 and 015 drop to uncertain; ts_005 becomes reliable in all
    three reconstructions but they disagree by 8.3 nm (rule 1 fails); ts_009 cross-rec 1.4 → 3.5 nm; ts_010 still
    uncertain (49 nm between reconstructions; the local 9.6-depth smoke result did not recur on the runner).
    Helped 006 (4.1 → 1.7 nm) and 008 (8.5 → 4.3 nm) cross-rec, both still not reliable.
  - Harder benchmark: labels 22/1/1 (final 21/1/2); reliable max 4.5 nm (final 5.8); c45_06 65 → 2.2 nm;
    still two reliable > 4 nm (c35_02 4.5, c35_06 4.2) → rule 5 fails.
  - Standard benchmark (shards 1–2): all synthetic reliable within 1.2 nm, all nulls unreliable.
  - Conclusion: membranes help on the synthetic warps but on real data make one more confident-but-inconsistent
    label (005). Same pattern as the patch-agreement and error-bar checks.

## Compute notes / gotchas
- GitHub `workflow_dispatch` needs the workflow on the default branch → we trigger by pushing `.github/*.trigger` files.
- Zenodo data is cached between runs with `actions/cache` (`zenodo-isonet-v1`).
- In CSVs, pandas reads the label "null" as missing: use `keep_default_na=False` for benchmark_summary.csv.
- Kaggle: notebook outputs mounted as input are readable only if the folders are flat (gcsfuse depth issue).
- Large pushes over HTTPS need `git config http.postBuffer 157286400`.
