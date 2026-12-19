# 3.19 Final mixed-synthetic hybrid U-Net + µSAM (`final_mixed_synthetic_gpu_v1`)

Colab GPU experiment for Microscopy Hackathon 3, challenge 3.19
"Know when to stop": estimate eutectic-carbide area fraction from cheap
SE-low + BSE-low SEM views (cost 0.84 µs·Mpx), leave-one-specimen-out.

## Why

Current best is the synthetic-pretrained hybrid
(`synthetic_hybrid_gpu_v1`, Ali's Colab run): ensemble soft-fraction
MAE **5.07 pp** (hybrid 5.11, µSAM 5.40, U-Net 6.18, classical 7.54),
7/12 within 5 pp — but still weak on **AsCast (10.39 pp, systematic
under-estimation)** while Q980_0h_WC (2.88) and Q980_9h_AC (1.94) are
good. Expert diagnosis: domain shift, not model size. AsCast has the
highest carbide fractions (up to 62%) and weakest SE contrast.

## Design (predeclared, exactly four changes)

Same hybrid U-Net+µSAM model, same width, same unfrozen encoder
blocks, same LRs/losses/augmentation. No bigger model, no extra
unfreezing, no threshold tuning.

1. **4 seeds** (0,1,2,3), LOSO 3 folds. Seeds-(0,1) subset ensemble
   also reported for comparability with the 2-seed runs.
2. **Mixed synthetic+real training:** 16 mixed epochs (16 real + 8
   synthetic steps interleaved R,R,S; synthetic:real step ratio 1:2),
   then a 4-epoch real-only finish. Totals per fold-seed are identical
   to `synthetic_hybrid_gpu_v1` (320 real steps / 640 real images, 128
   synthetic steps / 256 synthetic images, 448 steps) — only the order
   changes. One optimiser/schedule spans mixed+finish; encoder LR is
   zero on synthetic batches.
3. **Harder synthetic distribution** (broad fixed domain
   randomisation, identical every fold; no real image/mask/appearance
   used, so no held-out leakage): 65% of target fractions 50–68%,
   20% 35–50%, 15% 15–35%; irregular networks + colony lamellae;
   intermediate phase; SE contrast 35% weak 0.00–0.07 darker, 20%
   reversed −0.05–0.00, 30% 0.07–0.14, 15% 0.14–0.20; BSE contrast
   0.20–0.38 darker, never reversed; etch texture, SE edge highlight,
   shading, blur, low-dwell noise, misregistration, intensity jitter.
   Generated on-the-fly in torch at 512², upsampled to 1024².
4. **D4 TTA:** 4 rotations × optional flip (8 transforms),
   inverse-transformed before averaging (unit-checked in notebook),
   replacing flip-only TTA.

**Primary endpoint:** 4-seed ensemble soft MAE vs **5.07 pp**.
Predeclared success also requires AsCast to improve on **10.39 pp**
and no specimen collapse (>15 pp, or > synthetic-hybrid
same-specimen + 5 pp). Also reported: per-seed, seeds-(0,1) subset,
hard fraction, per-specimen, within-5pp, worst region, IoU/Dice,
auxiliary branches, head-to-head vs
synthetic-hybrid/hybrid/µSAM/U-Net/classical, uncertainty Spearman,
LOSO calibrated acceptance @5pp, synthetic diagnostics and panels.
Synthetic accuracy itself is not evidence.

## Resume (important for a ~3-hour run)

After every fold-seed, `outputs/partials/partial_<label>_<fold>_seed<n>.csv`
plus a probability-map `.npz` are saved atomically with a config
fingerprint, and a combined partial per-region CSV is updated.
Re-running the train cell skips completed fold-seeds. If Colab
disconnects, download the partials; in a new session re-upload them
into `outputs/partials/` before the train cell to resume. Partials
with a mismatched fingerprint are ignored loudly, never silently used.

## Run (Colab)

1. Runtime → Change runtime type → GPU.
2. Upload `3_19_final_mixed_synthetic_gpu.ipynb` and
   `microscopy-3-19-final-mixed-synthetic-gpu.zip`; open the notebook.
3. Run cells in order: setup → install → checkpoint/load-check →
   data → config → load/references → synthetic + TTA check →
   train/evaluate → save.
4. Download immediately:
   `results_final_mixed_synthetic_gpu_v1_per_region.csv`,
   `results_final_mixed_synthetic_gpu_v1_ensemble.csv`,
   `summary_final_mixed_synthetic_gpu_v1.json`,
   `synthetic_panels_final_mixed_synthetic_gpu_v1.png`
   (and partials during the run if you can).

Runtime estimate: the 2-seed synthetic run took 4333 s (≈72 min) on
Ali's Colab GPU. This run has twice the fold-seeds at identical steps
each, plus 8-transform D4 TTA instead of 4 flips, so roughly
**2.5–3 hours** on a typical Colab T4 (estimate only), plus
checkpoint/data downloads if uncached. Use the resume partials.

## Files

- `3_19_final_mixed_synthetic_gpu.ipynb` — notebook (17 cells).
- `final_mixed_synthetic_gpu.py` — model, harder synthetic generator,
  mixed training, D4 TTA, resume, evaluation (derived from verified
  `synthetic_hybrid_gpu.py`).
- `know_when_to_stop.py` — data fetch/prepare + classical policy.
- `selection.csv` — 48 selected views to fetch from Zenodo.
- `classical_v2_per_region.csv`, `unet_gpu_v1_ensemble.csv`,
  `sam_gpu_v1_ensemble.csv`, `hybrid_gpu_v1_ensemble.csv`,
  `synthetic_hybrid_gpu_v1_ensemble.csv` — reference results
  (7.54 / 6.18 / 5.40 / 5.11 / 5.07 pp).
- `requirements.txt` — only `segment-anything-py==1.0.1` extra.

Checkpoint: µSAM `vit_b_em_organelles`, size + SHA-256 pinned and
verified before training; vanilla SAM only as loudly labelled
fallback (`is_musam: false` in outputs — then it is not a µSAM run).

## Caveats

Exploratory follow-up on the same 12 regions (selection bias);
3 specimens only; four changes made together, so a win cannot be
credited to one alone (seeds-(0,1) subset helps separate seed count);
synthetic data is a domain-randomisation prior, not real
microstructure, and may not transfer; µSAM EM weights are
organelle-derived, not materials-specific; stopping calibration was
unsafe for synthetic-hybrid (wrong-stop 0.40) and classical policy
remains 1/12 accepted, zero wrong-stops. Disclose pretrained-model,
synthetic-data and AI-assistance use per hackathon rules. Dataset:
Bachmann et al., Zenodo 21931379, CC BY 4.0.

## Verified result (Ali's Colab run, 17 Dec 2026)
4-seed ensemble soft MAE **4.58 pp** (7/12 within 5 pp; seeds
4.59 / 4.08 / 4.44 / 5.45 pp; hard MAE 4.15 pp secondary;
IoU 0.799, Dice 0.885). Per specimen: AsCast 9.57, Q980_0h_WC 2.22,
Q980_9h_AC 1.96 pp. Predeclared success (beat 5.07, improve AsCast,
no collapse): YES. Best LOSO-calibrated stopping rule accepts 10/12
at 4.83 pp with 0.40 wrong-stop — stopping remains unsolved.
