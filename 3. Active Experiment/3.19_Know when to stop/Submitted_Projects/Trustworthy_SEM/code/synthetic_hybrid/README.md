# 3.19 Synthetic-pretrained hybrid U-Net + µSAM (`synthetic_hybrid_gpu_v1`)

Colab GPU experiment for Microscopy Hackathon 3, challenge 3.19
"Know when to stop": estimate eutectic-carbide area fraction from cheap
SE-low + BSE-low SEM views (cost 0.84 µs·Mpx), leave-one-specimen-out.

## Why

Current best is the hybrid U-Net+µSAM fusion (`hybrid_gpu_v1`):
ensemble soft-fraction MAE **5.11 pp** (µSAM 5.40, U-Net 6.18,
classical 7.54), but weak on **AsCast (11.20 pp)** while excellent on
Q980_0h_WC (2.03) and Q980_9h_AC (2.11). AsCast has the highest
carbide fractions (up to 62%) and weakest SE contrast (carbide only
~0.07 darker than non-carbide, heavy overlap). Ali's idea: synthetic
data covering that regime.

## Design (predeclared)

Clean ablation of `hybrid_gpu_v1`: identical model, LOSO 3 folds ×
2 seeds, identical real phase (20 epochs × 16 steps × batch 2, same
LRs/schedule/augmentation/losses). Only change: **8-epoch synthetic
pretraining** of the SAM head, U-Net branch and fusion head on
on-the-fly synthetic SEM pairs before the real phase; µSAM encoder
frozen during synthetic phase, unfrozen for real phase as before.

Synthetic generator (broad fixed domain randomisation, same for every
fold; no real image/mask/appearance used, so no held-out leakage):

- Target carbide fractions ~15–68% (half of samples 45–68%).
- Irregular multi-scale networks + colony lamellae; intermediate phase
  (never two-level images).
- SE/BSE rendered from the same mask: SE contrast 40% weak
  (0.02–0.09 darker), 50% typical (0.09–0.18), 10% near-zero/slightly
  reversed etch relief; BSE contrast 0.18–0.35 darker, never reversed.
- Etch texture, SE edge highlight, shading, blur, low-dwell noise,
  small SE/BSE misregistration, intensity jitter.
- Generated on-the-fly in torch at 512², upsampled to 1024².

**Primary endpoint:** ensemble soft MAE vs hybrid **5.11 pp**.
Predeclared success also requires AsCast to improve on **11.20 pp**
and no specimen collapse (>15 pp, or > hybrid same-specimen + 5 pp).
Also reported: per-seed, hard fraction, per-specimen, within-5pp,
worst region, IoU/Dice, auxiliary branches, head-to-head vs
hybrid/µSAM/U-Net/classical, uncertainty Spearman, LOSO calibrated
acceptance @5pp, synthetic fraction/contrast diagnostics and example
panels. Synthetic accuracy itself is not evidence.

## Run (Colab)

1. Runtime → Change runtime type → GPU.
2. Upload `3_19_synthetic_hybrid_gpu.ipynb` and
   `microscopy-3-19-synthetic-hybrid-gpu.zip`; open the notebook.
3. Run cells in order: setup → install → checkpoint/load-check →
   data → config → load/references → synthetic check →
   train/evaluate → save.
4. Download immediately:
   `results_synthetic_hybrid_gpu_v1_per_region.csv`,
   `results_synthetic_hybrid_gpu_v1_ensemble.csv`,
   `summary_synthetic_hybrid_gpu_v1.json`,
   `synthetic_panels_synthetic_hybrid_gpu_v1.png`.

Runtime estimate: hybrid took ~57 min on Ali's Colab GPU; synthetic
pretraining adds 40% more training steps, so roughly **75–100 min**
on a typical Colab T4 (estimate only), plus checkpoint/data downloads
if uncached.

## Files

- `3_19_synthetic_hybrid_gpu.ipynb` — notebook (17 cells).
- `synthetic_hybrid_gpu.py` — model, synthetic generator, training,
  evaluation (derived from verified `hybrid_fusion_gpu.py`).
- `know_when_to_stop.py` — data fetch/prepare + classical policy.
- `selection.csv` — 48 selected views to fetch from Zenodo.
- `classical_v2_per_region.csv`, `unet_gpu_v1_ensemble.csv`,
  `sam_gpu_v1_ensemble.csv`, `hybrid_gpu_v1_ensemble.csv` — reference
  results (7.54 / 6.18 / 5.40 / 5.11 pp).
- `requirements.txt` — only `segment-anything-py==1.0.1` extra.

Checkpoint: µSAM `vit_b_em_organelles`, size + SHA-256 pinned and
verified before training; vanilla SAM only as loudly labelled
fallback (`is_musam: false` in outputs — then it is not a µSAM run).

## Caveats

Exploratory follow-up on the same 12 regions (selection bias);
3 specimens only; synthetic data is a domain-randomisation prior, not
real microstructure, and may not transfer; µSAM EM weights are
organelle-derived, not materials-specific; stopping calibration was
unsafe for hybrid (wrong-stop 0.40) and classical policy remains
1/12 accepted, zero wrong-stops. Disclose pretrained-model,
synthetic-data and AI-assistance use per hackathon rules. Dataset:
Bachmann et al., Zenodo 21931379, CC BY 4.0.


## Result (16 Dec 2026, verified from uploaded CSVs and panels)

Synthetic-pretrained hybrid ensemble soft MAE **5.07 pp** (seeds
5.18 / 5.03 pp; 7/12 within 5 pp; IoU 0.797, Dice 0.884), narrowly
meeting the predeclared success criteria versus hybrid 5.11 pp.
Per specimen: AsCast **10.39 pp** (improved from 11.20, still the
weakness), Q980_0h_WC **2.88 pp** (worse than hybrid 2.03),
Q980_9h_AC **1.94 pp**. Worst region AsCast_Detail_Nital 14.19 pp.
Uncertainty Spearman versus ensemble error: branch probability MAE
0.63, ambiguous mass 0.62, seed probability std 0.62, entropy 0.55.
The overall gain is only 0.04 pp and exploratory selection bias
applies. Summary JSON was not included in the uploaded result set at
repo-update time, so no synthetic-hybrid calibrated-acceptance number
is quoted; prior hybrid stopping calibration remains unsafe
(0.40 wrong-stop) and the classical policy remains 1/12 accepted with
zero wrong-stops. Files: `../../results/*synthetic_hybrid_gpu_v1*`
and `../../figures/synthetic_panels.png`.
