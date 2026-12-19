# 3.19 Bigger U-Net — Colab GPU experiment (`ai_gpu_v1`)

Exploratory follow-up requested by Ali after the small CPU U-Net lost to
the classical v2 estimator. **GPU results are not known yet** — they come
from Ali's Colab run of this package. Nothing here fabricates them.

## Question and baselines

Does a bigger AI model beat classical v2 (SE-low 3-class multi-Otsu,
darkest class) under leave-one-specimen-out (LOSO) evaluation?

| Method | MAE (pp) | Within 5 pp | Notes |
|---|---:|---:|---|
| Classical v2 accept-all | **7.54** | 6/12 | cost 0.84 µs·Mpx; per-specimen 8.02 / 4.12 / 10.47 |
| Small U-Net (CPU, base 12, ~275k params) | 9.33 seed-mean, 8.86 ensemble | 4/12 ensemble | collapsed on Q980_0h_WC; calibrated acceptance 0/12 |
| **Bigger U-Net (this package)** | **?** | **?** | base 32, ~1.95M params, GPU |

Predeclared primary endpoint: 2-seed ensemble soft-fraction MAE across
the 12 regions vs 7.54 pp. Secondary: per-seed MAE, per-specimen MAE,
within-5pp, hard-fraction MAE, IoU/Dice, uncertainty Spearman, LOSO
calibrated acceptance at 5 pp tolerance.

## What's bigger than the small model

- Base width 32 vs 12 → ~1.95M vs ~275k parameters (~7×)
- 512×512 patches vs 256×256; batch 4
- 40 epochs × 24 steps = 3,840 patches/fold-seed vs 1,280 (3×)
- Focal (γ=2) + Dice loss vs BCE + Dice; AdamW + cosine with warmup
- Stronger augmentation: small affine + smooth elastic displacement,
  wider gamma/contrast jitter, per-channel jitter, blur, noise
- Mixed precision on GPU; flip test-time augmentation at inference
- Same cheap inputs (SE-low + BSE-low, cost 0.84), same LOSO protocol,
  3 folds × 2 seeds, fixed epochs (no held-out model selection)
- No pretrained encoder, deliberately: avoids fragile Colab weight
  downloads and unknown provenance under SEM domain shift

## Exact Colab steps (in order)

1. Download `microscopy-3-19-bigger-unet-gpu.zip` and unzip it on your
   computer. You get a folder `microscopy_3_19_bigger_unet_gpu/`
   containing the notebook and modules.
2. Open Google Colab. **Runtime → Change runtime type → Hardware
   accelerator → GPU → Save.** (Free Colab usually gives a T4.)
3. Upload to Colab Files (left sidebar folder icon → upload):
   - `3_19_bigger_unet_gpu.ipynb` (open this notebook), and
   - `microscopy-3-19-bigger-unet-gpu.zip` itself (the setup cell
     unpacks it in Colab so the modules are present).
   Alternatively upload the unzipped module files
   (`bigger_unet_gpu.py`, `know_when_to_stop.py`, `selection.csv`,
   `classical_v2_per_region.csv`) directly — the setup cell finds them
   either way and names anything missing.
4. Run cells top to bottom:
   - **Setup cell** — must print your GPU name and `DEVICE = cuda`.
     If it errors "No GPU found", do step 2 and re-run.
   - **Data cell** — reuses prepared data if present, else refetches
     ~290 MB from Zenodo (retries + resume; prints fetched/skipped/
     failed) and verifies 12 regions / 3 specimens.
   - **Config cell** — prints the predeclared config and ~1.95M params.
   - **Load cell** — classical reference, mean error 7.54 pp.
   - **Train + evaluate cell** — the long one. Estimated runtime on a
     typical Colab T4: **roughly 30–60 minutes total** for 3 folds ×
     2 seeds (estimate only; GPU type and Colab load vary). Progress
     prints per fold/seed/epoch, then the full comparison and verdict.
   - **Save outputs cell** — writes the three output files below.
5. **Download the outputs immediately** (Colab Files → `outputs/`):
   `results_ai_gpu_v1_per_region.csv`,
   `results_ai_gpu_v1_ensemble.csv`, `summary_ai_gpu_v1.json`.
   Colab wipes files when the runtime resets.

## What to paste back

- The setup cell GPU line, and the data cell verification line
  (12 regions / 3 specimens, fetched/skipped counts if it refetched).
- From the train cell: the `PRIMARY (predeclared)` line, per-specimen
  table, `VERDICT:` line, uncertainty Spearman lines, and LOSO
  calibrated acceptance lines.
- Any traceback in full if a cell fails (never your password — it is
  never needed).

## What success / failure looks like

- **Success:** ensemble MAE < 7.54 pp *and* no per-specimen collapse
  (especially Q980_0h_WC, classical 4.12 pp, where the small model
  failed), ideally with calibrated acceptance covering more than the
  classical policy's 1/12 without wrong-stops.
- **Failure:** ensemble MAE ≥ 7.54 pp, or a good average hiding one
  collapsed specimen, or calibrated acceptance still ~0/12. That would
  confirm the bottleneck is cross-specimen domain shift with only
  3 specimens, not model size — keep classical v2 as the submission
  and report both AI experiments as tested-and-rejected.

## Honest caveats (keep with any number)

- Exploratory follow-up designed after seeing classical and small-model
  results on the same 12 regions: selection bias for the method choice,
  even though the LOSO protocol inside the experiment has no leakage.
- 3 specimens only; seed variance was large for the small model.
- Fixed training budget, no pretrained encoder, no hyperparameter search
  (searching on these 12 regions would inflate any win).
- Classical 7.54 pp itself is exploratory (estimator found on these
  regions). The comparison is fair as a head-to-head on identical
  regions/protocol, not as clean held-out evidence for either method.

## Files in this bundle

- `3_19_bigger_unet_gpu.ipynb` — the Colab notebook (run this)
- `bigger_unet_gpu.py` — model, augmentation, training, evaluation
- `know_when_to_stop.py` — classical module, used for Zenodo
  fetch/prepare (retry + resume)
- `selection.csv` — the 48 selected image/mask pairs to fetch
- `classical_v2_per_region.csv` — classical per-region reference
- `README.md` — this file

Version label `ai_gpu_v1` is used in the notebook and all output
filenames, distinct from the previous CPU AI experiment outputs.
