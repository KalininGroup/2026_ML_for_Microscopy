# 3.19 SAM/µSAM fine-tuning — Colab GPU experiment (`sam_gpu_v1`)

Exploratory follow-up requested by Ali after the bigger U-Net beat the
classical estimator. **GPU results are not known yet** — they come from
Ali's Colab run of this package. Nothing here fabricates them, and the
existing classical / U-Net submission packages are untouched.

## Question and baselines

Does a pretrained foundation segmentation encoder — µSAM
(Segment Anything for Microscopy) `vit_b_em_organelles`, fine-tuned with a
learned semantic head — beat the bigger U-Net under the identical
leave-one-specimen-out (LOSO) protocol and identical cheap inputs?

| Method | MAE (pp) | Within 5 pp | Notes |
|---|---:|---:|---|
| Classical v2 accept-all | 7.54 | 6/12 | SE-low 3-class Otsu; cost 0.84 µs·Mpx |
| Bigger U-Net ensemble | **6.18** | 6/12 | from scratch, SE-low+BSE-low; seeds 5.75/6.61 |
| **µSAM fine-tune (this package)** | **?** | **?** | pretrained encoder + semantic head |

Predeclared primary endpoint: 2-seed ensemble soft-fraction MAE across
the 12 regions vs the U-Net's **6.18 pp**. Success also requires no
specimen collapse (predeclared: no specimen MAE > 15 pp, and none worse
than the U-Net's same-specimen MAE by more than 5 pp). Secondary:
per-seed MAE, hard-fraction MAE, per-specimen MAE, within-5pp, worst
region, IoU/Dice, head-to-head wins, uncertainty Spearman, LOSO
calibrated acceptance at 5 pp tolerance.

## Design choices (and why)

- **No prompts.** SAM's clicks/boxes/text are not used: carbide is a
  distributed phase, not a promptable object; SAM does not know which
  segments are carbide; prompts derived from expert masks would leak the
  answer. SAM's prompt encoder + mask decoder are discarded and replaced
  by a learned semantic head trained on the two training specimens.
- **µSAM EM weights are not materials weights.** `vit_b_em_organelles`
  is SAM ViT-B fine-tuned by the µSAM authors (Archit et al., *Nature
  Methods* 2025) as an electron-microscopy generalist for mitochondria
  and nuclei — biological EM, not SEM of cast iron. Whether those
  features transfer is exactly what this experiment tests.
- **Lightweight install.** The full `micro_sam` package pulls
  napari/PyQt/SAM2/trackastra and is fragile in Colab, so the notebook
  installs only `segment-anything-py==1.0.1` (the SAM architecture code
  micro_sam itself depends on, `--no-deps` so Colab's torch is untouched)
  and downloads the official µSAM checkpoint directly.
- **Checkpoint provenance, pinned.** Official BioImage.IO host
  (`noisy-ox` v1.2, `vit_b.pt`) first; an unmodified Hugging Face mirror
  second, accepted only if size (375,023,499 bytes) and SHA-256
  (`0e08dd7b…a7ac`, full hash in `sam_finetune_gpu.py`) match exactly.
  Downloads retry and resume. Only if both µSAM sources fail does it fall
  back to vanilla Meta SAM ViT-B — loudly labelled in every output,
  because then it is **not** a µSAM experiment. The state dict is loaded
  with `weights_only=True` (no pickle code execution).
  Licensing: micro_sam code MIT; SAM code/weights Apache-2.0; the µSAM
  weights licence is not separately stated by the mirror — cite µSAM +
  SAM, and check the hackathon AI-disclosure rule before submitting.
- **Input encoding:** `[SE-low, BSE-low, (SE+BSE)/2]`, per-image p1/p99
  normalised, then SAM's 0–255 + mean/std normalisation. Cheap views
  only, so imaging cost stays **0.84 µs·Mpx**, matching classical/U-Net.
- **Architecture:** native 1024×1024 regions through the ViT-B encoder
  (64×64×256 embedding). Encoder mostly frozen; last 2 blocks + neck
  unfrozen at LR 1e-5. Trainable convolutional semantic head (LR 1e-3)
  upsamples the embedding with input-stem skip features at 1/8 and 1/4
  resolution so fine carbide texture is not limited to the 64×64 grid.
- **Training:** LOSO 3 folds × 2 seeds, batch 2, 20 epochs × 16 steps
  (640 full regions per fold-seed), focal (γ=2) + Dice + 0.25·fraction
  L1 loss, AdamW + cosine with warmup, mixed precision, crop-resize
  scale jitter + flips/rot90 + intensity jitter + noise, flip TTA at
  inference. Fixed budget; no held-out model selection or tuning.

## Exact Colab steps (in order)

1. Download `microscopy-3-19-sam-gpu.zip` and unzip it on your computer.
   You get a folder `microscopy_3_19_sam_gpu/` with the notebook/modules.
2. Open Google Colab. **Runtime → Change runtime type → Hardware
   accelerator → GPU → Save.** (Free Colab usually gives a T4.)
3. Upload to Colab Files (left sidebar folder icon → upload):
   - `3_19_sam_gpu.ipynb` (open this notebook), and
   - `microscopy-3-19-sam-gpu.zip` itself (the setup cell unpacks it).
4. Run cells top to bottom:
   - **Setup cell** — must print your GPU name and `DEVICE = cuda`.
   - **Install cell** — installs `segment-anything-py==1.0.1` only.
   - **Checkpoint cell** — downloads the ~358 MiB µSAM checkpoint
     (retries + resume + SHA-256 check) and prints provenance. If it
     prints the vanilla-SAM fallback warning, tell Muse — the run then
     is not µSAM.
   - **Data cell** — reuses prepared data if present, else refetches
     ~290 MB from Zenodo (retries + resume) and verifies
     12 regions / 3 specimens.
   - **Config + load cells** — predeclared config and reference errors
     (U-Net 6.18 pp, classical 7.54 pp).
   - **Train + evaluate cell** — the long one. Estimated runtime on a
     typical Colab T4: **roughly 30–75 minutes total** for 3 folds ×
     2 seeds (estimate only; GPU type and Colab load vary), plus
     checkpoint/data download time.
   - **Save outputs cell** — writes the three output files below.
5. **Download the outputs immediately** (Colab Files → `outputs/`):
   `results_sam_gpu_v1_per_region.csv`,
   `results_sam_gpu_v1_ensemble.csv`, `summary_sam_gpu_v1.json`.
   Colab wipes files when the runtime resets.

## What to paste back

- Setup cell GPU line; checkpoint cell lines (checkpoint name, source,
  size, SHA-256 — and any fallback warning); data cell verification line.
- From the train cell: per-seed lines, `PRIMARY (predeclared)` line,
  per-specimen table, head-to-head line, `VERDICT:` line, uncertainty
  Spearman lines, and LOSO calibrated acceptance lines.
- Any traceback in full if a cell fails (never your password).

## Honest caveats (keep with any number)

- Exploratory follow-up designed after seeing classical, small-U-Net and
  bigger-U-Net results on the same 12 regions: selection bias for the
  method choice, even though the LOSO protocol inside the experiment has
  no leakage (no prompts from held-out masks, no tuning on held-out data).
- Only 3 specimens; per-specimen numbers matter as much as the average.
  The U-Net's win was driven by one specimen (Q980_9h_AC); check whether
  µSAM's is too.
- µSAM EM weights are organelle/cell-derived, not materials-specific.
- This is an AI/ML model experiment: disclose pretrained-model use and
  AI assistance according to the hackathon rules (still to confirm).
- A better fraction MAE does not by itself solve stopping: check the
  calibrated-acceptance lines before claiming a policy improvement.

## Files in this bundle

- `3_19_sam_gpu.ipynb` — the Colab notebook (run this)
- `sam_finetune_gpu.py` — checkpoint download, model, training, evaluation
- `know_when_to_stop.py` — classical module, Zenodo fetch/prepare
- `selection.csv` — the 48 selected image/mask pairs to fetch
- `classical_v2_per_region.csv` — classical per-region reference
- `unet_gpu_v1_ensemble.csv` — bigger-U-Net per-region reference
- `README.md` — this file

Version label `sam_gpu_v1` is used in the notebook and all output
filenames, distinct from `ai_gpu_v1` (U-Net) outputs.
