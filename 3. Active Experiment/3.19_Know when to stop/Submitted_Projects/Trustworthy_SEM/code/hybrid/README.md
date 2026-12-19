# 3.19 Hybrid U-Net + SAM/µSAM fusion — Colab GPU experiment (`hybrid_gpu_v1`)

## The question, in plain words

Standalone µSAM fine-tuning already beat everything else we tried:
**5.40 pp** ensemble MAE vs U-Net 6.18 pp vs classical 7.54 pp (same
cheap SE-low + BSE-low inputs, cost 0.84, leave-one-specimen-out). But
µSAM systematically under-estimates the AsCast specimen (10.51 pp, where
classical gets 8.02 pp), while winning the other two specimens.

Simply averaging the models' answers does **not** help — tested on the
uploaded results: SAM/U-Net 50/50 = 5.70 pp, SAM/U-Net/classical equal
= 5.62 pp, SAM alone = 5.40 pp.

So this experiment asks whether the models can help each other *during
training*, at pixel level:

- **µSAM branch** — identical to the successful `sam_gpu_v1` run:
  pretrained `vit_b_em_organelles` encoder (mostly frozen, last 2 blocks
  trainable) + learned semantic decoder. No prompts, no clicks/boxes/text.
- **Specialist U-Net branch** — base width 24, trained from scratch on
  the fold's two training specimens, learning carbide texture directly.
- **Fusion head** — combines SAM features/logits, U-Net features/logits,
  and automatic soft-prompt channels from the U-Net probability map
  (probability, confident-positive, confident-negative). Prompt channels
  are stop-gradient with train-time dropout+noise, so fusion cannot just
  copy the U-Net. The fusion output starts at zero (hybrid = mean branch
  logit) and must learn corrections.
- **Auxiliary losses** on both branches keep them meaningful segmenters;
  their disagreement is reported as an uncertainty signal for the
  accept/request/flag stopping decision.

Fusion is learned end-to-end on the two training specimens only, so
leave-one-specimen-out evaluation has no leakage and no stacking weight
ever sees the held-out specimen.

**Predeclared primary endpoint:** hybrid 2-seed ensemble soft-fraction
MAE vs standalone µSAM **5.40 pp**, with no specimen collapse
(>15 pp, or > standalone SAM's same-specimen MAE + 5 pp). AsCast is
reported specifically.

## Caveats (keep with any number)

- Exploratory follow-up designed after seeing classical/U-Net/SAM results
  on the same 12 regions: selection bias applies to the choice of method.
- Only 3 specimens; per-specimen numbers matter more than the average.
- µSAM EM weights are organelle/cell-derived (mitochondria/nuclei), not
  materials-specific. Cite µSAM + SAM; check hackathon AI/pretrained-model
  disclosure rules before submission/redistribution. Weights licence is
  not separately stated by the mirror.
- Stopping is not solved: standalone SAM calibrated acceptance was
  coverage 0.83 with wrong-stop rate 0.40.

## Run it (Colab)

1. Unzip `microscopy-3-19-hybrid-gpu.zip`.
2. Open `3_19_hybrid_gpu.ipynb` in Colab.
3. **Runtime → Change runtime type → GPU**, save.
4. Upload the notebook **and** the original zip to Colab Files.
5. Run cells in order: setup → install → checkpoint/load-check → data →
   config → load/references → train+evaluate → save.
6. Estimated runtime on a typical Colab T4: **45–90 minutes total**
   (estimate only; standalone SAM took ~33 min, the joint model adds the
   U-Net branch), plus checkpoint/data downloads if not cached.
7. Download immediately when finished:
   - `results_hybrid_gpu_v1_per_region.csv`
   - `results_hybrid_gpu_v1_ensemble.csv`
   - `summary_hybrid_gpu_v1.json`

Paste back: GPU line; checkpoint name/`is_musam`/source/size/SHA-256 (and
any fallback warning); data verification line; per-seed lines; PRIMARY
line; per-specimen table; VERDICT line; branch-disagreement/uncertainty
and calibration lines — or the full traceback if a cell fails.

## Files

- `3_19_hybrid_gpu.ipynb` — notebook (15 cells)
- `hybrid_fusion_gpu.py` — model/training/evaluation module
- `know_when_to_stop.py` — data fetch/prepare (proven, from prior runs)
- `selection.csv` — Zenodo file selection for refetch
- `classical_v2_per_region.csv`, `unet_gpu_v1_ensemble.csv`,
  `sam_gpu_v1_ensemble.csv` — reference results for comparison
- `requirements.txt` — the one extra install (notebook does it)

## Result (16 Dec 2026, verified from uploaded files)

Hybrid ensemble soft MAE **5.11 pp** (seeds 5.03 / 5.34; 7/12 within
5 pp; IoU 0.796, Dice 0.883), beating standalone µSAM 5.40 pp on the
predeclared endpoint. Per specimen: AsCast 11.20 (worse than µSAM
10.51), Q980_0h_WC 2.03, Q980_9h_AC 2.11. Worst region
AsCast_Detail_Nital 17.08 pp. LOSO-calibrated entropy stopping:
10/12 accepted, 5.45 pp accepted MAE, 0.40 wrong-stop — stopping not
solved. Files: `../../results/*hybrid_gpu_v1*`.
