# Can we trust the atoms? Noise-stress stability and an enhancement audit

Microscopy Hackathon 3, Challenge 1.18 (Jülich, starter repo
[DL4EM/michack3-trustworthy-atoms](https://github.com/DL4EM/michack3-trustworthy-atoms)).
Solo entry by Sakibul Islam Sazzad, University of Central Florida.

**Question.** When an image is denoised before atom finding, do the columns that
appear (or disappear) reflect the specimen, or the filter? And can we tell, per
column and per image, which detections to trust?

## Method (frozen on synthetic validation only)

The atom finder is the starter's fixed baseline (`atoms_challenge.baseline.predict`);
we change only what goes into it and how its output is scored for trust.

1. **Five pipelines:** raw, Gaussian σ = 1 px, Gaussian σ = 2 px, non-local means
   (h = 3 × noise), total variation (weight = 6 × noise). Noise is estimated per
   image from the median absolute deviation of a high-pass residual.
2. **Noise-stress stability (column confidence).** Each image is re-detected 24 more
   times after adding Gaussian noise at 1×, 2× and 3× its own estimated level
   (8 replicates each). A column's stability is the fraction of replicates in which a
   detection lands within 1 px of it. Image confidence is the mean column stability.
   The 1/2/3× levels were picked over 1×, 2× and 3× alone by validation AUROC
   (0.679 vs 0.640–0.669).
3. **Enhancement audit.** For each enhanced pipeline, every column is labelled as
   *added* (no raw detection within 2 px) or the raw column as *removed*, then
   checked against the reference: are added columns real, and were removed ones false?
4. **Evaluation** with the starter's rules: 2 px matching, F1 ≥ 0.8 image success,
   selective curves at 25/50/75/100 % coverage. The starter's own `evaluate` command
   reproduces our numbers from the CSVs in `predictions/`.

Tuning data: synthetic noise-ladder validation split only (9 scenes × 12 noise levels).
No external models, no training. Test (21 scenes × 12) and the 10 experimental
ParticleLocSeg images were run once, after freezing.

## Results

| pipeline | synthetic test F1 | matched error (px) | experimental F1 | matched error (px) |
|---|---|---|---|---|
| raw | 0.843 | 0.73 | **0.944** | 0.41 |
| Gauss σ1 | **0.969** | 0.45 | 0.927 | 0.26 |
| Gauss σ2 | 0.927 | 0.37 | 0.878 | 0.26 |
| NL-means | 0.871 | 0.69 | 0.928 | 0.39 |
| TV | 0.914 | 0.62 | 0.916 | 0.42 |

* **Enhancement does not transfer.** On synthetic data, columns added by smoothing are
  mostly real (96 % for σ1) and removed ones mostly false (16 % real). On the
  experimental images the filters add almost nothing and remove 32–105 columns, of
  which 84–89 % are real. Every enhanced pipeline has lower experimental F1 than raw,
  even though matched columns are located more precisely (0.26 vs 0.41 px).
* **Stability ranks columns better than the starter confidence on synthetic test**
  for all five pipelines (AUROC 0.59–0.73 vs 0.35–0.64). Accepting the most-stable
  half of raw test images gives a 2 % failure rate instead of 21 % with the starter
  confidence (75 % coverage: 14 % vs 27 %).
* **What it does not show.** On the experimental set every image passes F1 ≥ 0.8, so
  image-level reliability cannot be tested there, and column AUROC is ≈ 0.5 for both
  scores. Stability on enhanced images saturates near 1.0 even when F1 drops: it
  measures how smooth the input is, not whether a column is real. Systematic bias of
  matched positions is below 0.1 px except TV on experimental (0.13, 0.20 px).
* **Failure case (Fig. 4, experimental image 7).** Most raw false positives sit on the
  image border and are fully stable; they look like real columns that are not in the
  reference, so part of the "error" is an annotation boundary effect. Both pipelines
  miss the same two columns at the particle edge; smoothing loses a third.

| figure | content |
|---|---|
| `figures/f1_noise_ladder.png` | F1 and matched error vs noise level, synthetic test |
| `figures/f2_enhancement_audit.png` | real fraction of added/removed columns; experimental overlay |
| `figures/f3_confidence.png` | precision vs accepted fraction, stability vs starter confidence |
| `figures/f4_failure_case.png` | original vs enhanced, references, predictions coloured by stability |

## Reproduce

```bash
git clone https://github.com/SakibulIslamSazzad/mic3-trust-the-atoms
cd mic3-trust-the-atoms
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_all.py          # downloads public data via the starter, ~6 min on 2 CPU cores
```

`run_all.py` uses the starter's checksum-verified downloader (10 experimental images,
1.33 MB; the noise ladder, 1.05 GB, of which 30 scenes are prepared), then runs
`s01_trust.py` (pipelines, stability, audit) on validation, test and experimental,
`s02_analysis.py` (AUROC, audit fractions, bias, yields → `results/analysis.json`),
`s03_figures.py`, and finally the starter's `evaluate` on the raw and σ1 CSVs.
`trust_the_atoms.ipynb` shows the results without re-running the method.

## Files

* `video/mic3_trust_the_atoms_video.mp4` — 1.5 min narrated summary; `video/v0*.py` rebuild it (frames, Kokoro TTS narration, ffmpeg).

* `predictions/<split>_<pipeline>.csv` — prediction contract format (image_id, x, y,
  confidence = column stability, image_confidence).
* `results/analysis.json`, `results/<split>/summary.json`, `per_image.json`.
* Raw data are not redistributed. Data: ParticleLocSeg experimental test set and
  simulated SSIM test set, [Zenodo 10887716](https://zenodo.org/records/10887716),
  as packaged by the challenge starter.

MIT License.
