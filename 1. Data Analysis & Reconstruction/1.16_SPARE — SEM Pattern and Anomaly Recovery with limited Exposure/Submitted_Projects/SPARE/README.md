# One scan is all we need: SPARE low-dose SEM defect recovery

Team sparewinner · AISCIA Hackathon 2026, SPARE challenge

We rebuild a patterned film and find its defects from a **single SEM scan per field**, using NumPy only.

| Pattern | Code | Scans declared | Best score |
| --- | --- | --- | ---: |
| 1 | [`run.py`](run.py) | 500 V: `1` | **93.44** (submission #27) |
| 2 | [`pattern2/run.py`](pattern2/run.py) | 1 kV: `1` | **81.60** (BU) |

Deliverables: [project description (PDF)](deliverables/SPARE_Project_Description.pdf) · [slides](deliverables/SPARE_Deck.pptx) · [demo script](deliverables/pitch_script.md)

## Run it

```sh
python -m pip install -r requirements.txt
# Pattern 1
python run.py --inputs /path/to/inputs.json --output prediction.zip
# Pattern 2
python pattern2/run.py --inputs /path/to/inputs.json --output prediction.zip
```

The input folder holds `frames/<setting>/<field>.npy` stacks and an `inputs.json` with `cases` and `frame_ids`, as the scoring worker supplies them. The output ZIP holds `submission.json` (frame counts and `[x, y]` defect points) and one float32 image per field at `images/<field>.npy`, with values in [0, 1].

To build the upload ZIP, put `run.py` at the archive root: `spare-pattern1.zip` holds the root `run.py`; `spare-pattern2.zip` holds `pattern2/run.py` renamed to `run.py`.

## How it works

**Pattern 1 (lattice + gated residual).** The film is a regular grating, so its Fourier spectrum is a few sharp peaks. Keeping those peaks rebuilds the lines from every pixel at once. The residual (noise plus defect) is Wiener-filtered and kept only around anomalies. Defects are blobs in the smoothed residual above a robust z-score of 8. Frames are registered by sub-pixel phase correlation within a small window, and mixed voltages are put on one grey scale by a linear fit and weighted by inverse noise variance.

**Pattern 2 (directional NLM, unclip, guided filter).**
1. Non-local means with a search window that is long along the lines (±64 px) and short across them (±3 px). Patch similarity is measured on a lightly smoothed guide.
2. Defects: a running median along each row (41 px) models the defect-free film. A defect is a compact dark blob in the residual that is deep enough (0.12) and smaller than 32 px.
3. Unclip: clipping at 0 and 1 squeezes contrast. The noise level is fitted from the clipped fraction of the scan itself, and the clipped-mean curve is inverted pixel by pixel.
4. A light blur removes scan-direction streaks, and a self-guided filter flattens empty areas but keeps edges. Around each defect a finer reconstruction is kept to preserve its shape.

## Validation

- **Disjoint subsets.** A reconstruction is never scored against frames it used. Pattern 1: any single 500 V scan gives SSIM 0.984 to 0.990 against the other 10 scans and finds the defect at (44, 40). Pattern 2: scan 1 alone finds all four defects at (217, 56), (218, 204), (286, 8) and (288, 154). Over 13 random three-scan subsets, F1 is 1.00 with no false alarms.
- **Simulation with the measured noise.** For Pattern 2 we simulate σ ≈ 0.4 with the measured x-correlation (0.75, 0.37, 0.16), so SSIM can be measured against an exactly known image.
- **Synthetic example.** The organisers' labelled example is reproduced exactly: anomaly at [120, 76], SSIM 0.998 from one frame.
- **Controlled leaderboard runs, one change at a time.** For Pattern 2: denoising was worth about 11 points and defects about 10. A second scan cost about 14 points. Undoing the clipping added 2.3 points, which showed that the reference is the clean film.

## Limits

- One 1 kV scan caps Pattern 2 at about 86.8 even for a perfect image. The remaining gap is fine texture that a scan this noisy cannot carry.
- Single-scan defect F1 on Pattern 2 averages 0.88 over all 17 scans, because the smallest pit is sometimes too faint.
- The Pattern 2 detector looks for dark defects on line patterns, transposing automatically if the lines run vertically.
- We deliberately did not train on the 17 public scans. If the scored field is the same one, the weights would carry frames we never declared.

## Models

No trained models. Development was assisted by an LLM (Claude, Anthropic).
