# Carbide fraction from SEM images

This pipeline measures the eutectic-carbide area fraction of high-chromium cast iron from as few SEM frames as possible. You give it the frames you have. It segments the carbides, checks whether the result is certain enough, and then decides:

| Decision | Meaning | Result |
|---|---|---|
| **accept** | The mask is good enough | The carbide fraction |
| **request** | More frames should help | Which frames to record, and their cost |
| **abstain** | No combination of frames is expected to be enough | No fraction |

## Quick start

Install the requirements (Python 3):

```
pip install torch numpy pandas matplotlib tifffile jupyter
```

Open `pipeline.ipynb`, set your files in the first code cell, and run all cells:

```python
FILES = {
    "bse_low": "my_image__bse_low.tif",   # required
    "bse_high": None,                     # None = not recorded
    "se_low": None,
    "se_high": None,
}
```

If the decision is **request**, record the frames, add their files, and run all cells again.

The default files are a synthetic example from `../synthetic_data/`. Replace them if you don't have that folder.

### From Python

```python
from pipeline import analyse, describe, load_frames

images = load_frames({"bse_low": "my_image__bse_low.tif"})
result = analyse(images)

print(describe(result))
result["decision"]           # "accept", "request" or "abstain"
result["carbide_fraction"]   # 0 to 1 if accepted, otherwise None
result["next_frames"]        # frames to record, for example ["se_low"]
result["mask"]               # binary mask, True = carbide
```

## Input

- Frames: `bse_low` (required), `bse_high`, `se_low`, `se_high`. "Low" and "high" are the dwell time: a fast, noisy scan and a slow, clean scan.
- Format: 2D grayscale images, `.npy` or `.tif`.
- All frames must show exactly the same area and have the same size.
- The models work at 512 pixels on the shorter side. Other sizes are resized automatically, and the mask is returned at the original size.

## How it works

1. **Segment.** A U-Net predicts the probability of carbide for each pixel, from any combination of frames that includes `bse_low`. Pixels with a probability of at least 0.5 are carbide.
2. **Check.** The *folded mean* measures how uncertain the probability map is: 0 is certain, 0.5 is undecided. It is calculated on the 95% most certain pixels. **Below 0.016, the mask is accepted.**
3. **Predict.** If the mask is not accepted, the advisor, a small neural network, estimates the folded mean for every combination with more frames, without needing those frames.
4. **Decide.** Among the combinations expected to be below 0.016, the cheapest is requested. If there are none, the pipeline abstains.
5. **Measure.** Carbide fraction = carbide pixels / all pixels of the accepted mask.

### Frame codes and costs

Combinations are written as codes in the order `bse_low, bse_high, se_low, se_high`. For example, `1010` is `bse_low` + `se_low`.

| Code | 1000 | 1010 | 1100 | 1001 | 1110 | 1011 | 1101 | 1111 |
|---|---|---|---|---|---|---|---|---|
| Cost | 0 | 1 | 20 | 20 | 21 | 21 | 40 | 41 |

To change the costs or the threshold, edit `COSTS` and `THRESHOLD` in `acquisition_policy.py`. The threshold is only valid at 95% coverage and for this U-Net.

## Files

Needed by the pipeline; keep them in the same folder:

| File | Role |
|---|---|
| `pipeline.ipynb` | The notebook to run |
| `pipeline.py` | Runs all the steps: `load_frames()`, `analyse()`, `describe()` |
| `carbide_predictor.py`, `carbide_unet_v2.pt` | The U-Net and its weights |
| `frame_advisor.py`, `frame_advisor.pt` | The advisor and its weights |
| `acquisition_policy.py` | Decision rule, costs and threshold |
| `folded_mean.py`, `entropy_mask.py` | Uncertainty measures |
| `carbide_fraction.py` | Carbide pixels / all pixels |

The other notebooks, tables and figures in this folder are tests and analyses. The pipeline does not need them.

## Performance

Tested on 1000 synthetic images that neither network had seen, starting from `bse_low` only. "Good enough" means that at least 95% of the pixels match the ground truth.

| | Total cost | Accepted | Accepted masks that are good enough |
|---|---|---|---|
| **This pipeline** | **5,866** | **760** | **83%** |
| Random decisions, same cost | 5,866 | 500 | 51% |
| All 4 frames, accept everything | 41,000 | 1000 | 82% |

Details are in `compare_with_random_1000.ipynb`.

To recreate the 1000 test images (1.3 GB), run this from the folder above `carbide_model/`. It also needs `scipy`:

```
python synthetic_data/make_synthetic_hcci_v2.py --seed 9 --specimens 250 --output synthetic_data/synthetic_hcci_v2_test1000
```

## Limitations

- **Trained and evaluated on synthetic images.** The results above do not show how well the decisions work on real images. Check the outline of the mask by eye.
- **Accepted does not mean correct.** The folded mean measures how certain the model is. About 1 in 6 accepted synthetic masks was not good enough.
- **Abstained images are often the difficult ones.** If you average the fraction over many images, leaving them out can bias the result.
