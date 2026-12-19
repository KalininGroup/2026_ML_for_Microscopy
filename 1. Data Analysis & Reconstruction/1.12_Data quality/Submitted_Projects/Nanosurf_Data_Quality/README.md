# AFM scan check (Challenge 1.12)

Tells you whether an AFM scan is good and, if not, whether to retune the feedback or replace the tip. It needs the raw forward and backward pass, and no training.

## Score a scan
```bash
pip install -r requirements.txt
```
```bash
python score.py scan1.nhf scan2.nhf
```

## Use it in Python
```python
import afmq, advise
r = afmq.score(forward, backward, size_nm=1000)
print(r["Q"], advise.single(r)["do"])        # for example: 0.91 Keep scanning
```

Q = √(Match × Detail) × Clean. Blur and Sharpness tell you what to fix.

| Metric | Key | Read it like this |
|---|---|---|
| Match | `corr` | Do the two passes agree over the whole image? |
| Detail | `real` | Do they also agree in the small features? |
| Clean | `clean` × `guard` | Is the image free of artifacts? |
| **Q** | `Q`, 0 to 1 | Good silicon scans gave 0.81 to 0.91. Reward for tuning; 40 lines or more are enough |
| Blur | `blur_nm` | Changed by 10% or more: retune |
| Sharpness | `tip_y` across, `tip_x` along, dB | Both fall over time: replace the tip. Compare full scans of the same size and kind of surface |
| Warnings | `warnings` | Read these first: double tip, damaged lines, stripes, smoothed data |

Use raw channels. Levelling is fine; smoothing is not. See [SUMMARY.md](SUMMARY.md) for the maths, results and limits.

## Bonus: a small app
The challenge does not ask for an app; this is an easy way to look at the metrics. `demo.html` opens with a double click: choose a fault, make it stronger, and watch each metric react. For your own scans:
```bash
python app.py
```
Drop Nanosurf `.nhf` scans on the page. One scan gives its quality. Six or more scans of one tip also show wear. Your data stay on your computer. For other instruments, save the two passes as `.npz` and drop that file.
```python
np.savez("scan.npz", forward=f, backward=b, size_nm=1000)   # heights in nm
```

## Files
**The method (recommended)**

| File | Purpose |
|---|---|
| `afmq.py` | The metrics and the warnings |
| `advise.py` | Turns them into one instruction |
| `app.py`, `app_template.html`, `demo.html` | Bonus: the app and the demo page. `python app.py --build` rebuilds the demo |
| `score.py`, `extract.py` | Terminal use, and reading `.nhf` files |

**Tests of the method**

| File | Purpose |
|---|---|
| `twin.py` | Simulated AFM with a known surface |
| `validate.py`, `wear.py` | Tests on simulated scans |
| `real_tip.py` | Tip test on real scans reshaped by a computed blunt or double tip |
| `other_labs.py` | Tests on open data from other labs and microscopes (see below) |
| `faint_check.py`, `faint_faults.py` | Faint faults added to the Nanosurf scans, too small to see by eye |
| `figure_nanosurf_data.py`, `figure_nanosurf_scores.py`, `faint_examples.py` | Figures 1 and 2 of the summary, from Nanosurf's scans |

**Ablation study (for comparison only)**

| File | Purpose |
|---|---|
| `ablation.py` | Removes one part at a time, uses one direction only, and mixes scores |
| `metrics.py`, `compare.py`, `baselines.py`, `afmq_v1.py` | Standard image metrics, simple scores and our first version |
| `onepass.py` | Quality from one pass, when no backward pass was saved |
| `fingerprint.py`, `cluster_real.py` | Sorting faults without labels |
| `ml_test.py` | Trains a random forest and a neural net on simulated scans and compares them with Q. Also tests Q with other limits |
| `figure*.py`, `make_pdf.py` | Figures and the PDF |

## Reproduce the results
Download the Nanosurf silicon scans linked in the challenge, then run these in order. On a laptop `validate.py` and `wear.py` take about half an hour or more each. `NP=8` in front uses 8 processes.
```bash
python extract.py <folder with .nhf files> data/silicon.npz
```
```bash
python validate.py 6000000
```
```bash
python wear.py 900000
```
```bash
python compare.py
```
```bash
python real_tip.py
```
```bash
python cluster_real.py 3
```
```bash
python ablation.py 6000000
```
Then run `figure_good_bad.py`, `figure_ablation.py`, `figures.py`, `figures_compare.py` and `figures_cluster.py` for the figures.

## Test on data from other labs
`other_labs.py` reads the original files and writes `results/other_labs.json`. It also needs `pip install tifffile`. The data are **not included**; download them first:

| Data | Files | Licence | Used for |
|---|---|---|---|
| [RNA structures on mica](https://doi.org/10.5281/zenodo.17180007), Verstraeten and Göpfrich 2025 | all `.jpk` | CC BY 4.0 | Q against other scores, both passes |
| [Loud sound during a scan](https://doi.org/10.34808/ybw9-ka26), Zieliński 2021 | `set12.mdt` | CC BY-NC | Clean |
| [Calm scans of sapphire](https://doi.org/10.34808/d72n-hv87), Zieliński 2021 | `Set10.mdt` | CC BY | Clean, false alarms |
| [Worn and broken tips](https://doi.org/10.34808/eyjz-2153), Zieliński 2021 | `Set11.mdt` | CC BY | Sharpness |

```bash
python other_labs.py <folder with .jpk files> <folder with .mdt files>
```

Machine learning against Q (the second step also needs `pip install torch scikit-learn`; about 15 minutes in all):
```bash
python ml_test.py data <folder with .jpk files> ml_cache.npz
```
```bash
python ml_test.py learn ml_cache.npz
```
`figure_checks.py` draws how Clean finds each fault.

In the Nanosurf files, the `item_name` field gives the true scan location. The A/B/C letter in some file names does not match it.
