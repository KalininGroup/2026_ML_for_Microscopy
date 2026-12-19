# SegTrust

**Microscopy Hackathon 3 · Challenge 1.8 · Segmentation Quality Assessment Without Ground Truth**

Team SegTrust · Anuj Todkar · Devan Thakor · Umayr Kaleem

SegTrust ranks candidate masks and highlights likely errors for expert review. Run it on one SEM image, cryo-electron tomogram or placental CT volume at a time. Inference uses the scan and the candidate masks. No expert reference is needed.

[Two-minute pitch](https://drive.google.com/file/d/1puzeGJh80OSmPOa3gICJFeEdkFy2o-WQ/view?usp=drive_link) · [Two-page summary](https://drive.google.com/file/d/1g1jmMzbCNOWC3T9dId0SDWXm6EIKfCw3/view) · [Download code and weights](https://github.com/anuj0311/SegTrust-Inference/archive/refs/heads/main.zip)

## Install

Download and extract the repository ZIP, or clone the repository. Open a terminal in the folder containing `run.py`. The 2D weights are included. Installation needs Python 3.11 and internet access for the Python packages. Prediction runs locally without a GitHub account.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py --help
```

On Windows, replace the activation command with `.venv\Scripts\Activate.ps1`.

For **2D only**, run this once to verify the SHA-256 digest and extract the included models. Skip this step for 3D.

```sh
python run.py weights
```

## Choose one command

Replace the example paths with your own files. Choose a new output folder for each run.

**2D SEM with four candidates, including one unidentified proofread mask**

```sh
python run.py rank scan.tif a.tif b.tif c.tif d.tif --out out/rank
```

**2D SEM with three machine masks**

```sh
python run.py review scan.tif a.tif b.tif c.tif --out out/review
```

The scan and masks must be aligned, single-channel TIFF or PNG files, 1536 pixels wide and 1024 high. Use integer labels 0 background, 1 GIS, 2 lamella, 3 crack or hole and 4 vacuum. Preserve the original class IDs.

**3D cryo-ET or placental CT**

```sh
python run.py volume cryo scan.tif a.tif b.tif c.tif --out out/cryo
python run.py volume ct scan.tif a.tif b.tif c.tif --out out/ct
```

Use a single-channel ZYX TIFF scan and 2–32 aligned TIFF stacks of the same shape. Positive integers indicate foreground. Floating masks must be probabilities in [0, 1] and use a 0.5 threshold.

## Read the results

Start with `selection.json`. The `selected` value is the one-based position in the supplied mask order. The `selected_file` value gives the corresponding path.

- `rank` writes `ranking.csv`, a `review.html` comparison and differences from the chosen mask.
- `review` writes `quality.csv`, `classes.csv`, `review.html`, warning maps and `regions.csv` sorted by predicted error density.
- `volume` writes `rankings.csv`, `regions.csv`, `review.json`, the fused estimate `decision.tif` and predicted `extra.tif` and `missing.tif` regions. Check `fallback` in `review.json` for unfamiliar mask sets.

Ranking scores order the available masks. Error maps are estimates for expert inspection.

## How to interpret the results

- **2D selection.** In seven-batch cross-validation, SegTrust V3.6 identified the proofread mask on 162 of 169 public SEM images (95.86%). The included models were fitted on the 100-image training split. Running them on all 169 images does not reproduce cross-validation.
- **2D localization.** On 132 machine masks from 44 internal test images, pixel precision was 80.78% and recall was 81.07%. Errors shared by all three masks were harder to detect.
- **3D selection.** The ranker selected the highest-Dice candidate on all seven public reference volumes. Those seven cases informed the rules. When one mask was removed, the fallback selected the best remaining candidate in 25 of 60 trials.

## Challenge datasets and credits

The public challenge datasets are available separately. Use the original class labels and preserve alignment across all inputs.

- [2D SEM](https://zenodo.org/records/24786597) by Casper Berger and Michele Darrow ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- [Cryo-ET](https://zenodo.org/records/24830753) by Calina Glynn and colleagues (CC0).
- [Placental CT](https://zenodo.org/records/24831145) by Dolapo Adebo, Sam Kersley, Avery Pennington and Michele Darrow (CC0).

Before kickoff, we reviewed the challenges and literature and planned experiments. We used Codex for implementation and analysis and local Kokoro for narration.
