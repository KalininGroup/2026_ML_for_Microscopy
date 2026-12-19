# Les Fortiches · Challenge 3.7 · TEM/STEM calibration

Open [index.html](index.html) offline in your browser or run `python run.py app` from the project directory. Choose **Track A** to compare the seven images for [Mystery A](mystery-A.profile.json) or **Track B** to inspect gold ring radii, then export the selected track’s fitted profile.

Select **Track B** for the [experimental gold calibration](track-b/README.md). The [report](track-b/report.pdf), [executed notebook](track-b/TrackB.ipynb) and [profile](track-b/result/gold.profile.json) use a separate specimen and instrument.

## What the images constrain

The gold diffraction pattern constrains the camera length and projector distortion. We use a scanning transmission electron microscopy (STEM) image of SrTiO₃ to estimate the scan geometry, magnification and source size. We then refine magnification and lens parameters together using five transmission electron microscopy (TEM) images of gold recorded at different focus settings.

At 200 kV, chromatic aberration (`Cc`) and energy spread (`dE`) enter the TEM model through a single quantity, the focal spread. Move the energy slider to explore pairs that preserve the fitted spread of 38.83 Å. They produce identical TEM images. Export always saves the original fitted profile.

The [Track A task](https://github.com/Advanced-EM/TEM-view-hackathon-2026/tree/8cc3755640e0c2b881a4c56113390a2a989ed2cc/challenges/01-twin-vs-reality) requires one value for each field. We assumed independent uniform distributions over the allowed ranges of `Cc` and `dE`. Given the fitted spread, we selected the pair with the highest expected score on a grid of 1,001 compatible pairs. The choice depends on that assumption.

## Validation

We simulated all seven images for each test profile, varying all 11 parameters and adding Poisson noise. The official scoring script gave mean scores of **85.58/100** on [32 development profiles](validation/paired.csv) and **85.32/100** on [16 separate validation profiles](validation/holdout.csv). The organizers hold the Mystery A reference profile, so its score remains unknown.

## Reproduce the fit

Use Python 3.12 and Node.js 22. Run these commands from the project directory. The starter kit patches the simulator on first use, so use a dedicated checkout.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git data/kit
git -C data/kit checkout 8cc3755640e0c2b881a4c56113390a2a989ed2cc
git clone https://github.com/Advanced-EM/TEM-view.git data/TEM-view
git -C data/TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
python run.py fit --kit data/kit --simulator data/TEM-view
python -m unittest
```

Each fit writes `index.html`, `mystery-A.profile.json` and `diagnostics.json` to a new `results/run-*/` directory. Open that directory’s `index.html` to inspect the new fit.

TEM-view and its starter kit © 2026 Roberto dos Reis. This package excludes the simulator. See the [hackathon license](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/LICENSE.md).
