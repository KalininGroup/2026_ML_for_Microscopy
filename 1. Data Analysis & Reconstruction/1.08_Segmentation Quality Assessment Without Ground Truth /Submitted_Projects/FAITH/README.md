# FAITH

**Fidelity Assessment using Image Tests and Heuristics**

FAITH ranks supplied microscopy segmentation masks by evidence in the image
and exports a short list of boundaries to inspect.

## Run this first

Open **preview/Start-here.html** for the finished example. To reproduce it,
open a terminal in this folder. The real 3D image and all eight candidate masks
are included. Run:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_example.py
```

Open **example-results/Start-here.html** in a browser. It shows the ranking
and the first review location over the image. Mask **124** should be first by
boundary fit. See `example/expected-ranking.csv` for all eight. The example
launcher calls the same `faith.py` you can use for your own image.

## Use your own files

```sh
python3 faith.py stack.tiff --mask prediction-A.tiff --mask prediction-B.tiff --out my-audit
```

Give the tool one grayscale TIFF image or multipage TIFF volume and any number
of aligned, integer-label TIFF masks in the same geometry. It also accepts
2D or 3D NumPy arrays saved as NPY. Use distinct filenames or
`--mask ID=PATH` to handle duplicate names. Label 0 is background. In 3D the
default is a shared center window up to 40 × 256 × 256 voxels; use `--full`
for the entire volume if memory permits, or `--window` with start-stop pairs
per axis in Z, Y, X order. For 2D, the full image is the default.

Outputs: `ranking.csv` (order by edge fit), `metric-ranks.csv` (separate
checks), `review-locations.csv` (priority tiles), and `audit.json` (scope
and any unscorable inputs). The ranking compares masks of the same image.
For screenshots and the project-level validation and coverage, see the
accompanying project summary and the `results/` folder in this package.

## Results, source data, and license

Read [RESULTS.md](RESULTS.md) for batch scope and what validation showed.
The code is [MIT-licensed](LICENSE). See [DATA-SOURCES.md](DATA-SOURCES.md)
for the example data terms and dataset credits.

## Example provenance

CryoET020 image + eight supplied predictions, from the public
[Challenge cryoET dataset](https://zenodo.org/records/24830753), CC0.
Original array axes Z,Y,X; zero-based crop [35:75, 128:384, 128:384].
The cropped TIFFs preserve original intensity/label values. Example output
coordinates are relative to this crop. The reusable CLI records the input
geometry and returns coordinates relative to the image you provide.

