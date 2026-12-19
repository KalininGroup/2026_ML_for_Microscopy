# Les Fortiches | Challenge 3.7, Track B

[Read the report](report.md) or open [TrackB.ipynb](TrackB.ipynb) to inspect the gold diffraction calibration. The fitted profile changes only the camera length calibration. It applies to this experimental pattern independently of Mystery A.

## Run the notebook

Use Python 3.12, Node.js 22.15 or later and Git. Run these commands from this directory in a POSIX shell. Use dedicated checkouts because the kit patches TEM-view on first use.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git data/kit
git -C data/kit checkout 8cc3755640e0c2b881a4c56113390a2a989ed2cc
git clone https://github.com/Advanced-EM/TEM-view.git data/TEM-view
git -C data/TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
jupyter lab TrackB.ipynb
```

Select the Python kernel in the new environment and run all cells. The analysis checks the file checksum and downloads the TIFF from Zenodo if it is missing. Compare the resulting camera length and sector statistics with the values in the report.

## Grain orientation experiment

The final cell tests how averaging over grain orientations changes the intensity around the Au 220 ring. A temporary Node.js module hook in `grains.mjs` changes the in-plane rotations of the gold particles in memory. It leaves the TEM-view source files on disk unchanged. The hook checks for the expected code in the pinned revision.

`grains.py` requires the unmodified control to match the kit image pixel for pixel. It then groups seeds 1–256 into eight batches of 32. For each batch it averages the first 1, 4, 16 and 32 intensity images before measuring angular variation. Each run writes the eight values per group size to `runs/<run>/result/grains.json`.

## Sources

- Carter Francis, [Pyxem 4D STEM Demo Data](https://doi.org/10.5281/zenodo.15490547), CC BY 4.0. We extracted radial profiles and angular statistics from `au_xgrating_20cm.tif`.
- TEM-view and the starter kit © 2026 Roberto dos Reis. See the [hackathon license](https://github.com/Advanced-EM/TEM-view-hackathon-2026/blob/8cc3755640e0c2b881a4c56113390a2a989ed2cc/LICENSE.md).
