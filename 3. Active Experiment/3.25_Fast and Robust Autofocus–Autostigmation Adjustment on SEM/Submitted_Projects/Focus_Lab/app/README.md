# Focus Lab

[Download the viewer](https://github.com/rdpujari/travel-limits/raw/main/app/Focus-Lab.html) or open `app/Focus-Lab.html` from a local checkout. GitHub displays the source file page. Save the raw HTML and open it in a browser. No server is needed.

[Desktop view](preview/wide.png) · [Phone layout](preview/phone.png) · [Manual tuning](preview/Tune.png) · [Benchmarks](preview/Benchmarks.png) · [Stress tests](preview/Stress.png)

## What to try

* **Replay** opens on a selected recovery in volume 32. Switch to PPO vs return to follow both paths. Press Space to play, use the arrows to step, or click a chart position. Select an image to enlarge it. Changing the reserve changes the saved branch. The faster branch stays onscreen while the other finishes.
* **Manual tuning** includes every recorded position in volume 10. Pick a cap of 20 or 25. Each move requests an image. Stop to reveal the expert offsets and inspect the saved Agreement run from that start, using seed 325 with the acquisition date held out. The human can infer the grid edges. This is a practice exercise.
* **Benchmarks** covers seven caps on the volume and date splits. Only 25 was tested for the joint date and magnification split. Click a volume to see its results. The return panel has separate controls for total budget and reserve.
* **Stress tests** shows simulation results. The focus sweeps use a different set of fields from the repeat experiment. The viewer does not operate EDMORE or a microscope.
* **Export CSV** saves the current selection. Rates are fractions. A strict stop requires a correct finish without a synthetic frame.

To practice on another [SEM-FASTGym V1.0](https://doi.org/10.5281/zenodo.25042491) volume, choose the original folder named `vol_01` through `vol_40`. The app checks every required PNG against its SHA-256 digest locally. A mismatch leaves the previous trial intact. Only the automated path may enter the synthetic margin. The manual path inspector labels those positions and omits unavailable images.

## Build and test

Run from the repository root with Python 3.12. The checked-in HTML is both the standalone viewer and the container for its image and trajectory caches. Keep a copy while editing. The builder reads the [source](src/) and reconstructs the benchmark data from the study tables. It needs the HTML for the binary assets and selected paths. The original workspace’s research manifest digest appears in the viewer. The [repository manifest](../release-sha256.json) covers the files distributed here.

~~~sh
python -I -B app/build.py
python -I -B app/build.py --out preview.html
python -I -B app/plot.py
~~~

The first command compares the build byte for byte. The second writes a new file without overwriting an existing one. The third regenerates the [visit and stop figure](stops.svg). The build checks the 26 paths behind 14 replay examples, the 50,692 manual comparison paths, and the 343 original volume 10 images. The optional browser test needs Microsoft Edge and the Python Playwright package.

~~~sh
python -m pip install playwright
python -B app/test_offline.py
~~~

The test launches headless Edge offline and saves screenshots to a temporary directory. Set `SEM_DATA` to the directory containing the original volumes to test a complete volume 01 import too. The desktop and phone widths are browser viewports.

Recorded imagery © the [SEM-FASTGym authors](https://doi.org/10.5281/zenodo.25042491), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The viewer uses selected, resized images and labels synthetic margin frames. See [provenance](../focus/analysis/Provenance.md).
