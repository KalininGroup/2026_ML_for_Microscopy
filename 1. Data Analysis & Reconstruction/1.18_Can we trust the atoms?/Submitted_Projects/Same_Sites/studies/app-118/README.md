# Cutoff audit app

16 December 2026, updated 17 December

A single-file Streamlit app that shows how sensitive atomic-column spacings are to the starter's peak cutoff after smoothing. It is a retrospective audit tool. It does not choose a cutoff and does not certify a spacing. The evidence and its limits are in the [rule study](../rule-118/README.md).

## What it shows

The app has six tabs.

1. **This image.** The effective cutoff, computed from the image alone, and three panels on one scale: raw, smoothed at the starter cutoff of 0.25, and smoothed at the chosen cutoff. Each raw spacing is drawn as found, dependent on the cutoff (found at a lower one), or lost at every cutoff tried. The figure downloads as PNG.
2. **Cutoff sweep.** Sites found and raw spacings surviving against the cutoff, with no labels. For the ten saved frames it adds measurable reference spacings, extra detections and agreement with the fitted references, per frame and pooled.
3. **Spacings.** A filterable table of every raw spacing with its state. Set a pixel size to add picometre columns. Exports as CSV.
4. **Displacement bias.** The simulated recovered-against-imposed plot at each thickness from the [evidence folder](../evidence-118/README.md), and the gain bound from the [thermal study](../physics-118/README.md) for an apparent column shift. Oxygen can be set to unknown, stays, follows or moves opposite, and focus to zero defocus, within ±4 nm of it, or unknown. With oxygen or focus unknown the app gives no bound and says why. The opposite case uses the one antiparallel simulation (O moved 10 pm against Ti) and answers only when the implied range contains 10 pm. This tab is SrTiO₃ simulation only and does not depend on the loaded image.
5. **Evidence and limits.** What the studies found, including the rule that failed its 90% bar, and what the tool does not do.
6. **Ensemble detector.** The voting ensemble of the [ensemble study](../ensemble-118/README.md) on the same image, beside the starter at the sidebar settings, with either the first weights or the [retrained](../wide-118/README.md) ones. For a saved frame it counts reference spacings measurable by each. The detections export as CSV. This tab needs PyTorch (`pip install torch`), which `requirements.txt` leaves out; without it the tab says so and the other five work as before. The first weights were trained on columns 8 to 14 px apart and measured fewer spacings than the starter on a data set with wider spacings; the retrained ones fell below the starter on closely spaced synthetic columns. No rule for choosing between them has been tested.

Upload accepts PNG, TIFF or `.npy`. An image of 1024 × 1024 px takes about 10 s and one of 2048 × 2048 px about 40 s. A file that cannot be read, and an image in which nothing is found, each get a plain message. The sidebar sets the Gaussian width and the cutoff, and one button returns to the starter defaults.

## Run

```
pip install -r requirements.txt
streamlit run app.py
python -E -B app.py --selftest
```

`requirements.txt` pins the versions the app was tested with: Streamlit 1.68.0, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and Pillow 13.0.0, on Python 3.14.

The self-test needs NumPy, SciPy, Matplotlib and Pillow. It reproduces 733 raw and 702 smoothed sites, 455 of 514 measurable spacings at 0.25 and 489 at 0.20, checks the cutoff equivalence on all ten frames, draws every figure, and runs a blank image and `.npy`, PNG and TIFF files through the upload reader. With PyTorch installed it also checks that the ensemble measures 508 of 514 reference spacings on the ten frames with the first weights and 506 with the retrained ones. It also checks the guards:

- a stack of frames, or an array with an unexpected third axis, is refused with a message asking for one frame;
- a NaN or infinite shift, or a misspelled oxygen setting, raises an error;
- a negative shift gives the same range with a negative sign;
- a bound whose implied Ti shift lies partly outside the simulated 5 to 20 pm is marked, and the app shows a warning. One that lies wholly outside is refused;
- a thickness range that holds a plane which failed its checks is refused;
- unknown oxygen and unknown focus are refused, each with its reason;
- within ±4 nm of focus the interval at 3.1 nm is wider than at zero defocus and still below 1, and other thicknesses are refused;
- the app's bound equals `tool118.bias_bound` for the same inputs.

`test_app.py` drives the app headless under Streamlit: 38 steps, or 39 with PyTorch, covering four cutoffs, three filter widths, the reset button, all ten saved frames, the pixel size, positive, zero and negative apparent shifts, each oxygen setting, a thickness range with no valid plane, each focus setting, three thickness planes, the table filter including an empty selection, the upload source with no file, and the ensemble tab (the retrained weights, or the install hint when PyTorch is absent).

```
python -E -B test_app.py
```

Tested on 17 December in two environments: the one the app was written in, and a fresh virtual environment built from `requirements.txt` alone, where the self-test and the headless test passed and `streamlit run` answered on its health endpoint. That fresh-environment run predates the ensemble tab and the dark theme; the current version was tested in the first environment, with and without PyTorch on the path. All five tabs were viewed in a browser on 16 December, before the guards were added. Uploads were later run through the browser's file input: a 16-bit TIFF, arrays up to 2048 × 2048 px, a constant image and an unreadable file, on the cutoff tabs and on the ensemble tab.

The app does not test whether an image shows atomic columns. The finder returns peaks and spacings for pure noise, so load frames you already believe are lattice images.

The moves-opposite setting was added after the results were read. Its gain is the apparent column shift divided by the Ti shift, from one simulated case at 10 pm.

The focus setting was added on 17 December, after the [defocus series](../convergence-118/README.md) was read. The gains were simulated with the probe focused on the entrance surface. At 3.1 nm a Ti-only shift reads 0.58 of its size at −4 nm defocus, 0.89 at +4 nm and 1.18 at +8 nm, so a bound from the zero-defocus gains does not hold away from focus. For "within ±4 nm" the interval is widened to cover the 95% intervals at the five simulated settings, 0.48 to 0.95 for a Ti-only shift. That series is at 3.1 nm only, at 10 pm and 8 configurations, so other thicknesses get no bound at that setting. Values between the five settings were not simulated.

The starter finder and `trust118.py` are imported unchanged. The bound comes from [tool118.py](../trust-118/tool118.py), the same function the [trust tool app](../trust-118/app.py) uses, so the two apps give the same answer. That app's learned warning score is left out here. The saved frames adapt [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) images, CC BY 4.0.
