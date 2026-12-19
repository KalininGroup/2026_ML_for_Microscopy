# Real data candidates

Found by web search on Dec 14 (Valency only indexes papers; one candidate's paper came from Valency). All CC BY 4.0. Nothing downloaded yet.

| Zenodo record | What it is | Size | Use for us | Unknowns |
|---|---|---|---|---|
| [7858424](https://zenodo.org/records/7858424), Bertoni et al. (CNR-Nano, Thermo Fisher, FZJ), paper 10.1016/j.ultramic.2022.113663 | Notebook that builds the Ronchigram database and analyzes experimental data; reduced test set of 100 images with arrays that look like labels (`ab.npy`, `par_redux.npy`, `Y_redux.npy`) | notebook 0.7 MB; `img_redux.npy` 419 MB; `X_redux.npy` 41 MB; small arrays under 11 kB; network weights 32 MB | Labeled Ronchigrams to test our measurement against known aberrations; the notebook may show their experimental cases and the 40 mrad setup | Whether the 100 images are simulated or experimental |
| [17041454](https://zenodo.org/records/17041454), Seifer, Houben, Elbaum (Weizmann) | 4D-STEM of a double carbon foil with gold particles, defocused probe, DECTRIS ELA 256 x 256, 200 x 200 scan, Themis with CEFID | one zip, 9.2 GB | Real Ronchigrams on amorphous carbon at known probe positions: tests the two-image fit with real noise, and probe-shift local magnification (which the twin can't do) | Defocus and convergence angle not in the metadata; may be in the file headers |
| [13891904](https://zenodo.org/records/13891904), Pattison (LBNL), BEACON | Aberration stacks on HfO2 and Au particles, one per aberration (C1, A1, B2, A2), with a viewer script | 14.7 MB (each C1 stack), 103 MB (each other stack) | Real images under known, deliberately applied aberrations: a test of any metric or measurement against applied values | Whether these are Ronchigrams or STEM images; values likely in the .emd metadata |
| [10629667](https://zenodo.org/records/10629667), Houben, Seifer, Elbaum | Raw 4D-STEM of carbon, water, SiO2, PBS at 200 and 80 kV, filtered and unfiltered | one zip, 6.9 GB | More real amorphous-film frames | Defocus not stated |

Order to try: the small files first (the Bertoni notebook and label arrays, one BEACON C1 stack), then the big ones only if they earn it.

## What each set turned out to be

Downloaded Dec 14 into `data/<name>_<record>/` (gitignored), md5 checked against Zenodo. Scripts are read as text, never run.

**Bertoni 7858424: simulated, not experimental.** 100 Ronchigrams from their own simulator: 300 kV, 40 mrad aperture, C1 −2.2 to −1.8 µm, amorphous carbon phase π/4, detector blur (FWHM 2.1 px) and ±1/200 uniform noise. Labels: `par_redux` (100 × 25), coefficients in meters = `par_redux × ab`, Krivanek notation χ = 2π/λ Σ C θ^(n+1) cos(mφ)/(n+1), up to fifth order. Their convention maps to ours as C10 = C1, C12 = A1, C21/3 = B2, C23 = A2, C30 = C3, C34 = A3. One image per sample, so it can't test the two-image fit, but it's a labeled benchmark from another lab's simulator for any single-image method.

**BEACON 13891904: real HAADF STEM images, not Ronchigrams.** Each `.emd` (HDF5) holds `data/aberration_stack/data`. C1 stacks: 7 images, 1024 × 1024, applied C1 −9 to +9 nm (HfO2; ±75 nm for Au particles, from the viewer script). A1, B2, A2 stacks: 7 × 7 grids over the x and y components, axis values in `dim1` and `dim2` (meters). Real-instrument ground truth for any image-sharpness metric.

Spot check (exp10, HfO2 C1 stack): both metrics peak at the applied zero on real data.

| Applied C1 (nm) | −9 | −6 | −3 | 0 | +3 | +6 | +9 |
|---|---|---|---|---|---|---|---|
| Normalized variance (BEACON's metric) | 0.0120 | 0.0134 | 0.0164 | 0.0184 | 0.0176 | 0.0133 | 0.0113 |
| Gradient energy (ours) | 0.0052 | 0.0059 | 0.0068 | 0.0075 | 0.0070 | 0.0056 | 0.0051 |

## Weizmann sets, Dec 14

**10629667 (Houben, Seifer, Elbaum): not Ronchigrams.** 6.9 GB zip, md5 ok. `ScatteringData/` holds scattering measurements: Themis 200 and 80 kV (carbon, ice, SiO₂, vacuum, tilted 0° and 60°, energy-filtered and not) as Panta Rhei `DataCube_0.prz` cubes of 1.3–12 GB with a 512 × 512 `mean_diffraction.mrc` each, and Arina 200 kV runs (PBS solution, camera lengths 200 and 1000 mm) as `.h5` frames plus 1024 × 1024 virtual ring images (`ring1`–`ring16.mrc`). The mean patterns are a nearly point-like direct beam with the amorphous carbon ring around it (`results/data_wz10629667_mean.png`): a small-convergence diffraction setup for cross sections, with no shadow image inside a bright disc. Nothing here tests a Ronchigram measurement. Not extracted.

**17041454 (Seifer, Houben, Elbaum): real defocused-probe Ronchigrams.** The first copy was corrupted (two curl processes appending to one file); the fresh download is 9,224,908,304 bytes, md5 ok. The zip holds two Panta Rhei `.prz` files of 10.5 GB each, `ELA_NonFiltered_DoubleLayer` and `ELA_ZLP_DoubleLayer`. A `.prz` is a NumPy zip: `data.npy` is a plain float32 array (200 × 200 scan × 256 × 256 detector, stored uncompressed, so it memory-maps in place), while `meta_data.npy` and `data_model.npy` are pickled object arrays. We never unpickle them. `align/data_prz_meta.py` lists their contents as pickle opcodes without running anything. The non-filtered file is extracted to `data/weizmann_17041454/extract/` (gitignored).

Metadata: Themis, 200 kV, NP probe mode, spot size 6, ELA at binning 2 (75 µm pixels), camera length 0.115 m (projector D mode), 0.5 ms frames, scan step 0.706 nm (calibrated length), CEFID filter in ESI mode with the slit open for this file. No defocus and no convergence angle are recorded.

What the frames show (`results/exp19_wz_frames.png`, `align/exp19_wz_*.py`):
- A bright aperture disc about 190 px across, with speckle inside. Near the scan corners the shadow of a foil edge crosses the disc. The virtual bright-field image shows the double carbon foil edges and a gold particle.
- Low dose: about 5 counts per pixel in the disc per frame. Two raw frames one scan step apart don't correlate (0.01) because shot noise dominates.
- After a 3 px Gaussian smoothing, the speckle is a shadow image that moves linearly with the probe. One scan step (0.706 nm) moves it by (16.7, 0.8) px for x and (2.2, −15.6) px for y. Two and three steps give about 33 and 49 px. Correlation after the shift is 0.3–0.5. Those two vectors are the local magnification matrix: 6% different in length and 85° apart rather than 90°, so either astigmatism or scan distortion (to separate later). Scan and detector are rotated about 90° and mirrored relative to each other.
- The power spectrum of the central 128 px, summed over 900 frames, rises above the shot-noise floor out to about 0.1 cycles/px and is slightly elongated near the center. There are no distinct Thon rings (`results/exp19_wz_spectrum.png`).

Use for us: real Ronchigrams on amorphous carbon at an unknown but large defocus. Probe-shift local magnification (open idea 5) works directly on them. The dose is too low per frame for ring fitting, so a Lupini-style fit would need many frames summed, or measurements built on the probe-shift matrix. The ZLP-filtered file is still to look at.
