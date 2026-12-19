# Reproduce the error estimates

Run commands from this directory in a complete checkout. The default paths use ../identity, ../pairs and ../cells. The map opens from a local file without Python or a network. Keep the two projects separate. This experiment uses only Same Sites.

## Check the archived measurements

Python 3.12 with NumPy suffices to check the saved numbers.

```sh
python -I -B verify.py
python -I -B check_results.py
```

The check compares each prediction with the archived error and site labels, verifies per-field selection and calculates per-composition summary statistics for every model. For the new stack it also reconstructs each vector from the sealed detector coordinates and compares it with both fitted reference tables. The procedure checks the arithmetic and grouping. It cannot certify a physical position.

## Train again

We used Python 3.12.14, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0 and Pillow 12.3.0. Use a single thread for BLAS and OpenMP. The numerical code uses fixed seeds and assertions. Use a fresh output directory for each run. The two synthetic checks test the feature physics and held-out label isolation.

```sh
python -I -B test_features.py
python -I -B test_group.py
python -I -B registration.py
python -I -B evaluate.py ../new-pm-replay
```

The model uses the saved readouts of both detectors. The complete internal replay produced five files identical byte for byte to those in results. To reproduce the figure and reporting notebook from the archive use matplotlib, pandas, IPython, ipykernel, nbformat and nbclient. The notebook runs the summary and calibration analysis. Training is separate.

```sh
python -I -B figure.py
python -I -B book.py
```

## Bring a new image

For fresh detection also install PyTorch. The recorded run used PyTorch 2.13.0+cu130 on CUDA. The archived detector supports CPU. CPU timing and identity of the external CPU outputs were not tested. Obtain the [ParticleLocSeg code at the pinned revision](https://github.com/benke97/ParticleLocSeg/tree/09d3bf9aaec550b55c1cc03c305ad65aea949fae) and the [localization weights](https://zenodo.org/records/10887716). Place the original files in the following layout in a separate directory named inputs. The detector checks both hashes before loading the model.

```text
inputs/
  weights_localization_model.pth
  ParticleLocSeg/
    models.py
```

Use a single-channel image without text, borders or a scale bar, 96 to 1024 pixels on each side. The supported physical scales are 15.625 and 31.25 pm per pixel. Use a calibrated value from the acquisition. Do not select the nearest value for an unsupported image. A TIFF, grayscale PNG or numerical 2D NumPy array is acceptable. Keep the resulting HTML private because it embeds the image.

```sh
python -I -B viewer.py my-check.html --image image.tif --pm-per-pixel 15.625 --weights inputs
```

This command uses no test labels. It fits the fixed estimator on archived Sm-BFO training data. It considers every fully linked detection with all five filtered points at least eight pixels from the image boundary as a possible centre. It does not assign site types. This differs from the reference-nominated subset in the benchmark. A single-frame smoke test on the first SrTiO₃ frame produced 651 proposals without accessing any SrTiO₃ reference. The map cannot certify an unfamiliar sample.

## Repeat the acquisition check

Use [STO-stack.h5](https://zenodo.org/records/8190744) from Vasudevan and Duscher. The conversion used h5py 3.16.0 and NumPy 2.2.6. Verify the SHA-256 through prepare_stack.py. It converts the input to float64 and validates the sequence axis and both spatial scales. Use the same environments as above for detection and evaluation.

```sh
python -I -B prepare_stack.py STO-stack.h5 stack.npy
python -I -B external.py predict stack.npy ../new-sto-replay inputs
python -I -B external.py score stack.npy ../new-sto-replay
python -I -B viewer.py new-map.html --stack stack.npy
```

Prediction writes the pre-reference seal. Scoring checks the saved hashes before registration. A second full run reproduced all 18 files in transfer byte for byte on this computer. The map generator reads the committed estimates and an optional original stack for the background. Omit --stack for the 13 Sm-BFO windows alone. The interactive check uses Playwright with Chromium, if installed.

```sh
python -I -B test_map.py ../map-checks
```

The development record is a local hash lock. It is not independent preregistration. The raw images, code revision, model weights, hardware and software versions matter when interpreting any difference on another machine.