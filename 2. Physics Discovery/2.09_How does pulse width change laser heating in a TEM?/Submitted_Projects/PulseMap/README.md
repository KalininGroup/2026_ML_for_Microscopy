# PulseMap

A. Varikkassery Jagadheesh Chandran, L. Villalobos Ramos · Technical University of Darmstadt

How does pulse width affect laser heating of amorphous tungsten selenide on suspended graphene and MoSe₂? [PulseMap.ipynb](PulseMap.ipynb) combines a Gaussian beam model, a steady-state calibration from electron energy-loss spectroscopy, an 80-ring radial heat solver and analysis of published TEM images. The notebook includes the executed results and all 14 figures. The [figures folder](outputs/figures/) contains 14 PNG images and 13 vector PDFs. The registered TEM image is available as a PNG only.

## Reproduce the analysis

From this directory, in a fresh Python 3.12 environment, run

```sh
python -m pip install -r requirements.txt
python tools/execute.py
python -m unittest discover -s tests
```

The runner executes every code cell in a fresh IPython session and writes CSV tables and figures to `outputs/`. It leaves the packaged notebook unchanged. To explore the controls in sections 4 and 15, run `python -m jupyterlab PulseMap.ipynb` and execute all cells. The analysis runs offline after installation.

## Reference results

Predicted temperatures at switch-off for a 9.2 mW pulse from 298 K, assuming a 100 µs support response.

| Support under WSeₓ | Pulse width | Disk mean | Centre |   Rim |
| ------------------- | ----------: | --------: | -----: | ----: |
| Graphene            |       10 ms |     382 K |  388 K | 376 K |
| MoSe₂              |       10 ms |     571 K |  732 K | 414 K |
| MoSe₂              |     300 µs |     565 K |  727 K | 409 K |

On MoSe₂ the shorter pulse uses 3% of the absorbed energy and retains 97.9% of the steady mean temperature rise. Time above 90% of that rise drops from 9.86 ms to 0.155 ms, including cooling. The support response time remains unmeasured. The published TEM images show cumulative exposure and cannot establish how much crystallisation a single pulse produces.

## Data and attribution

The [input tables](data/) come from the challenge. The [parameter registry](evidence/parameters.csv) records their use and model assumptions. The solver and analysis are in [pulsemap/](pulsemap/). The verification suite uses [the baseline reference](results/summary.csv).

TEM samples derive from Liu et al., *ACS Nano* (2021), [Movie S1](https://doi.org/10.1021/acsnano.1c00571.s002) and [Movie S2](https://doi.org/10.1021/acsnano.1c00571.s003), under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The [frame manifest](evidence/frames.json) and [sources](evidence/SOURCES.md) document extraction, cropping, registration, annotation and spectral analysis.
