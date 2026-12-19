# Ferroelastic Lamellae and Anisotropic Ferroelectric Domain-Wall Motion in PZT Ceramics

ML for Microscopy Hackathon 2026, Challenge 2.1
https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/2.%20Physics%20Discovery/2.1%20Physics%20of%20Ferroelectric%20Domain%20Dynamics

Team: CatMat/Nannan Zhang

Time-resolved PFM data of PZT ceramics are converted into maps of when each pixel switched, and used to measure how the direction of domain-wall motion relates to the existing ferroelastic lamellae.

![Main figure](results/main_figure.png)

## Key results

- **Direction:** under positive bias, wall advance is anisotropic in three grains (odds ratios 19, 5.4 and 6.2 between the fastest direction and its perpendicular). The fastest direction lies within 9° of the lamellae in two grains and 10-20° away in the third.
- **Controls:** the odds ratios exceed those of simulated isotropic growth from the same initial domains, and trace and retrace channels agree.
- **Main limitation:** in two of the grains the lamellae lie close to the scan axes. Only HH grain B excludes both scan axes, and its lamella axis lies at or just outside the confidence interval of the fit.
- **Counterexample:** as DD returns from -19.5 V to 0 V, one grain favours a direction 40° from its lamellae.
- **Kinetics:** in HH, more than 99% of the switched area grows from existing domains. In grain A, median arrest is 53 min across lamellae and 12 min along them; grain B shows no significant difference.
- **Prediction (exploratory):** lamella direction alone lowers the 8-scan forecast error by 21% from scans 27 and 30. Earlier forecasts do not improve.

The full report is in [report.pdf](report.pdf).

## Model

The signed response is $S=A\cos(\varphi-\varphi_0)$. For an unswitched pixel touching a wall, the switching probability $p$ per scan follows

```math
\ln\frac{p}{1-p}=\beta_0+\beta_1\cos 2\theta+\beta_2\sin 2\theta+\beta_3 d+\beta_4 e^{-g/\ell}+\beta_5\ln n
```

Here $\theta$ is the wall normal, $d$ the distance to switched material, $g$ the distance to the grain boundary ($\ell$ = 0.5 µm) and $n$ the scan number. The odds ratio is $e^{2B}$, where $B^2=\beta_1^2+\beta_2^2$.

## Run

    pip install numpy pandas scipy scikit-image scikit-learn matplotlib pillow igor2
    python pipeline.py --hh HH_Series.zip --cc CC_Series.zip --dd DD_Series.zip

Download the three zip files from Zenodo (doi.org/10.5281/zenodo.23320089). The run takes about 15-20 minutes and writes the figures and main numbers to `results/`. Without the zip files, `python pipeline.py` downloads the public GIFs and runs on those, with slightly different numbers.

| File in `results/` | Content |
|---|---|
| `main_figure.png` | Domain evolution and wall kinetics |
| `pinning.png` | Where and how long walls wait |
| `other_series.png` | Direction test on CC and DD |
| `cc_check.png` | Phase-threshold check |
| `results.json`, `pinning.json`, `robustness.json`, `other_series.json`, `check_*.json` | Fitted values |
| `run_log.txt` | Full output, including forecasts |

## Notes

- Committed results use the raw `.ibw` files: 20 nm pixels for HH, 16 nm for CC and DD. HH is averaged to 40 nm for the forecasts.
- Grain outlines were traced by hand on topography (`POLY` and `POLY2` in `pipeline.py`).
