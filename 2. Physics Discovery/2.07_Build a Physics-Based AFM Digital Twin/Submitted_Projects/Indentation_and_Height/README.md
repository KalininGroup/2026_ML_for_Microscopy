# Separating indentation from surface height in a digital twin of an atomic force microscope

Gabe Graves (Trained Matter) · [Microscopy Hackathon 3, challenge 2.7](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/2.%20Physics%20Discovery/2.7_Build%20a%20Physics-Based%20AFM%20Digital%20Twin/2.7_README.md)

[![Watch the narrated scan](presentation/poster.jpg)](presentation/afm.mp4)

An atomic force microscope presses down on a flat, soft insert and a real pit. At one nanonewton, the two features look almost identical. At one eighth of the load, only the first dip shrinks. Try changing the sample or the feedback loop to see when this test stops working.

[Read the two-page report](presentation/summary.pdf) · [Editable paper](presentation/summary.docx) · [Watch the narrated scan](presentation/afm.mp4) · [Read the transcript](presentation/transcript.md) · [Captions](presentation/captions.vtt)

![The simulated specimen, two measured profiles and extrapolated depths with and without adhesion.](presentation/contact.png)

## Run the experiment

The simulation and tests use the Python 3.11+ standard library. No downloads, weights or microscope connection are needed. From the project directory run

```sh
python demo.py
python verify.py replay
python -m unittest -v
```

With uv, prefix each command with `uv run --no-project --python 3.12`. The first command writes a new `replay/scans.csv` and `replay/metrics.json`. The second recomputes the feature depths and reconstruction errors from those rows. It also predicts a third scan at 0.5 nN, runs that scan and reports the largest position discrepancy. Omit `replay` to check the [supplied traces](data/scans.csv) and [settings and results](data/metrics.json).

## Change the experiment in Python

Each site specifies the unloaded height in nm, reduced elastic modulus in GPa and optional adhesion in nN. The controller gets only the cantilever measurement. State carries from one site to the next, in scan order.

```python
from twin import Probe, Scan, Site, scan_line, unloaded_height

line = [Site(0, 1.0), Site(0, 0.1), Site(-1, 1.0)]
probe = Probe(radius_nm=30, stiffness=1.0)
lo = scan_line(line, Scan(load_nn=0.125), probe)
hi = scan_line(line, Scan(load_nn=1.0), probe)
for a, b in zip(lo, hi):
    print(round(unloaded_height(a.z_nm, b.z_nm, 0.125, 1.0, probe), 2))

tap = scan_line(line, Scan(mode="tapping", amplitude_ratio=0.8), probe)
for r in tap:
    print(round(r.amplitude_nm, 2), round(r.phase_lag_deg, 2))
```

In the full scan, the amplitude settles at 3.20 nm over both materials. The phase lag relative to the drive shifts from 55.48° on the stiff rim to 54.34° on the insert. In contact mode the phase has no physical reference. To change the feedback, pass e.g. `pid=PID(ki=0.2)` after importing `PID`. To change scan speed, vary `cycles_per_pixel` at fixed frequency and pixel spacing.

## What the numbers mean

The 800 nm line has 161 positions. A flush insert occupies [160, 320) nm and a 1 nm pit occupies [480, 640) nm. Depth is the mean scanner height across x = 0…95 nm minus the mean over the central 17 positions of each feature.

| Contact scan | Soft patch depth | Real pit depth |
| --- | ---: | ---: |
| 1 nN | 0.967 nm | 1.000 nm |
| 0.125 nN | 0.242 nm | 1.000 nm |
| Extrapolated to zero load | 0.000 nm | 1.000 nm |

Two readings always fit a straight line. A third load tests whether that line predicts the scanner reading between them. The two columns below are maxima over all 161 positions, including the step edges.

| Conditions | Error in estimated unloaded height | Error predicting z at 0.5 nN |
| --- | ---: | ---: |
| 24 cycles per pixel | 0.00161 nm | 0.00038 nm |
| 1 cycle per pixel | 1.041 nm | 0.265 nm |
| 24 cycles, 0.25 nN adhesion | 0.378 nm | 0.023 nm |

![Forward and reverse scans across the edge of the pit, with loss of contact at short dwell times.](presentation/feedback.png)

The third scan can flag disagreement. It cannot say which assumption failed or bound the unloaded height error. Adhesion leaves a false depression of 0.297 nm even after correction. With one cycle per pixel, the forward and reverse 1 nN scans disagree by 1.00 nm at the pit edge.

## What is being integrated

In [twin.py](twin.py), positive deflection u points away from the sample. Increasing the scanner coordinate z retracts the sample. At local height h the tip gap is g = z + u − h. With θ = 2πf₀t, the one-mode equation in nm is

```text
u″ + u′/Q + u = F_tip(g)/k + D cos(θ)
D = 0 in contact mode, A_free/Q in tapping mode
```

Inside contact, indentation δ = −g gives repulsion (4/3) E* √R δ^(3/2). The optional attraction is constant in contact and decays as 1/(1 + g/0.3 nm)² outside it. This is a simple test of sensitivity to adhesion. The default interaction has none.

Classical RK4 advances u and its velocity over 96 substeps per period. The vertical scanner follows a held command with a first-order 3 µs response. Once each period, the incremental PID changes that command by

```text
Kp (e − e₁) + Ki e + Kd (e − 2 e₁ + e₂)
```

Here e₁ and e₂ are the previous two errors. Contact error is k times mean bend minus target load. Tapping error is target amplitude minus the fundamental amplitude from sine and cosine projections. Gains are per update, in nm per nN for contact or nm per nm for tapping. Each row records end-of-period z and final-period statistics, including mean and peak interaction force. The first site receives 180 extra settling cycles. One cycle lasts 12.5 µs at 80 kHz.

In static nonadhesive contact, u = F/k and z + F/k = h − C F^(2/3). The coefficient C depends on the tip and material. Fitting the intercept separately at each pixel eliminates C. The estimate uses the commanded loads and measured z, with no access to h or E*.

For a convergence check, run `python demo.py --out replay/fine --steps 192` and `python verify.py replay/fine`. Doubling time resolution changed the slow reconstructed profile by less than 0.00001 nm and the tapping z trace by less than 0.0001 nm at every pixel. Check convergence again if you change stiffness or gains. A fixed step need not resolve an arbitrarily stiff contact.

## Limits and credits

These are noiseless simulations. The inverse calculation shares the forward model's contact law. The sample is a sequence of local elastic half-spaces, with no lateral convolution, creep, drift, detector noise or higher flexural modes. Treat the discontinuities as idealized changes between pixels. No hardware calibration or experiment is claimed.

Boris Slautin proposed the challenge. Gabe Graves is the solo entrant. The simulator makes no model calls.

The contact law follows [Stekelenburg, chapter 5, equation 5.2a](https://pure.tue.nl/ws/files/46802646/544101-1.pdf#page=34). For the driven oscillator and different force models, see [Guzman et al., dForce](https://doi.org/10.3762/bjnano.6.36).

## Rebuilding the presentation

The numerical experiment does not need any of these optional tools. The paper uses the standard LaTeX article class. With TeX Live and uv installed, run the following from the project root to regenerate the figures and PDF. The plots use Matplotlib and the Liberation Sans font.

```sh
uv run --python 3.12 presentation/plots.py
cd presentation
pdflatex -halt-on-error summary.tex
pdflatex -halt-on-error summary.tex
```

The film replays the supplied [scan data](data/scans.csv) at 1 and 0.125 nN, then adds 0.25 nN of adhesion to show why the flat insert still appears recessed after the two-load correction. The cantilever cross sections and the closing force–distance curve are schematics. The third-scan error it quotes comes from `verify.py`. The film is supplied as rendered. For captions, load [captions.vtt](presentation/captions.vtt) in your player.

## Offline replay on December 17, 2026

The demo regenerated both contact loads, both scan speeds, the adhesive case and the tapping scan. The CSV and JSON matched the supplied files byte for byte. The two scans used the same mechanical parameters except for load. No model fitting or microscope hardware is involved.

We ran `python demo.py` on a shared Linux workstation with one 64-core AMD engineering-sample processor (family 25, model 1, 128 logical CPUs) and 503 GiB of usable RAM. The process had a six-CPU quota and a 24 GiB memory limit. CUDA was disabled. The measurements include a new Python process on each run and exclude installation. Other jobs were active.

Three runs took 5.89, 5.04, 4.58 s (median 5.04 s). Peak resident memory reported by GNU time was 17 MiB. These timings describe this replay on a shared machine. They are unsuitable for comparing controller speed across projects.

The replay used Python 3.12.12 with the standard library.

## Reward card, pitfalls and next physical experiment

- [Reward card](REWARD_CARD.md) specifies the observables, load/dwell action space, falsification rule, independent height verification, and model boundary.
- [Pitfalls and pre-checks](PITFALLS.md) catalogs the five observed instrument/analysis failure modes (single-load indentation confusion, fast-scan detachment, unmodeled adhesion bias, tapping-mode compliance shift, and integrator stiffness) with concrete checks.
- Machine-readable line traces and metrics are archived in [data/scans.csv](data/scans.csv) and [data/metrics.json](data/metrics.json) (MIT [license](LICENSE)).
- **Next physical experiment:** Deploy the same dual-load plus intermediate-load falsification protocol alongside independent force–distance pull-off measurements on a physical AFM (for example, an automated Oxford Instruments Jupiter or OpenSPM platform) scanning a polymer-blend height/modulus standard, separating tip–sample adhesion from elastic indentation in real data.
