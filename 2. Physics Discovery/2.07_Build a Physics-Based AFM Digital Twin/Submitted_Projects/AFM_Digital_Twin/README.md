# Team Eureka | A physics-based AFM digital twin

**Machine Learning for Microscopy Hackathon 3 · Challenge 2.7 · Virginia Tech**

Can a flat patch look like a raised feature? This offline Python model predicts the signal of an atomic force microscope (AFM) in contact and tapping modes. The example below has one real bump on the left. The flat disk on the right is six times stiffer than the background. Varying load reveals how much contrast comes from indentation.

![Common height scale for the true surface, 1 and 4 nN contact scans and the recovered relief](results/comparison.png)

[Project summary](docs/Eureka_AFM_2_7.pdf) · [Technical video, 2m30s](docs/Eureka_AFM_2_7.mp4) · [Short cut, 2m](docs/Eureka_120s.mp4) · [Narration](docs/narration.txt) · [Numerical results](results/metrics.json)

## Reproduce

Use Python 3.10+ with NumPy and Matplotlib. The simulation core needs only NumPy. No key, model weights, external data, or microscope connection is required.

```bash
git clone https://github.com/ruuls/smartafm-2-7-team-eureka.git
cd smartafm-2-7-team-eureka
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python verify.py
python eureka_afm.py --output runs/demo
```

The last command writes scalar metrics (JSON), arrays (NPZ), and a comparison figure (PNG). On a desktop, use `python eureka_afm.py --explore` to change controls and press **Run scan**. Select **contact** for the load control or **tapping** for the amplitude ratio. The viewer uses a separate composite line with a material boundary at 160 nm. For headless systems use the default command with MPLBACKEND=Agg. To reproduce the numbers alone, run `python experiments.py`.

## Python API

```python
import numpy as np
from twin import Settings, scan, separate

h = np.zeros(160)
E = np.where(np.arange(160) < 80, 0.5, 3.0)  # reduced modulus, GPa
z = scan(h, E, adhesion_nN=0.3, cfg=Settings(load_nN=2))["z_nm"]
print(round(z[-1] - z[0], 3))  # 0.695 nm, though h is flat

r = scan([0]*6, 3.0, cfg=Settings(mode="tapping"), waveform=True)
print(round(r["peak_nN"][-1], 2))  # 11.88 nN
print(r["force_nN"].shape)          # (6, 96)

pair = []
for load in (1, 4):
    z = scan(h, E, cfg=Settings(load_nN=load, cycles=16))["z_nm"]
    pair.append(z - z[0])
relief = separate(*pair, 1, 4, adhesion_nN=0.3)
```

Pass a line or a 2D array of heights in nm. Modulus and adhesion can be scalars or broadcastable maps. Each row settles independently at its first point. Samples are held constant for an integer number of drive periods. At a pitch of 2 nm and 100 kHz, 16 cycles/pixel means 12.5 µm/s. Reverse the inputs and flip the output back to compare retrace with trace. Each direction starts from its own settled edge.

| Returned channel | Interpretation |
| --- | --- |
| z_nm | Scanner position before the final PID update at each pixel. Reference to the first value for relative height. |
| deflection_nm, mean_nN | Mean deflection and tip force in the final cycle |
| amplitude_nm, phase_deg | Fundamental magnitude and lag relative to the cosine drive. Phase is meaningful only in tapping mode with finite amplitude. |
| peak_nN | Largest sampled signed interaction force over the pixel, excluding warm-up |
| error_nm | Measured minus target deflection in contact, target minus measured amplitude in tapping |
| gap_nm, force_nN, motion_nm | Optional final-cycle waveforms with samples on the last axis |

## Model and assumptions

Let q be upward deflection, h surface height, z scanner height and g = z + q − h the gap relative to first contact. In dimensionless time τ = 2π f₀ t the first flexural mode obeys

```text
q'' + q'/Q + q = (A₀/Q) cos(τ) + F(g)/k
g ≥ 0 : F = −Fa [a/(a + g)]²
g < 0 : F = (4/3) E* √R (−g)^(3/2) − Fa
```

The drive is zero in contact mode. E* is the reduced modulus, a the cutoff, R the tip radius and Fa the attraction magnitude at contact. With nm, nN and GPa, the contact coefficient needs no unit conversion. The model uses a DMT-style force law and fixed-step fourth-order Runge–Kutta integration. We ignore base acceleration and hold z constant over one cycle. A synchronous sine/cosine projection supplies the tapping amplitude. The controller never reads the true height or modulus.

Once per period T, the integral accumulates Ki T e. A clipped command combines this integral with Kp e and Kd (e − e_previous)/T. The first-order scanner moves a fraction 1 − exp(−2π bandwidth T) toward the command. Integral and command are bounded by the travel limit. Inspect residual error for poor tracking, and increase steps per cycle for hard surfaces or abrupt changes. Results outside the demonstrated parameter range require new stability and refinement checks.

### Reproduction targets

| Experiment | Result |
| --- | --- |
| Flat 0.5 to 3 GPa boundary at 1, 2, 4 nN | Apparent steps of 0.475, 0.695, 1.055 nm |
| Contact profile at 12.5 vs 200 µm/s | Forward height RMSE of 0.035 vs 0.312 nm |
| Tapping at 4.8 nm amplitude, 0.5 vs 3 GPa | Peak force of 7.23 vs 11.88 nN at 96 steps/cycle |
| Two-load raster at 16 cycles/pixel | RMSE of 0.151 nm at 1 nN and 0.033 nm after separation |
| Two-load raster at 2 cycles/pixel | RMSE of 0.191 nm at 1 nN and 0.145 nm after separation |

The contact equilibrium indentation is [3(F + Fa)/(4 E* √R)]^(2/3). With common uniform adhesion the referenced scanner height has the form z(F) = h − C(F + Fa)^(2/3), where h and C are relative to the first column. Two registered loads eliminate C. The estimator uses only the measured relative z arrays, loads and adhesion. Unknown varying adhesion, viscoelasticity, noise, registration error and scanner lag can bias this extrapolation. Even in simulation the faster raster underestimates the 1 nm bump at its center (0.362 nm). The method doubles acquisitions and the higher load can increase sample stress.

RMSE uses all pixels against known synthetic geometry. The speed study uses a separate uniform 1 GPa profile, 2 nm pitch, reference at the starting edge, and a 2 nN target. The reversal estimate uses cross-phase under a local linear lag approximation. It is diagnostic, not ground truth. The 80 × 24 raster uses pixel coordinates, a Gaussian bump and a circular modulus inclusion. All simulation and evaluation inputs are defined in [experiments.py](experiments.py).

### Scope and sources

This is a forward model with numerical tests. No physical instrument has been calibrated or validated. It omits higher modes, lateral tip convolution, creep, hysteresis, thermal and detector noise, and wear. Use for simulation only.

- [Guzman, Garcia and Garcia, dForce (2015)](https://doi.org/10.3762/bjnano.6.36) for context on dynamic force microscopy simulation.
- [Measurement of Radial Elasticity and Original Height of DNA Duplex Using Tapping-Mode Atomic Force Microscopy, equations 1–2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6523151/) for the driven oscillator and DMT force form.
- [Source and contributions](PROVENANCE.md) records the Challenge 3.1 origin of the scan reversal estimator. There is no dependency on the SmartAFM service.

**Team Eureka** · Kirubaharan Natarajan, Ragul Seetharaman, Swathiga Devi and Adithya Harish.

## Independent inputs for judges

Run `python verify.py` to generate a different 96-pixel surface from scratch. No archived signals are read. The profile has two Gaussian features with amplitudes 0.8 and 0.35 nm, a reduced modulus of 0.7 GPa and a 2.4 GPa patch at indices 45 through 63. We use scans at 1 and 4 nN to predict the scanner signal at 2 nN by linear interpolation in (load + 0.3 nN)^(2/3). The script generates the 2 nN scan only after prediction. This tests internal consistency within a single simulator.

| Cycles/pixel | Adhesion | Predicted 2 nN scan RMSE (nm) | 1 nN height RMSE (nm) | Estimated height RMSE (nm) |
| --- | --- | ---: | ---: | ---: |
| 16 | 0.3 nN | 0.000948 | 0.137105 | 0.032423 |
| 2 | 0.3 nN | 0.002180 | 0.218706 | 0.182293 |
| 16 | 1.2 nN on patch, 0.3 elsewhere | 0.001798 | 0.094502 | 0.062721 |

The solver never sees the true height as a feedback signal. The evaluator uses it to compute the final two error columns. Even an excellent prediction of a third scan can hide common tracking error across loads. This motivates checking reversal lag and repeating scans at longer dwell before interpreting apparent height.

The 11 tests include independently computed static equilibria across 12 seeded combinations of radius, load, stiffness, adhesion and height. They also test vertical translation in both modes, actuator response at three bandwidths, free resonance and time-step sensitivity. These are team-defined checks. No hidden grading criteria or hardware calibration are assumed.

**Contribution.** We combine a local instrument model with controlled load variation and a separate test for misleading agreement between scans. Existing work includes [dynamic AFM simulation](https://doi.org/10.3762/bjnano.6.36) and [deformation-induced topographic bias](https://doi.org/10.1039/D4SM01084A). The force law and controller are established methods. The 3.1 functions are used only for reversal diagnostics.
