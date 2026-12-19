# Phonon convergence and defocus for the Ti-only under-read

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · [Protocol](PROTOCOL.md), hashed before any render · [Thermal study](../physics-118/README.md)

The thermal study found that a Ti-only shift in SrTiO₃ reads 0.78 of its imposed size at 3.1 nm with thermal motion. Two questions were left open: whether 16 phonon configurations are enough, and whether the result survives a change of focus. Both were answered with new multislice renders on the GPU. Nothing in `physics-118` changed.

## Results

**The registered convergence rule is missed by a hair at two planes.** The rule asked for the gain to move by less than 0.01 from 16 to 32 configurations at all three valid planes.

| Configurations per block | 3.1 nm | 6.2 nm | 18.7 nm |
|---:|---:|---:|---:|
| 4 | 0.779 | 0.614 | 0.673 |
| 8 | 0.781 | 0.655 | 0.695 |
| 16 | 0.800 | 0.667 | 0.702 |
| 32 | 0.790 | 0.657 | 0.705 |
| Step 16 to 32 | 0.011 | 0.010 | 0.003 |

The steps are 0.0108, 0.0104 and 0.0033. Only 18.7 nm passes, so by the rule the gain is **not converged**. The values at 3.1 and 6.2 nm moved up to 16 and back down at 32, which is what scatter between seeds looks like. No 64-configuration run was made to rescue the rule, as the protocol said. The upper end of the 95% interval stays below 1 at every plane, so the under-read itself is not in doubt. Quote the gain at 3.1 nm as 0.78 to 0.80.

**Post hoc: the step is inside the scatter between seed blocks.** Added after the table was read, so it does not change the verdict. [posthoc.py](posthoc.py) pairs the 16 and 32 configuration gains block by block.

| Plane | Step by block | Mean step | 95% interval |
|---:|---|---:|---:|
| 3.1 nm | +0.005, −0.027, +0.002, −0.024 | −0.011 | −0.038 to +0.016 |
| 6.2 nm | −0.003, −0.034, −0.001, −0.003 | −0.010 | −0.036 to +0.015 |
| 18.7 nm | +0.013, −0.017, +0.012, +0.004 | +0.003 | −0.019 to +0.025 |

Each interval contains zero. The standard error of the 32-configuration gain is 0.010 at 3.1 and 6.2 nm, the size of the 0.01 tolerance, and 0.004 at 18.7 nm, the one plane that passed. At the two thin planes four blocks at 32 configurations cannot tell a step of 0.01 from none, so the rule was tighter than the design could resolve there. The standard error at 3.1 nm fell from 0.033 to 0.023, 0.015 and 0.010 as the configurations doubled from 4 to 32, close to a factor of 1/√2 each time. A run at 64 would be expected to bring it near 0.007, and more blocks would narrow it further. Neither was run.

**The under-read persists within 4 nm of focus and depends strongly on focus.** At 3.1 nm, with 8 configurations in 4 blocks:

| Defocus (nm) | Ti-only gain | 95% interval | Whole column |
|---:|---:|---:|---:|
| −8 | no readout | | |
| −4 | 0.581 | 0.483 to 0.680 | 1.028 |
| −2 | 0.714 | 0.636 to 0.792 | 1.008 |
| 0 | 0.781 | 0.709 to 0.853 | 1.002 |
| +2 | 0.833 | 0.764 to 0.902 | 0.999 |
| +4 | 0.888 | 0.821 to 0.954 | 0.997 |
| +8 | 1.185 | 1.122 to 1.247 | 1.018 |

A check at ±4 nm in abTEM 1.0.12 found the probe sharpest 4 nm below the entrance surface at +4 nm, so positive values move the crossover into or past the specimen, which is 3.1 nm thick here ([focus_check.json](focus_check.json)).

- From −4 to +4 nm the upper interval stays below 1, so the under-read persists there.
- The gain changes by 0.31 across that range, far above the 0.05 that the protocol called focus sensitive. A single gain cannot be quoted without the focus.
- At +8 nm the Ti-only shift is over-read, 1.18. The sign change lies somewhere between +4 and +8 nm and was not located.
- At −8 nm the readout failed at every site, so that setting gives no number.
- The whole column reads back within 3% wherever there is a readout.

## What this changes

The direction of the bias is the same at the five settings tested from −4 to +4 nm at 3.1 nm. Its size is not a constant: it runs from 0.58 to 0.89 over that range. The bias bound in the apps uses the zero-defocus calibration, so it applies only to images taken at that focus. Both apps now ask for the focus. At zero defocus they give the bound and say where it stops holding. Within ±4 nm they answer at 3.1 nm only, with the interval widened to 0.48 to 0.95 to cover the five settings above. With focus unknown they give none. That setting was added after these results were read.

## Limits

Simulation only, one material, one set of optics, noiseless and unfiltered images. The defocus series is at 3.1 nm only and at 8 configurations, where the gain is 0.02 below its 16-configuration value. Probe aberrations other than defocus were not varied.

## Reproduce

Offline, NumPy and SciPy, no abTEM or GPU:

```
python -E -B verify.py
```

It checks the protocol lock and the hashes of all 104 renders, reads the zero-defocus gate as recorded at render time, and rebuilds `results.json`. The gate itself is recomputed only by rendering again. `results.json` holds `NaN` where the −8 nm readout failed, so strict JSON readers reject it.

To render again, set `RT` to the Python of an abTEM 1.0.12 environment and `GPU118` to the folder that holds CuPy, then run `sh run_all.sh`. Finished renders are skipped.
