# Cascade Hunters · original public replay

## Run offline

Use a POSIX host with Python 3.12 and the packages listed in requirements.txt already available. Tested with Python 3.12.3 on Linux. No organizer installation, model weights, network, GPU or previous run directory required. Use a fresh absolute output path. Keep Python assertions enabled.

```sh
python3 -B /absolute/package/replay.py /absolute/data /absolute/experiment /absolute/new-output
python3 -B /absolute/package/tests.py --outputs /absolute/new-output
```

The first command runs fixed, full and real serially. Append `--mode fixed`, `--mode full` or `--mode real` to run a single stage directly into a new directory. Append `--reverse` to reverse the public stream. Run tests.py without arguments for data-free checks. Any rejected input or disagreement returns nonzero. Discard partial outputs after a failure.

## Required local files

- Original omniscale-ai/cascade-hunters release, [dataset](https://huggingface.co/datasets/omniscale-ai/cascade-hunters). Historical recovery suggests revision ef23a5e19f3c90fa8114f0d4e3abea8d5b35e693. The file hashes in original.json are authoritative. Only theory/ipt/index.csv and its 86 NPZs, pseudo/dev/answers.csv and the 60 original pseudo/dev/pe_XXXX folders with didv.npy, gate.npy, bias.npy and meta.json are used. Missing, changed, additional or replacement case folders fail the run. The current channel is unused. No test split is read. The data are separate from this code.
- Published experimental NPZs under the second argument. Use wong2020/fig1c_low_res.npz, choi2021natphys/fig4a.npz and oh2021/fig1c.npz, or their flat local aliases fig1c_low_res.npz, choi2021natphys_fig4a.npz and oh2021_fig1c.npz. File hashes are in real.py. The abbreviated metadata in sources.json retains the original panel units, calibration endpoints, provenance and conversion details.
- The [starter](https://github.com/omniscale-ai/cascade-hunters/tree/590e1a4dbb32523e632840b6a2b1b51ee5efaaa3) scorer is vendored unchanged under its MIT license. Numeric arrays are loaded with pickle disabled.

## Public outputs

Each mode writes predictions.csv (id, theta in degrees, dimensionless dielectric constant eps and dimensionless tunnelling ratio w0w1), diagnostics.json (all 86 coarse costs, eight refined fits and the selected name), metrics.json (organizer metrics plus case-level decisions) and cost.json. The latter records elapsed seconds, CPU seconds and largest single-process peak memory in KiB. Timing includes loading and evaluation. Thread limits are one per numerical library.

The wrapper sends only numeric arrays to a fresh worker. No IDs, filenames, levels, profiles, current, calibration metadata or answers enter the spectral calculation. The worker uses only the IPT manifest. The wrapper associates each response with the request ID and closes predictions before opening metadata or answers. Every reported triple is checked against the indexed template and each index point against its archive.

Bias is in mV, gate in V and differential conductance in nS, stored bias by gate. The nominal conversion is gate / 9.5 V per filling. For one electron the numerical energy in meV equals bias in mV. Theory uses energy relative to the Fermi level and filling in electrons per moiré cell. The mirrored negative side reverses energy. Both methods remove per-column log gain and linear slope, search six paired broadening and orbital mixtures, penalize gate departures and refine eight candidates. Full fits bias offset and linear drift. Fixed repeats zero shifts at the same search budget. Loss values are ranking costs, without probability calibration.

The code accepts |Δθ| ≤ 0.021°, |Δε| ≤ 1.0001 and |Δw₀/w₁| < 0.000001 for a near hit. The organizer text rounds the first two tolerances to 0.02° and 1. Exact requires every difference below 0.000001. The official scalar averages the near-hit rates with weights 1, 2 and 3. The balanced 20/20/20 public roster allows an equivalent integer total out of 120. Exact counts are out of 60. No hidden or hosted score is estimated.

## Experimental outputs

real.json records the closest discrete grid point, three lowest fitting costs, fitted instrument parameters, selected column indices, gate correction, observed and predicted shapes, signed differences and grouped root mean square residuals. maps.png and failure.png show the same check points. To regenerate images from saved results alone, set MPLCONFIGDIR to a writable scratch directory and run figures.py with the real output directory.

Gate endpoints at ν = −4 and +4 come from the panel metadata. Wong uses nS, Choi uses pA lock-in output and Oh uses arbitrary signal units. Log gain and slope removal makes the compared shapes dimensionless. Bias offsets and broadening are in mV, drift in mV per filling and mixing is dimensionless. Each map uses 49 nearest distinct measured gate columns at target ν from −2.88 to 2.88 in steps of 0.12. Sixteen alternating outer columns with |ν| > 1 set the template, shift, mixture, width and quadratic gate correction. The other 33 evaluate the frozen fit on a 2 meV grid from −28 to +28. Rectangles enclose the 17 central target fillings and nine energies with |energy| ≤ 8 meV. Signed residual equals measured shape minus prediction.

historical.json contains only two saved residual statistics for each of 72 previously generated spectra from 24 known templates. It is read after fitting for descriptive context. These simulations do not establish an experimental threshold. All three measured panels have prior exposure. Their fit and check columns are disjoint but correlated. A mismatch may reflect model, calibration or instrument errors. Grid choices are neither independent physical labels nor continuous estimates.

## Credit

The IPT theory and public pseudo-experiments are CC BY 4.0, Cascade Hunters contributors, [tbg-ipt](https://github.com/omniscale-ai/tbg-ipt), Rai, Crippa et al., Phys. Rev. X 14, 031045 (2024), Călugăru et al., arXiv 2303.03429. Measured panels and derived plots use [Wong et al. 2020](https://doi.org/10.5281/zenodo.3653524), [Choi et al. 2021](https://doi.org/10.5281/zenodo.5173159) and [Oh et al. 2021](https://doi.org/10.5281/zenodo.5722484) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See sources.json for citations and source changes. The plots use aligned, transformed measurements on a subset of columns.
