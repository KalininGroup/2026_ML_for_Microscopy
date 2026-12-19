# Brief: Challenge 3.5, Chemical Interaction Mapping of Surfaces with AFM

You are taking on challenge 3.5 of the 2026 ML for Microscopy hackathon (challenge authors: Eric Altman and Yunus Dogan, Yale). This brief gives you the task, what has already been checked about the simulator and the data, the rules that keep the result honest, and what to deliver.

Statements marked **verified** were checked on 2026-12-16 against TipVoxel v1.1.0 (commit `7e78275`) and the Zenodo file. Statements marked **derived** follow from the documented equations but were not measured. Everything else is a starting hypothesis for you to test.

## The task

From the challenge page:

> The challenge is to develop an imaging algorithm that reconstructs the quantitative tip-sample potential energy surface with as few measurements as possible and high statistical confidence. The algorithm should account for microscope dynamics and distinguish the different contributions to the interaction potential.
>
> Expected output: An imaging algorithm to reconstruct the tip-sample potential energy surface in the shortest possible time. The reconstruction should distinguish interactions at the tip apex from contributions of the bulk tip.

In practice: build an active-acquisition algorithm that drives a simulated FM-AFM/STM, choosing where to measure (x, y, z) and how long to dwell, and converts the readings into a potential energy U(x, y, z) in energy units, with uncertainty, split into a long-range part (bulk tip) and a short-range part (tip apex). Minimise total simulated acquisition time.

The organisers have published no scoring script, baseline or leaderboard. Human judges will assess the work, so part of the job is to define a defensible metric and show the accuracy-versus-time trade-off clearly.

## Resources

- Challenge page: https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/3.%20Active%20Experiment/3.5_Chemical%20Interaction%20Mapping%20of%20Surfaces%20with%20Atomic%20Force%20Microscopy
- Simulator: https://github.com/yunusedogan/TipVoxel (PolyForm Noncommercial 1.0.0). Read `README.md`, `docs/Python_API.md`, `docs/Probe_Dynamics.md`, `TipVoxel_API.py` and `probe_dynamics.py` before designing anything. The last two are short and are the ground truth for how the simulator behaves.
- Dataset: https://doi.org/10.5281/zenodo.25105350 (CC BY-NC 4.0), one file, `CoPc_Current_FrequencyShift_clean.h5`, 286,240,479 bytes, SHA256 `441277179fea0e882d7c50afa135e35f4babb768d755e1be87d7068359a32398`. It holds tunnelling current and frequency shift for cobalt phthalocyanine on Au(111).
- Force inversion: Sader and Jarvis, https://doi.org/10.1063/1.1667267. Oscillator and PLL equations: Wagner, https://arxiv.org/abs/1810.04237.

## How the simulator behaves (verified from the source)

`TipVoxel_API.Simulator` is a stateful, headless session. `reset(x, y, z)` places the probe at equilibrium. `measure(x, y, z, dwell_s)` advances the state and returns one end-of-dwell reading: `current_na`, `frequency_shift_hz` (the PLL drive shift, not the equilibrium value), `amplitude_pm`, `phase_error_rad`, and the commanded position. `hold(dwell_s)` repeats the last command. Positions are in Å, times in seconds.

- XY commands take effect instantly. Z follows first-order settling with τ_z = 15 ms.
- The cantilever is one driven mode with Q = 3000 and f0 = 28,520 Hz, tracked by a PI phase-locked loop (Kp = 8 Hz/rad, Ki = 300 Hz/(rad·s)). Q, τ_z and the gains are illustrative defaults set in the constructor.
- Current is the map value at the actual position, with no amplifier lag.
- Drift is a constant velocity set in the constructor, zero by default. The true drifted position appears only in the diagnostics.
- Cost is cumulative dwell (`elapsed_time_s`). There is no flyback or approach overhead. `reset()` costs nothing.
- Readings are noise-free. The dynamics path uses the clean volume, and the exported metadata says `noise_applied: false`.
- Commands, and drifted positions, outside the stored bounds raise an error.
- A `Simulator` instance is not thread-safe. Use one per worker process.

**Derived:** linearising the PLL equations around lock gives closed-loop poles near −40 ± 17i s⁻¹, a time constant of about 25 ms. Together with Z settling, an equilibrium-quality Δf reading needs roughly 100 to 150 ms after a move. At 100 ms per point the full 200 × 200 × 3001 grid would take about 139 days of simulated time. Confirm the settling behaviour with a step test before relying on these numbers.

Each reading exposes amplitude, phase error and drive shift, so the oscillator and PLL state can be recovered from it (the integral term is drive shift minus Kp × phase). That means there are two ways to account for dynamics: wait for settling, or model the transient and estimate the equilibrium Δf from short dwells. The second is where time can be saved.

## What the data looks like (verified)

- Array order is `[y, x, z]`, 200 × 200 × 3001, float32. X and Y span 0 to 19.9 Å at 0.1 Å spacing. Z spans 0 to 30 Å at 0.01 Å spacing. Z is relative to the closest measured plane, not an absolute tip-sample distance.
- Root attributes include `spring_constant` = 2080 N/m, `resonance_frequency` = 28520 Hz, `oscillation_amplitude` = 40 pm and `bias_voltage` = 1 mV. `Simulator.get_metadata()` does not expose the spring constant, so read it from the HDF5 root attributes. With it, the potential can be reported in eV.
- Δf ranges from −7.24 to +1.91 Hz. Its lateral mean is −4.1 Hz at z = 0, reaches a minimum of −4.77 Hz at z = 0.8 Å, and is −3.2 Hz at 2 Å, −1.27 Hz at 5 Å, −0.42 Hz at 10 Å and −0.08 Hz at 20 Å.
- The lateral standard deviation of Δf is 1.8 Hz at z = 0, 0.49 Hz at 2 Å, 0.18 Hz at 3 Å, 0.046 Hz at 5 Å and 0.011 Hz at 10 Å.
- At z = 30 Å, Δf equals −0.01 Hz at every (x, y). The upper range has been processed to a common value, so do not read physics into the shape of the tail near 30 Å.
- Current is nonzero only below z ≈ 3 Å and is exactly zero from 3 Å up. Its maximum is 0.098 nA.
- The file carries empirical noise profiles in `/Noise/<channel>/zMeasured` and `sigmaMeasured` (38 points each). Δf noise is 0.035 to 0.048 Hz. Current noise is 1 × 10⁻⁴ to 5 × 10⁻⁴ nA.

Two things follow. Above about 5 Å the lateral variation of Δf is at or below the noise of a single reading, so the signal there is essentially one curve shared by the whole image, and the lateral sampling budget belongs below about 5 Å. And the long-range background is large (−1.27 Hz at 5 Å), so separating it from the short-range part matters for the answer.

## Rules that keep the result honest

The simulator makes several shortcuts available that a real microscope does not. A result that uses them answers a different question, so enforce these in code, in a thin measurement layer that the acquisition algorithm must go through.

1. Call `reset()` once per acquisition run, at a declared start position. Because it is free and returns equilibrium values, repeated resets amount to reading the answer at no cost.
2. The acquisition and reconstruction code may see only what `measure()` and `hold()` return, plus scalar instrument attributes (spring constant, f0, amplitude, bias, bounds). `CleanDataReader`, `get_diagnostics()`, `get_diagnostic_history()` and direct reads of the HDF5 volumes are for evaluation only.
3. Add measurement noise. "High statistical confidence" means nothing on noise-free readings. Draw Gaussian noise from the file's σ(z) profiles, the way TipVoxel's Point Query does (S = S_clean + m·σ(z)·ξ, σ interpolated in z with PCHIP). TipVoxel defines no relation between dwell and noise, so state yours. The simplest defensible choice is one independent draw per end-of-dwell reading, so averaging costs repeated readings. Report results at m = 0 and m = 1. If the algorithm uses amplitude or phase, give those channels a stated noise level too, otherwise inverting the dynamics is unrealistically exact.
4. Do not modify the simulator. Pin its commit and record it. A faster surrogate is fine for development if you validate it against the real simulator, but every reported number must come from `TipVoxel_API.Simulator`.
5. Report cost as total simulated seconds and number of measurements, including every calibration, scouting and drift-check reading.

## Physics starting points

- Convert Δf(z) to force and potential with the Sader-Jarvis inversion, which handles the finite amplitude. The small-amplitude relation Δf ≈ −(f0 / 2k)·dF/dz is a useful cross-check.
- The inversion integrates from z to infinity, but the data stops at 30 Å. A laterally uniform tail adds the same offset everywhere. State your tail assumption and show how sensitive U is to it.
- For the apex-versus-bulk split, the usual physical picture is that the bulk tip contributes long-range van der Waals and electrostatic forces that vary slowly and are nearly site-independent, while the apex contributes short-range forces that decay within a few Å and carry the lateral contrast. Two common routes are fitting a long-range model with an unknown z offset (for example sphere-plane van der Waals) and subtracting a reference curve taken over bare substrate. They give different answers. Pick one, justify it, and report how much the choice matters.
- Current responds instantly in XY and decays quickly with z, so it is a cheap scout for where the molecule is and a possible reference for drift. It is available only below about 3 Å.
- Test robustness with nonzero drift, since the algorithm cannot see the true position.

## Ground truth and evaluation

The dataset contains no force or potential maps, so there are two kinds of truth and you need both.

- **Dense reference on the real data.** Apply your inversion to the full clean Δf volume. Comparing the sparse reconstruction with this reference measures sampling efficiency. It says nothing about whether the inversion or the split is right.
- **Synthetic ground truth.** Build an HDF5 file in TipVoxel's format (see "HDF5 data format" in its README, plus the resonance and amplitude root attributes) from a known analytic potential with separate short-range and long-range terms. Compute Δf with the exact finite-amplitude FM-AFM expression, run the same simulator on it through `data_path`, and score the recovered U, short-range part and long-range part against the known ones.

Report error against simulated time as a curve, not a single point. Compare against at least two baselines at matched time: a settle-and-read raster, and uniform subsampling with interpolation. Check that the stated uncertainties are calibrated by repeating runs over noise seeds and measuring how often the truth falls inside the stated intervals.

## Deliverables

- A Python package under `src/` with the measurement layer, the inversion, the acquisition algorithm and the evaluation, plus scripts that reproduce every reported number from a clean checkout.
- Tests that cover the inversion on an analytic potential and the rule enforcement in the measurement layer.
- A `README.md` that states the method, the assumptions (noise model, tail, split, spring constant), the headline result (time to reach a stated accuracy, against the baselines), and figures: error versus time, maps of total, short-range and long-range U at a few heights, uncertainty maps, and where the algorithm chose to measure.
- Small result files (metrics as JSON, figures as PNG) committed under `results/`. Scratch output goes in `runs/`, which is git-ignored.

## Environment and conventions

- The repository is `C:\Users\phatm\chemical-interaction-mapping-afm` on Windows 11, with Git Bash and PowerShell. If you are running somewhere else, use the repository root you were given.
- Keep the dataset and the TipVoxel clone outside the repository, in `C:\Users\phatm\chemical-interaction-mapping-afm-data`. Both are available upstream under noncommercial licences and the dataset is 286 MB, so do not commit either. `.gitignore` already excludes `*.h5`. Verify the SHA256 after download. Keep everything out of OneDrive.
- Only Python 3.14 is installed. TipVoxel recommends 3.9 to 3.13. Create `.venv` in the repository. h5py 3.16, NumPy 2.5.5 and SciPy 1.18.1 install on 3.14 and open the file (verified). Run TipVoxel's headless tests (`test_tipvoxel_api.py`, `test_probe_dynamics.py`) to confirm the simulator works on this Python.
- There is no GPU. The machine has 8 logical cores and 31 GB of RAM.
- `measure()` integrates an ODE whose derivative reads from a chunked, compressed HDF5 file. Time it first, because it sets how many simulated measurements you can afford. This has not been timed.
- Commit as you go with plain messages. Push only if a remote named `origin` already exists. Do not create repositories or change remotes.
- Stay within this brief. If you see a worthwhile extension, propose it in your report instead of building it.

## What to report back

Lead with the headline result and the baselines it beats. Then say which claims you verified by running something and which are inferred, what you tried that did not work, which of the starting hypotheses in this brief turned out wrong, and any questions that only the organisers can answer (for example the scoring criteria, or what they count as apex versus bulk). Work through to the end without checking in, and record every assumption you had to make in the README. Stop early only if you hit something that only the user can decide.
