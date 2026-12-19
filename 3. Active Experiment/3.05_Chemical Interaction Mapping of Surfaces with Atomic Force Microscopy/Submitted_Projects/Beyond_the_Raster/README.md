# Beyond the Raster: What can 300 readings resolve?

[Microscopy Hackathon 3 · Challenge 3.5](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/3.%20Active%20Experiment/3.5_Chemical%20Interaction%20Mapping%20of%20Surfaces%20with%20Atomic%20Force%20Microscopy/3.5_README.md) · Chemical interaction mapping with atomic force microscopy

**[Replay the scan](https://uegn.github.io/chemical-interaction-mapping-afm/)** · [Watch 2 minutes](https://uegn.github.io/chemical-interaction-mapping-afm/overview.mp4) · [Read the two-page report](https://uegn.github.io/chemical-interaction-mapping-afm/summary.pdf) · [Reproduce](#reproduce)

**Can a scan pass a whole-map test and still get a local energy difference backwards?**

Yes. In 15 simulated seconds, a fixed scan of cobalt phthalocyanine (CoPc) on Au(111) passed our map test in **12/12** paired trials. Yet it placed the center *below* the surrounding ring in energy every time. The dense frequency-shift inversion puts it *above*.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/decision_dark.gif">
  <img src="results/decision.gif" alt="Energy contrast at 5, 10 and 15 seconds. The fixed and active estimates use the same budget. The dense center-minus-ring difference is +3.41 meV; at 15 seconds the fixed mean is −1.30 and the active mean is +2.34 meV.">
</picture>

Dots mark sampled sites at the closest height. The circles define the central disk and surrounding annulus. The two sparse maps show one noise run; their energy differences are means across 12 runs on this molecule. [See the final frame](results/decision.png).

**Site selection mattered early.** After [200 readings in 10 s](https://uegn.github.io/chemical-interaction-mapping-afm/?view=decision&seconds=10), the active scan recovered the sign in **10/12** runs, versus **0/12** for the same starting pattern continued without feedback. This was a secondary checkpoint. At the [15 s endpoint](https://uegn.github.io/chemical-interaction-mapping-afm/?view=decision&seconds=15), both regional designs scored **12/12** on the sign but **0/12** on the map. In [a separate repeat-scan test](#did-the-scan-need-live-feedback), reusing previously chosen sites also worked.

## What’s in the dataset?

The experiment pairs **constant-height frequency-modulation AFM (FM-AFM)** with **scanning tunneling microscopy (STM)** over the same molecule. The color at each pixel shows a signal, not surface relief. Follow one pixel through the height stack and you get two spectra.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/signals_dark.gif">
  <img src="results/signals.gif" alt="Constant-height frequency shift and tunneling current at increasing tip heights. Markers track the same site on the two maps and the corresponding frequency and current curves.">
</picture>

- **FM-AFM, left:** the shift in resonance frequency, Δf, in hertz. At the marked site, it starts at −1.98 Hz, reaches −6.19 Hz at 0.89 Å and then returns toward zero.
- **STM, middle:** tunneling current, *I*. At the same site it drops from 91 to 17 pA in the first ångström. We show current for context; it does not enter the energy estimate.
- **Right:** Δf(*z*) and *I*(*z*) come directly from the [same HDF5 file](https://doi.org/10.5281/zenodo.25105350), at *x* = *y* = 10 Å. They are not fitted curves.

Each channel has **200 × 200 pixels at 3,001 relative heights** from 0 to 30 Å. Zero means the closest recorded plane, not contact. The data are processed and interpolated, not 3,001 independent scans. [Pick another site](https://uegn.github.io/chemical-interaction-mapping-afm/?view=probe) · [Inspect a vertical section](https://uegn.github.io/chemical-interaction-mapping-afm/?view=cut) · [Explore the volume](https://uegn.github.io/chemical-interaction-mapping-afm/?view=volume)

### What does a spectrum tell us?

The top row comes from the file. The bottom row shows **normal force** *F*<sub>z</sub> and **tip–sample interaction potential** *U*, inferred from Δf(*z*) over the full 30 Å range. Negative force points toward the sample. The current is not a force measurement.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/spectra_dark.png">
  <img src="results/spectra.png" alt="Frequency shift and STM current from three pixels, with normal force and interaction energy inferred from frequency shift. The center and annulus pixels differ strongly in current and have similar energy curves.">
</picture>

**One pixel is not a region.** At the closest plane, the pixel at (10, 10) Å lies **12.85 meV below** the one at (12, 10) Å in the dense inversion. Averaging the central disk and annulus gives **3.41 meV above** instead. Neither comparison assigns an atom or a bond. [Compare the three sites](https://uegn.github.io/chemical-interaction-mapping-afm/?view=spectra) · [Overlay sparse reconstructions and download the spectra](https://uegn.github.io/chemical-interaction-mapping-afm/?view=spectra&site=0)

## What must the scan do?

Neither signal measures energy directly. We need Δf over a range of heights to estimate the tip–sample potential *U(x, y, z)*. The challenge is to choose **where to measure and how long to wait**, while separating local interactions at the apex from the broader contribution of the tip.

We run the unmodified [TipVoxel simulator](https://github.com/yunusedogan/TipVoxel/tree/7e7827567af4ac62e67e88ad788c1be5f5c39daa) one reading at a time. The scanner never sees a complete image, the true probe position or the dense answer. We discard the free reset reading and count every dwell. The simulator charges no extra time for lateral travel or computation.

### 1. Wait for height changes, model the rest

The phase-locked loop (PLL) tracks the cantilever resonance. Immediately after a move, the drive frequency still reflects the previous site. In [three step tests](results/dynamics.png), the error took 110–130 ms to stay within 0.035 Hz. We allow **135 ms at the first site of each height** but only **35 ms between lateral sites**. The measured phase and drive frequency let us estimate the settled shift.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/packet_dark.gif">
  <img src="results/packet.gif" alt="The first five seconds of the fixed scan. The left view shows visited XY sites at the current height. The right view shows completed dwells at 15 different heights.">
</picture>

Three passes of 100 readings each cover 15 heights. Only **33 of the 300 readings** are at *z* = 0. For a whole map, we choose sites that reduce predicted uncertainty across each plane. A Gaussian process with a Matérn kernel estimates the missing frequency shifts near the surface. Farther away, we pool readings and let the lateral contrast decay.

### 2. Turn frequency shifts into energy

As in noncontact AFM (nc-AFM) force spectroscopy, we model the frequency shift as a response to the conservative tip–sample force over one oscillation. We use the finite-amplitude [Sader–Jarvis inversion](https://doi.org/10.1063/1.1667267) with the file’s spring constant (2,080 N/m), resonance (28,520 Hz) and amplitude (40 pm). We set Δf to zero beyond 30 Å. A laterally uniform tail shifts absolute energy but cancels in differences at the same height. The stored current is zero from 3 Å onward; this is not evidence for an abrupt physical cutoff.

[Wang et al. (2024), Eq. 1](https://par.nsf.gov/servlets/purl/10543782#page=4) use the same energy kernel for CoPc on **silver**, not this **gold** sample. We tested a version of their interpolation and tail treatment on our sparse readings. It increased total error here. [Equation and units](https://uegn.github.io/chemical-interaction-mapping-afm/?view=physics) · [Matched interpolation tests](docs/robustness.md)

## How accurate is the map?

For CoPc we score against the same inversion applied to the dense experimental stack. This measures the cost of sparse sampling, **not** whether the inversion is physically exact.

Our [map test](protocol.json) requires total root-mean-square error (RMSE) ≤ **50 meV** across 0, 1, 2, 4 and 8 Å. For **contrast**, subtract each plane’s mean and require RMSE ≤ **12.5 meV** across 0, 1 and 2 Å, also beating a flat map (23.00 meV). These are pooled project targets, not an official rubric or per-pixel resolution.

| At 15 simulated seconds · 6 noise runs | Readings | Total RMSE (meV) | Contrast RMSE (meV) | Map passes |
|:--|--:|--:|--:|--:|
| Settled raster | 100 | 87.05 | 91.50 | 0/6 |
| Uniform sampling + interpolation | 300 | 56.79 | 62.02 | 0/6 |
| **Fixed heights and sites** | **300** | **13.64** | **12.433** | **6/6** |
| Adaptive allocation between heights | 300 | 13.64 | 12.436 | 6/6 |

**15 s was the first tested checkpoint that passed**, not a proven minimum. Neither baseline passed by 45 s, when the raster also reached 300 readings. The adaptive height policy stopped itself at 25 s and failed 6/6 times at that stop. We recommend the fixed budget for this map.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/cost_dark.png">
  <img src="results/cost.png" alt="Total and near-contrast errors versus simulated time and reading count for four methods; bars show one standard deviation over six runs.">
</picture>

On [24 fresh noise runs](results/replication.json), the fixed scan passed **24/24** at 15 s (exact 95% interval: 85.8–100%). It averaged 18.57 meV total and 12.404 meV contrast error. This tests repeatability on one volume, not transfer to another molecule.

## Does a good map get the local energy difference right?

At *z* = 0, subtract the mean energy in the **ring** (1 < radius ≤ 3 Å) from the mean in the **center** (radius ≤ 1 Å). These are geometric regions around (9.95, 9.95) Å, not assignments to particular atoms. The dense difference is **+3.406 meV**. A small region can have the wrong sign without contributing much to whole-map error.

We noticed this in the [original six scans](results/regions.json), then [fixed the comparison](decision_protocol.json) before drawing **12 new noise seeds**. All four designs kept the same heights, dwell sequence, reconstruction and budget. Only the XY sites changed.

### Which site should the tip visit next?

The **geometric** and **active** scans each reserve 72 of 300 readings for local comparisons. They share the first 100 readings. After that, the geometric scan follows a fixed pattern of concentric circles. The active scan uses measured drive and phase to update its estimate, then ranks candidates by how much they could reduce uncertainty in the center–annulus and center–corner differences.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/feedback_dark.gif">
  <img src="results/feedback.gif" alt="After 100 and 200 readings, the active controller selects four sites on the closest plane. An amber star marks each selection and the bars rank competing sites.">
</picture>

The star marks the next **planned** site. Four choices per near-surface plane are made together. No new signal enters until the next batch. We replayed all **576** feedback choices (48 per scan × 12 scans) using only the available history. Every choice matched the recorded command. [Step through the rankings](https://uegn.github.io/chemical-interaction-mapping-afm/?view=feedback) · [How the score works](docs/decision.md#what-changes-between-scans)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/timing_dark.png">
  <img src="results/timing.png" alt="Original scans: active matches the sign 10 out of 12 times at 10 seconds, and geometric zero. Separate 10-second repeats: live active 11, reused active sites 12 and geometric zero out of 12.">
</picture>

By **15 s**, feedback was unnecessary for the sign. In the original comparison, active gave the smallest mean absolute error in the difference: **1.07 meV**, versus 1.82 for geometric and 4.70 for fixed. Even the active estimate was biased low. [See all four designs and intervals](docs/decision.md#matched-15-second-comparison) · [Inspect individual runs](results/gaps.png)

### Did the scan need live feedback?

To separate **where the tip went** from **whether it needed to replan**, we ran 12 fresh, paired repeat scans per design. At 10 s, a geometric pattern matched the reference sign **0/12** times, live replanning **11/12**, and reusing a previous active trajectory **12/12**. No readings were copied. Each reused trajectory cost an earlier 15 s active scan to learn.

The paired difference in absolute error, live minus reused, was **−0.08 meV** (95% interval −0.46 to +0.30). We found no clear advantage to replanning on this same molecule. That does not establish equivalence or tell us how the schedule transfers to another specimen. [Inspect the repeat-scan control](docs/decision.md#can-a-repeat-scan-reuse-an-earlier-trajectory)

<details>
<summary><b>How sensitive is the sign to where we draw the circles?</b></summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/sensitivity_dark.png">
  <img src="results/sensitivity.png" alt="The contrast in frequency shift changes sign with height. The energy integral converges to +3.41 meV on the scoring grid and +2.48 meV on the stored grid.">
</picture>

The centered dense difference falls from **+3.41 to +2.48 meV** on the finer stored grid. The active sign counts at 10 and 15 s are unchanged. But moving the masks 0.5 Å left puts the reference near zero and the two grids disagree on its sign. Enlarging the annulus to 3.5 Å on the original grid reduces 15 s active agreement to **7/12**. These checks change the analysis, not the acquisition. [Move both masks](https://uegn.github.io/chemical-interaction-mapping-afm/?view=physics) · [Inspect the near-zero case](https://uegn.github.io/chemical-interaction-mapping-afm/?view=physics&offset=10)

</details>

### Could we reserve fewer readings and pass both tests?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/balance_dark.png">
  <img src="results/balance.png" alt="For 0, 18, 36, 54 and 72 reserved readings the sign was correct 1, 5, 12, 11 and 12 times out of 12; only the zero-reservation design passed the map test.">
</picture>

In a separate 60-scan follow-up, reserving 36 readings recovered the sign in 12/12 runs but raised mean contrast RMSE from 12.407 to 12.647 meV. No nonzero allocation passed both tests in the same run. The fixed scan did so once.

**The limit matters.** At 12.75 rather than 12.50 meV, the same scans with 36 reserved readings would pass both tests **12/12** instead of **0/12**. This is a post hoc sensitivity check. We kept the original score. [Change the limit in the follow-up chart](https://uegn.github.io/chemical-interaction-mapping-afm/?view=decision) · [All estimates and intervals](docs/decision.md)

<details>
<summary><b>Does waiting longer fix the sign?</b> Replay the original six fixed scans</summary>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/scan_dark.gif">
  <img src="results/scan.gif" alt="From 5 to 45 seconds, the fixed estimate gradually recovers the closest-plane center-minus-ring sign, reaching agreement in five of six runs.">
</picture>

At 15 s the fixed scan recovered the larger center-to-corners difference in 6/6 runs, but the center-to-ring ordering in 0/6. By 45 s the latter improved to 5/6. Its mean estimate was still only +0.75 meV. [Change the time, height or noise seed yourself](https://uegn.github.io/chemical-interaction-mapping-afm/?view=replay&seconds=45&z=0)

</details>

## Which part comes from the apex?

We subtract the mean energy in four corner regions at each height as a **bulk-tip proxy**. The **local residual** still includes any laterally varying interaction between the metal tip and molecule. It cannot by itself isolate the terminal atom or molecule. The center–annulus difference is unaffected by subtracting a common offset. [Which physical contributions survive subtraction?](docs/robustness.md#which-part-belongs-to-the-apex)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/fixed_dark.png">
  <img src="results/fixed.png" alt="At zero, one and two ångströms, compare the dense inversion, estimated total, corner background, local residual and 95 percent interval half-width for total energy.">
</picture>

On synthetic data we know both components. With a uniform background, the corner method gave **3.53 meV** apex RMSE. With an asymmetric molecule and structured background, a spatially varying model improved apex RMSE from **11.50 to 6.67 meV**. Assigning the broad metal–molecule interaction to the apex instead reversed the ranking on identical readings. [Compare the models](results/stress.png) · [How the controls work](docs/robustness.md)

### What the uncertainty leaves out

- **Noise.** We draw independent noise per reading using the file’s height profiles and assume 2 mrad phase noise. If shorter dwell instead raises noise, fixed passes **0/2** at 15 s. With the tested hidden drift it passes **2/2**. [Instrument sensitivity](docs/benchmark.md#noise-and-drift-sensitivity)
- **Coverage.** Nominal 95% intervals for total *U* covered **93.9–97.3%** of reference pixels on average by height in the replication. Full widths were 48–102 meV. They do not certify a 3.4 meV difference or the apex split. [Inspect uncertainty](https://uegn.github.io/chemical-interaction-mapping-afm/?view=replay&map=uncertainty)
- **Far field.** Replacing weak lateral variation above and including 5 Å by the plane mean changed near-surface energy contrast by **12.20 meV RMS**. A signal below the noise of one reading can still matter after integration. [Why the stopping rule failed](docs/benchmark.md#what-failed-and-why-it-matters)

## Reproduce

**No install:** [Interactive explorer](https://uegn.github.io/chemical-interaction-mapping-afm/) · [Download standalone HTML](https://raw.githubusercontent.com/uegn/chemical-interaction-mapping-afm/main/submission/CoPc_Explorer.html) · [Video transcript](submission/script.md). The preview includes 38 image pairs, full profiles at two locations, three-site spectroscopy and field statistics at all 3,001 heights. Load the original HDF5 locally for every site and height. No upload or Jupyter server is needed.

**Run the code:** [Environment, input hashes and all commands](docs/benchmark.md#reproduce) · [Jupyter notebook](CoPc_Explorer.ipynb) · [Primary results](results/metrics.json) · [Regional trials](results/decision.json) · [Repeat-scan control](results/reuse.json) · [Allocation sweep](results/balance.json) · [Spectra, rankings and grid checks](results/evidence.json)

```sh
# With the pinned environment installed, inspect saved results without external data.
python -m pytest -q
python run_robustness.py --show 15

# With the verified HDF5 and TipVoxel, acquire a map without a dense reference.
python scan.py --method fixed --seconds 15 --heights 0 1 2 4 8
python scan.py --method active --seed 2001 --seconds 15 --heights 0 1 2 4 8
```

**Sources and credit.** Challenge by Eric Altman and Yunus Dogan. Adapted data: [Dogan, Zahl, Altman & Schwarz (2026)](https://doi.org/10.5281/zenodo.25105350), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). [TipVoxel 1.1](https://github.com/yunusedogan/TipVoxel) is PolyForm Noncommercial. The original file and simulator are not bundled. OpenAI Codex assisted substantially with implementation, experiments, testing, figures and writing under participant direction. [Submission materials and disclosures](submission/checklist.md)
