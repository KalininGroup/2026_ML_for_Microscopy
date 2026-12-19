# What changes when we reuse the same 300 readings?

**The far part of the frequency curve matters for total energy. A good total does not identify the apex contribution.** These are supplementary checks, not a retuned primary method. The [comparison plan](../robustness.json) and [estimators](../src/afm/robustness.py) were fixed in `c626013` after seeing the primary results and starting acquisition, but before scoring the structured runs.

## Inspect or reproduce

From the repository root, in the [project environment](../README.md#reproduce):

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py run_robustness.py --show 15   # saved results only; also accepts 30 or 45
& $py -m pytest -q tests/test_robustness.py
& $py run_robustness.py --workers 2 # requires the pinned CoPc file and TipVoxel
& $py run_robustness.py --replay    # score existing logs again, without acquiring
```

The [runner](../run_robustness.py) reuses fixed primary logs when available, acquires missing ones and records seven structured trials through the same [meter](../src/afm/measure.py) and unmodified TipVoxel. Use `--acquire-only` to defer scoring. Each surface has six noisy runs and one clean run. Each of the 21 trajectories supplies all five estimators with the **same** 300/600/900 readings at 15/30/45 s. These are nested prefixes, not independent experiments.

The [scores](../results/robustness.json) contain per-seed `trials` and `groups` by surface/noise. Within each checkpoint, `models` gives means and `paired_minus_cubic` subtracts within seed before averaging. ± denotes sample SD over noise seeds, not pixels. Passes use the [original total and near-contrast criteria](../protocol.json), not component errors.

## Interpolation on processed CoPc/Au(111)

Mean RMSE at 15 s, six noisy runs. Energy uses the dense inversion as reference. Frequency errors pool nine [withheld sites](../robustness.json) at 0.1 Å height steps. Every site is at least 0.636 Å laterally from every commanded point, including later packets. They come from the same processed volume, **not** independent experimental spectra.

| Reconstruction | Total (meV) | Near contrast (meV) | Δf, 0–3 Å (Hz) | Δf, 4.5–30 Å (Hz) |
|:--|--:|--:|--:|--:|
| Natural cubic | 13.64 | 12.43 | 0.23311 | 0.01643 |
| Modified Akima | 13.77 | 12.42 | 0.24027 | 0.01610 |
| Akima + power law | 150.86 | 14.93 | 0.24027 | 0.04620 |
| Cubic + varying far field | 17.65 | 17.30 | 0.23317 | 0.01939 |

The blend and Akima agree through 3 Å. The blend transitions linearly to an attractive power law by 9 Å, following [Wang et al., Fig. S3](https://doi.org/10.1021/acsnano.3c11219.s001). We fit the 4.5–30 Å knots by least squares in Hz, with exponents −4 to −0.5 in 0.025 steps. All methods use 15 heights, the [same inversion](../src/afm/physics.py) and a 30 Å cutoff. The energy kernel weights distant errors roughly in proportion to separation. Blend minus cubic was **+137.22 ± 5.80 meV total** and **+2.50 ± 0.18 meV contrast**. The clean blend still scored 151.17 meV total.

This tests our sparse adaptation, not the published experiment. [Wang et al., ACS Nano (2024), Eq. 1 and Fig. 5](https://par.nsf.gov/servlets/purl/10543782#page=4) used CoPc on **Ag(111)**, 14 measured heights through 9 Å, curves extended to 20 Å and separate dense checks. They subtracted corner **forces**; here corners define an **energy** reference.

## Which part belongs to the apex?

For a concrete physical example, [Zahl et al., AVS 2026, SS-MoA-14](https://www.avsconferences.org/AVS2026/Sessions/Schedule/89742)
distinguish four contributions for a **CO-terminated tip over CoPc on Ag(111)**.
We use that model to explain a limitation, not to assign a termination to
this Au(111) dataset or claim we reproduced their correction.

| Force contribution in that model | What subtracting a corner reference can do |
|:--|:--|
| F₁ · metal tip–substrate | Remove a part common to all sites; a lateral slope remains. |
| F₂ · CO–substrate | Remove the common part even though it acts on the termination. |
| F₃ · CO–molecule | Retain a local interaction relative to the corners, not an absolute value. |
| F₄ · metal tip–molecule | Retain spatial variation that can be mistaken for F₃. |

We operate on **energies**, not on four separately observed forces.
At each height the bulk proxy is the mean U in the corner pixels, where
both absolute coordinate offsets from (9.95, 9.95) Å are at least 7.5 Å.
The apex proxy is U minus that mean. It is a **corner-referenced residual**.
Adding any field to one component and subtracting it from the other leaves
the total unchanged. The center–annulus difference cancels a common offset,
but not a structured background. Without independent information about the
tip or substrate, the residual does not uniquely determine F₃.

### A controlled change of component definition

The [uniform synthetic](../src/afm/reference.py) has a constant lateral background. The [structured synthetic](../run_robustness.py) adds a tilted background and a broad, off-center attractive term to asymmetric local features. Both use a finite-amplitude forward calculation independent of the inversion. The broad term (−100 meV peak, 2.85 Å decay) represents possible metal–molecule coupling, motivated by the distinct force contributions in [AVS SS-MoA-14](https://www.avsconferences.org/AVS2026/Sessions/Schedule/89742), not a fit to gold.

Mean **apex / bulk** RMSE in meV, six noisy runs at 15 s:

| Background | Uniform | Structured | Same structured readings, broad term counted as apex |
|:--|--:|--:|--:|
| Corner mean | 3.53 / 11.88 | 11.50 / 33.28 | 21.13 / 25.45 |
| Affine fit to corners | 3.52 / 11.89 | 9.47 / 30.31 | 21.54 / 22.71 |
| Varying far field | 7.60 / 12.50 | 6.67 / 17.07 | 34.52 / 34.37 |

The affine fit changes only the split. The varying model also changes total energy: paid 4.5–16 Å readings fit a common fractional quadratic field (5% prior SD per mode, ±25% cap). It adjusts the pooled far maps and the contrast continued from 2.3 Å, then scales the corner background.

On structured truth, varying minus corner errors were **−4.83 ± 0.90 meV apex** and **−16.21 ± 5.50 meV bulk**. Assigning the broad term to the apex instead reverses the ranking without changing any signal or prediction. CoPc has no known component truth: `apex_change` and `bulk_change` are RMS differences from the cubic convention, not errors.
