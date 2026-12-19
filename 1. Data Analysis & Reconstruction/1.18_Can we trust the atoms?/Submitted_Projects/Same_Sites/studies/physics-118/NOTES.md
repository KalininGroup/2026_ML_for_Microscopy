# Running notes · 1.18 thermal study

Dated notes that correct or add to the locked files. The locked files are not edited.

## 16 December 2026, 14:06 · compute

Amendment 1 says the sequential time estimate no longer limits the design. That was too optimistic. One render uses about one core but reserves about 2.9 GB, and the machine has 15.3 GB. Twelve Stage 0 renders started at once and `null-118001-4` died at allocation. The provisional pilot was stopped at 14:04 to free memory, with the null and two `joint+10` blocks on disk. Its seed check never ran.

`launch118.ps1` now caps concurrency, skips finished outputs, and reports missing files and non-zero exits. It was not in the amendment lock.

## 16 December 2026, 14:06 · seed check still owed

The pre-registration requires one scene rendered twice with seed 118001 to give identical arrays. `check_sigmas.py` only compared the derived seed tuples. The array comparison runs on `null-118001-4` before any hypothesis scene is read.

## 16 December 2026, 14:06 · Smeaton, remaining pages

Read in full after Amendment 1. Smeaton et al. state that a ⟨100⟩ pseudocubic zone axis has no shared metal–oxygen columns with coherently displaced oxygen in tilted perovskites. This study differs: cubic SrTiO₃ down [001] with an imposed polar Ti shift, where the apical oxygen lies in the Ti column. They report 3.7 pm apparent La shift at 120 kV and 2.8 pm at 300 kV. A voltage arm is not in the matrix. Their Supporting Information was not available to me.

## 16 December 2026, 14:40 · GPU

Rohit asked for the GPU in place of CPU and approved the download. CuPy 14.2.0 for CUDA 13 and the NVIDIA runtime libraries were installed from pypi.org into `C:\Users\Rohit\mlm3-gpu`, outside the repo and outside the pinned runtime, about 1 GB in total. The pinned runtime and `requirements.lock.txt` are unchanged. GPU: NVIDIA GeForce RTX 5060 Laptop, 8 GB, driver 621.47.

`render118.py` gained an optional switch, `GPU118`, and is no longer the file hashed in Amendment 1. Physics settings are untouched. [gpu_check.py](gpu_check.py) and its [record](gpu_check.json):

- Static null and static Ti +10 pm at all eight thicknesses match the CPU renders within 5.5 × 10⁻⁷ absolute, 2.4 × 10⁻⁵ of the image maximum. Gate V0 allows 10⁻⁶.
- A static scene takes 4 s against 53 s. Four thermal configurations take 13.5 s against about 215 s.
- **Seed check.** The null scene rendered twice with seed 118001 agrees within 4.5 × 10⁻⁸. That is float32 rounding on the GPU, not bit identity. The mirrored pairs see the same configurations.

All thermal renders in `thermal/` are GPU renders. The eleven CPU renders started at 14:01 were stopped before writing any output.

## 16 December 2026, 14:34 · gate definitions fixed before any Ti-only or O-only thermal gain is read

Written while the full thermal set renders. No Ti-only or O-only thermal file has been opened.

- **V1, thermal part.** For each mirrored pair and block, take the mean of the two read displacements along the shift axis and subtract the same block's null reading. The pair passes at a thickness when the absolute block-mean of that difference is no larger than the null's block standard deviation along that axis.
- **V2a, contrast matching.** The archived analytic scene is `0.03 + Sr spot + 0.56 × Ti–O spot`. For each thickness the constants are replaced by values measured on the block-mean thermal null: background b = min/max, ratio r = (value at the Ti–O site − min)/(value at the Sr site − min). The scene becomes `b/(1−b) + Sr spot + r × Ti–O spot`, with the archived spot widths. It is shifted by ±10 pm and read through the same readout.
- **V2, a problem with my own wording.** I required the whole-column interval to cover 1. The paired standard error turned out near 0.002, so a gain of 1.011 fails that clause while sitting well inside the 0.05 tolerance. I saw those control values before noticing. The clause is not changed. Both clauses are reported for every thickness, and where only the interval clause fails the Ti-only numbers are shown and marked.
- **V3.** Reported as nested if a block's eight configuration seeds contain its four.
- **V4.** The 5×5 box draws different thermal displacements, so each difference is reported against 0.03 and against the combined block standard error.

## 16 December 2026, 15:22 · after the gates and rules were read

- **Convergence beyond 3.1 nm.** Gate V3 was registered at 3.1 nm only, and passes there (0.779 against 0.781). At the other seven thicknesses the eight-configuration gain is higher than the four-configuration gain by 0.02 to 0.04, always in the same direction. The 5×5 box is also higher by 0.01 to 0.04. So the thicker planes are not shown to be converged. A 16-configuration render of the null, Ti-only ±10 pm and whole-column pairs was started after seeing this. It is exploratory and changes no gate.
- **Sensitivity arm** (Abramov amplitudes; null, whole-column pair, Ti-only pair) started at the same time, as registered in Amendment 1.
- The V2 interval clause fails at 9.4, 12.5, 15.6 and 25.0 nm with gains between 0.992 and 1.011. Both versions of the valid set are reported, as noted at 14:34. The calibration file uses the registered one.

## 16 December 2026, 15:34 · convergence rule, written before the 16-configuration output was read

A thickness counts as converged in configurations if the Ti-only 10 pm gain at 16 per block differs from the gain at 8 per block by 0.02 or less. Planes that fail are marked uncalibrated in `calibration.json`, in addition to the registered gates. This rule is post hoc and exploratory. T3 is judged on the registered analysis.

`amendment-2.lock.json` hashes NOTES.md as it stood at 14:29. Everything below that time in this file was added later.

## 16 December 2026, 15:50 · convergence and sensitivity read

The 8-to-16 step is 0.020 or less at every thickness, so the convergence rule above is met. The four-configuration gains are 0.02 to 0.05 below the 16-configuration ones. `calibration.json` keeps the registered valid set (3.1, 6.2, 18.7 nm) and the registered four-configuration intervals, which contain the 16-configuration means at those planes. It adds a noise floor from the null's block spread, 1.9 to 3.0 pm.

## 16 December 2026, 16:05 · Abramov digits re-read

Re-read from page 945 of the supplied PDF, Table 2, 296 K, model I: Sr U = 0.00785(3), Ti U = 0.00556(8), O U11 = 0.00463(35), O U22 = 0.01205(13) Å². They match `amplitudes.sensitivity.json` (σ = 0.0886, 0.0746, 0.0680, 0.1098 Å). Ratios to the Jauch values are 1.36, 1.41, 1.39 and 1.29, consistent with Jauch and Reehuis's statement that Abramov's values are about 40% high. This is a second reading by the same reader from the same scan, plus that cross-check. Rohit has not checked the digits himself.
