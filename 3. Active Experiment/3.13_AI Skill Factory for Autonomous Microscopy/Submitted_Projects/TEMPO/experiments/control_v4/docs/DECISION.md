# Promotion record

| Skill | Decision | File |
|---|---|---|
| Eucentric height | **ADOPT** | candidates/height/E2/eucentric_height.py |
| C2 centering | **ADOPT** | candidates/aperture/median/center_c2_aperture.py |
| TEM autofocus | **ADOPT** | candidates/autofocus/adaptive/tem_autofocus.py |

**Height.** E2 removed two credited exceptions in locked regression and resolved the failing integrated case. It verifies large corrections that were susceptible to systematic calibration error and rejects unsupported estimates. The original unverified fast variant is unsuitable under the tested ±2% perturbation. A failed near focus. B was accurate but costly. C and D had less evidence across starting conditions. Do not remove verification solely to reduce average time.

**C2.** The median implementation meets the strict threshold on all 20 regression cases, with a maximum 0.001273 against the 0.01 limit. It reduced acquisition count by 40% and elapsed skill time by 1.77 seconds per case. Its mean error rose by 0.000175. That tradeoff is acceptable within the tested margin. Retain the baseline as a calibration reference. IRLS did not demonstrate a repeatable benefit over the simpler estimator.

**Focus.** The adaptive implementation used 13 or 14 frames and maintained a tighter worst-case margin in selection and regression. The fixed 9- and 11-frame plans failed repeatedly. The fixed 13-frame plan was faster but less accurate in selection. The revised 15-frame path gave strong short-screen results with no frame saving. Do not claim a universal improvement in mean error from the available comparison.

No new control was tuned on regression outcomes. The integrated bundle passed all four groups. Keep the two vision implementations exactly as supplied. A new detector or calibration should trigger a new lock and an independent set of state-sensitive comparisons.
