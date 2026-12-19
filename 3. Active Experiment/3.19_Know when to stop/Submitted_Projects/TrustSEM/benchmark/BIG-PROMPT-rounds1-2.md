> **ROUND 2: first read `benchmark/LESSONS.md` (what was tried, what failed and your assignment). Do not repeat what already failed. Maximum 5 attempts: declare the exact number.**

# BIG PROMPT — Challenge 3.19 "Know when to stop" (kick-off with all the models)
> English translation (17 Dec 2026). The prompt was given to the AI assistants in Spanish; the original text remains in the git history.

> Same text for ALL the models. Each one also receives a **role** (section 7). Written by Claude Code on 2026-12-15. Run each model in its best version with **medium** effort.

## 1. Mission (read it in full)
Build a **candidate** that, for each SEM microscopy region of high-chromium cast iron, returns: (a) the **carbide area fraction** (0–1), (b) a **risk signal** and (c) a **decision** `accept` (accept the measurement) based on what was observed. It can request more views of the same region (`bse_high`, `se_low`, `se_high`), but each one has a cost (dwell × pixels).
**Goal of this phase:** a first baseline of our own, measured honestly. It is not the final solution.

## 2. Data and limits (verified)
12 regions · 3 specimens (`AsCast`, `Q980_0h_WC`, `Q980_9h_AC`) · 4 views per region (`bse_low`, `bse_high`, `se_low`, `se_high`) · `uint8` 1024×1024 images · labels = boolean masks (WEKA + expert correction, approximate). Error tolerance: **5 percentage points**.
Cost: `dwell_s × 1e6 × píxeles`; low = 0.3 or 0.5 µs, high = 10 µs (≈20–33× more expensive). It is a proxy, not real time or dose.

## 3. What is already known (do not repeat it, beat it)
Mean absolute error (pp), leave-one-specimen-out validation, Otsu method: training mean **14.26** · always low 15.67 · always high 14.41 · random 14.43 · the starter's quality gate 15.09. **The training mean beats everything image-based.**
Official aggregate diagnosis (Otsu): with the low BSE view only 3/12 regions fall within 5 pp; with the high one, 4/12; the SE view is much worse (22.9 and 30.8 pp mean error). Interpretation: the errors look like **systematic biases** of the segmentation, not just noise. Hypotheses to test, not results: the labels come from a multiscale pixel classifier (WEKA), so such a classifier, trained with the training specimens, may get closer than a global threshold; and the training mean suggests trying a **shrinkage** towards it.

## 4. Rules that are not negotiable
1. **Zero data leakage.** `fit()` only sees training regions; no parameter, threshold, polarity or acceptance gate is tuned with the held-out specimen. Freeze decisions before evaluating.
2. **Evaluation is done only with the common bench** `benchmark/harness.py` and **only in `--interno` mode** (it validates with training specimens). The held-out evaluation mode is run by Claude Code **only once, at the end**. Do not run it yourself.
3. Do not use anything outside the challenge data and `scikit-learn`, `scipy`, `numpy`, `scikit-image` (if present) and the standard library. No large neural networks, no downloads, no network.
4. Do not write outside `borradores/<tu_nombre>/`. Do not touch `AGENTS.md`, `CLAUDE.md`, `SPEC.md`, `notas/`, `paie/`, `.claude/`. Do not `git push`. Do not read `docs/` or `.env` or the team's private repo.
5. **Do not claim anything you have not executed.** Always separate *verified / inferred / unknown*. Rejecting almost everything to lower the error is cheating: report the **coverage** together with the error.
6. Statistical honesty: there are 3 specimens; do not talk about significance or guarantees; the views are correlated, do not average their uncertainties as if they were independent.

7. **Permissions in non-interactive mode:** everything that is not permitted is **rejected automatically** and the run may end. To read files use the read tool (not `cat`/`grep`). Permitted terminal commands: `PYTHONDONTWRITEBYTECODE=1 .venvs/sem319/bin/python benchmark/harness.py <tu candidato> --interno [--salida borradores/<nombre>]`, `py_compile`, `ls`, `wc`, `head`, `find` (without `-exec` or `-delete`) and `git status/diff/log`, `cat`/`tail` of project files, and `.venvs/sem319/bin/python benchmark/analyze_rows.py` (diagnosis across candidates; you can **not** run any other loose Python or heredocs). `mkdir -p borradores/<nombre>` is also permitted (the write tool also creates folders by itself). **Do not chain commands with `||`, `&&`, `;` and do not use `echo`: they are rejected and your run ends. To see the contents of a file (for example a `filas.csv`) use the read tool.** Do not try anything else.

## 4b. Project map (do NOT explore: everything is here)
- Project Python: `.venvs/sem319/bin/python` — it has numpy, scipy, scikit-learn 1.10, matplotlib, Pillow and `reliable_sem` already installed (`from reliable_sem.core import ThresholdModel, normalize, otsu, iou`). **There is no scikit-image and no PyTorch.** Do not look for packages or paths: `find`/`ls` in `site-packages` is not needed.
- Starter code (read-only): `repos/michack3-reliable-sem/src/reliable_sem/core.py` (Dataset, Replay, ThresholdModel, QualityGate) and `benchmark.py`.
- Test bench: `benchmark/harness.py`. Interface examples: `benchmark/candidates/PLANTILLA.py` and `ejemplo_otsu.py`. **Do not look at `claude_code.py`** (so that your candidate is independent).
- The data are handled by the bench; do not open the `.npy` files directly. Read files with the read tool, not with `cat`.

## 5. Candidate interface (see `benchmark/candidates/PLANTILLA.py`)
```python
class Metodo:
    def fit(self, entrenamiento): ...           # entrenamiento.regions / .image(roi, vista) / .label(roi) / .pliegues_internos()
    def decidir(self, replay) -> dict: ...      # replay.request("bse_low") -> .image (uint8); devuelve {"fraction": float, "accept": bool, "risk": float}
```
Import the starter with `from reliable_sem.core import ThresholdModel, normalize, otsu, iou` (it is already on the bench's PATH).

## 6. How to test (you can run it yourself; it is internal only)
```bash
.venvs/sem319/bin/python benchmark/harness.py borradores/<tu_nombre>/candidato_<tu_nombre>.py --interno
```
Compare your `MAE(todas)` with the `training_mean` and `always_high` that it prints. If you do not beat them, **say so**: a well-explained negative result is valid. Maximum **5 attempts** at refinement and declare how many you made (each extra attempt is a form of overfitting).

## 7. Roles (each model does one; do not copy the others)
| Model | Role and what to build |
| --- | --- |
| **Claude Code** (coordinator) | Integrates, runs the bench, audits leakage, freezes and runs the held-out evaluation only once. Builds candidate **E**: shrinkage towards the mean + acceptance gate. |
| **ChatGPT Astra `openai/gpt-6-astra`** (`openai/gpt-6.3-astra` also works) | Candidate **A "TrustSEM of the council"**: Otsu as estimator, risk = max(|f_Otsu − f_fitted threshold|, sensitivity to ±0.05 of the threshold); `accept` if risk ≤ 0.05 (hypothesis to be evaluated); otherwise, request `se_low` **only as a disagreement signal, not as an estimator**, and then `bse_high`. |
| **MiMo `xiaomi-token-plan-sgp/mimo-v2.6-pro`** | Candidate **B "pixel classifier"**: random forest or similar on multiscale features (Gaussians, gradient, Hessian) of `bse_low`, trained with pixels sampled from the training specimens; fraction = mean of the prediction; risk = uncertainty of the random forest. CPU, fast. |
| **NVIDIA `nvidia/nvidia/nemotron-3-ultra-550b-a55b`** (free, trial tier) | Candidate **D "supervised risk model"**: with *cross-fit* across the training specimens, learn to predict the **error of the fraction** (simple ridge regression) from features such as sensitivity to the threshold, Otsu/fitted-threshold disagreement, noise and contrast; `accept` if the predicted error ≤ τ set with training only; `se_low` only as a signal; then `bse_high`. Max. 40 requests/min: do not launch several at once. |
| **Claude Fable 5.2 `anthropic/claude-fable-5-2`** | **Phase 1 (now): candidate C**, the most principled one: a fraction estimator with shrinkage towards the training mean (weight chosen with cross-fit across training specimens) and a sequential policy with an explicit stopping rule. **Phase 2 (later, when A, B, D and E exist): scientific review** of the others (leakage, statistics, assumptions), in a second run with a different assignment. |

## 8. What to deliver (in `borradores/<tu_nombre>/`)
1. `candidato_<tu_nombre>.py` (complies with the interface and runs with the bench).
2. `NOTAS.md` (≤ 25 lines): idea, what you really tried, result of the **internal** bench vs `training_mean`/`always_high`, number of attempts, what failed, assumptions and limits, **verified / inferred / unknown**.
3. Nothing else. Do not present held-out results or figures that you have not executed.

## 9. Success criterion for this phase
A candidate is **promising** if, on the internal bench, it improves the MAE against `training_mean` and `always_high` **without** rejecting almost everything (reasonable coverage) and without spending much more than `always_low`. If none achieves it, the phase ends with an honest diagnosis of why.
