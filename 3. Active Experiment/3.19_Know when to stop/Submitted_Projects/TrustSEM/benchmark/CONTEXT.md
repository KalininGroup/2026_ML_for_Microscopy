# CONTEXT — challenge 3.19 "Know when to stop" (written by the coordinator; do not edit it)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers and statuses are unchanged.

**Goal:** given a 1024×1024 SEM crop, return the **carbide area fraction** (0–1), a risk and `accept`. You can request more views (`bse_high`, `se_low`, `se_high`); they cost dwell×pixels (high ≈25× low). Error in percentage points (pp), lower is better. 12 regions, 3 specimens (`AsCast`, `Q980_0h_WC`, `Q980_9h_AC`).
## Contract (copy `benchmark/candidates/PLANTILLA.py` and change what is necessary)
```python
class Metodo:
    def fit(self, entrenamiento): ...   # .regions (dicts roi/specimen), .image(roi, vista)->uint8 1024², .label(roi)->bool, .especimenes(), .pliegues_internos()
    def decidir(self, replay): ...      # replay.request("bse_low").image -> uint8; devuelve {"fraction": float, "accept": bool, "risk": float}
```
Environment: `.venvs/sem319/bin/python` (numpy, scipy, scikit-learn; `from reliable_sem.core import normalize, otsu, ThresholdModel`). No scikit-image or PyTorch. **Do not read `harness.py`, `core.py` or other people's candidates** unless something fails.
## Testing (internal mode only; the bench counts your runs, maximum 5)
`benchmark/sandbox.sh <nombre> banco borradores/<nombre>/candidato_<nombre>.py` (closed box; without `banco` it runs your free script, without masks)
Compare your `MAE(todas)` with the controls it prints. Short session: maximum ~8 turns, command outputs ≤30 lines.
## Controls (internal MAE): training mean 15.36 · always low 15.67 · always high 14.41 · random 14.43
## Lessons in force (measured; do not repeat them)
1. Thresholds (Otsu and similar) do not beat the mean; **the training mean is hard to beat**: the error is dominated by the difference in real fraction between specimens (≈45 %, 32 %, 22 %).
2. **No risk signal based on stability/disagreement of thresholds works** (Spearman ≈ 0). Do not build ridge risk models on those features.
3. What helped most: pixel classifier (random forest) on multiscale features **rank-normalized within each image**: 14.00 ± 0.07 pp with `bse_low`; with `bse_high` 13.20 pp (within-specimen correlation 0.60 vs ~0.2).
4. **More data from other conditions made it worse** (14.53–15.01). Blending with the mean does not help that random forest either (14.66).
5. The SE view is a poor estimator (23–31 pp with thresholds). The ambiguity of the random forest weakly predicts when `bse_high` helps (exploratory, Spearman +0.30).
6. **Gates tested and refuted:** threshold stability, threshold disagreement, ridge risk models and ambiguity of the random forest (R3: 13.44 pp at 16× the cost, the same as chance at the same cost, 13.51 ± 0.21). Do not repeat gates of that kind.
## Deliverable (in `borradores/<nombre>/`)
`candidato_<nombre>.py` and `NOTA.md` of **maximum 10 lines**: idea · command and own result · exact no. of bench runs · one lesson · one failure · verified/inferred/unknown.

## Update 2026-12-16 (preregistered, do not retry)
- IoU B: within-specimen 0.69 (error 7.2 pp) vs cross-specimen 0.59 (14.0 pp) -> the problem is transferring between specimens.
- SE+BSE as features: 14.81 pp (refuted). EM prevalence correction: 17.46 pp (refuted).
- MiMo's unsupervised method (GMM per image, B chooses the cluster): 12.01 pp (seeds 12.02-12.22); AsCast 19.4, it follows the regions poorly. Secondary in the held-out evaluation.
- HELD-OUT EVALUATION already run (do not repeat it or tune anything with it): B 11.82; B high 11.13; unsupervised 12.01; constant 14.26. See HELD-OUT-RESULTS.md.
- Abstention by random-forest risk (PROTOCOL-RISK.md): bse_low 12.37 vs chance 13.96 (p 0.23); bse_high 8.16 vs 13.20, but
  permuting within each specimen 9.20 (p 0.25). Do not repeat that signal. Current workflow: WORKFLOW.md.
- B predicts almost a fixed number per specimen (spread 0.2). Without rank normalization (N1): spread 1.14 but 19.06.
  Summary of everything by challenge requirement: FINDINGS.md.
- Round 3 (detail in TREE.md): adding rank-free features ALONGSIDE the rank ones looks promising (12.5-14.0; the prediction follows
  each image better, but AsCast gets worse). No new doubt signal worked.
- Union of both (PROTOCOL-UNION.md): 12.74, AsCast 19.8; it is not adopted. Its ambiguity passes P5 in 4 seeds (observation
  without a written protocol (preregistration): it still has to be confirmed with new images).
- The doubt of the union is NOT confirmed on new images (p 0.22; PROTOCOL-CONFIRMATION.md).
- Warning: in bse_low the carbides are DARKER than the matrix in the 12 regions; there is no polarity inversion in AsCast.
