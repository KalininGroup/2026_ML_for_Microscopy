# Can a larger model locate the deflector better?

The primary 63-instrument result uses the frozen correction in [the calibration package](../study/README.md). These are separate checks.

1. **Development cross-validation.** On eight overlapping training splits of the original 32 instruments, a joint Gaussian process fit the camera discrepancy better but increased mean axial error from 0.291 to 0.297 mm and its 95th percentile from 0.578 to 0.676 mm. Improving an image residual can leave a physical parameter worse. [Summary](cross-fit.csv) · [Paired comparisons](cross-fit-paired.csv) · [Decision](cross-fit-decision.json)
2. **Reduced simulation.** A separate four-view model with an uncertain upstream calibration tested 32, 256 and 2,048 training instances. A neural estimator improved from 1.660 to 1.572 mm in the nominal law. Ridge at 256 reached 1.566 mm. The shifted case favored the prior center. The sensitivity screen withheld every estimate in both 128-column panels. These results cannot be pooled with the full 102-image practice score. [Source](train_eval.py) · [Outcomes](summary.csv) · [Contrasts](contrasts.csv) · [Compute](run-cost.json) · [Decision](decision.json)

The reduced model uses PyTorch and the public optical convention acknowledged in the [source notes](../study/ATTRIBUTION.md). No new training is needed to review the tables.
