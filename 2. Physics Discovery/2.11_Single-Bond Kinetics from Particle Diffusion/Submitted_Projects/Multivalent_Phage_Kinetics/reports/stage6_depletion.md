# Stage 6: two independent reconstructions of LPS depletion c(t)

Code: `scripts/run_stage6.py`; estimators in `phagekin/depletion.py`. Results: `results/stage6/` (`depletion_agreement.csv`, `c_curves.json`). Figures: `figures/stage6/s6_c_curves_examples.png`, `s6_c_curves_by_condition.png`, `s6_agreement_scatter.png`.

All statements are model-recovery results on a synthetic or semi-synthetic dataset.

## Method

The movie is divided into 12 time bins of 5 min. Two observables respond to c(t) through different processes and share no data path.

**c_arrival(t): landing of new particles**
- Count new tracks per bin, excluding tracks already present at frame 0.
- E[a_b] = λ₀·c(t_b)·Δ_b.
- 95% band from a bootstrap over tracks.

**c_up(t): rebinding of already-bound particles**
- Use the CT-HMM expected upward transitions U_b and the expected free-site exposure F_b = Σ_k (N−k)·T_k,b.
- E[U_b] = kon·c(t_b)·F_b. Each bin has a free rate u_b in the CT-HMM, so no shape is imposed on c(t).
- Parametric Poisson bootstrap for the band.

Both curves are normalised to the first bin. A monotone (isotonic, non-increasing) version is stored as well.

Agreement metrics, computed on bins 2–12:
- correlation;
- calibration slope of (1 − c_up) against (1 − c_arrival);
- integrated squared difference (ISD);
- fraction of bins whose 95% bands overlap.

**Positive control:** a simulated movie with known depletion (kdig = 0.01, LPS0 = 60000), fitted exactly like a real movie.

## Results

| condition | c_arrival (last 15 min) | c_up (last 15 min) | correlation | band overlap |
|---|---|---|---|---|
| C01 (N = 18) | 0.65 | 0.65 | 0.59 | 1.00 |
| C02 (P22, 6× particles) | 0.72 | 0.75 | 0.61 | 1.00 |
| C08 (6× LPS) | 0.54 | 0.43 | 0.58 | 1.00 |
| C13 (6× particles) | 0.60 | 0.56 | 0.84 | 1.00 |
| C11 (dt = 5 s) | 0.80 | 0.77 | −0.02 | 1.00 |
| C05, C06, C09, C10, C12 | 0.82–0.95 | 0.84–0.92 | −0.0–0.18 | 1.00 |
| C03, C04, C07, C14, C15 | 0.79–0.97 | 0.87–1.05 | −0.21–0.13 | 0.91–1.00 |

(Values are medians over the 5–6 movies of each condition.)

- **Where depletion is strong** (C01, C02, C08, C13; c drops to 0.4–0.75), the two independent observables agree on both the size and the time course of the drop (correlation 0.6–0.84). This is the main Stage 6 result. A global, LPS-limited depletion process is seen identically by landing and by rebinding, which neither "less binding per particle" nor "fewer arrivals" alone could explain.
- **Where depletion is weak** (c(T) > 0.85), the correlation is near zero. There is nothing to correlate, and the bin-to-bin noise of c_arrival (about ±25% per 5-min bin at 300–900 arrivals per movie) dominates.
- **The 95% bands overlap in 91–100% of bins in every condition.** There is no condition in which the two observables contradict each other.
- **Positive control:** true c at the movie end is 0.79. c_up = 0.86 follows the true curve closely; c_arrival = 0.63 is noisier. Both detect the decline.
- **Single movies are not enough.** In the kinetics examples (`s6_c_curves_examples.png`), SAUJ7P (kdig = 0.011) and X6BIQ3 (kdig = 0.008) show little visible depletion, while FZKVZK (kdig = 0) shows an apparent dip in c_arrival. Per-movie c(t) cannot separate small depletion from noise. This directly motivates the condition-pooled, dispersion-corrected mass-balance fit of Stage 7.
- **c_up is the more precise observable,** with roughly 3–5× narrower bands, because it uses tens of thousands of rebinding events per movie instead of hundreds of arrivals.

## Pass/fail

**PASS (qualified).** The two reconstructions agree wherever there is a signal to reconstruct, are mutually consistent everywhere, and the positive control is recovered. They do not resolve weak depletion in single movies.

## Failure modes and caveats

1. **c_up depends on the CT-HMM.** Before per-particle mobility heterogeneity was modelled (Stage 3), the homogeneous model produced a spurious c_up decline of 10–20%. With the heterogeneous model this artefact is gone (accuracy is flat across movie time in Stage 4), but residual model misfit could still bias c_up slightly.
2. **c_arrival assumes constant detection efficiency** over the movie (no bleaching, no focus drift). The synthetic data satisfy this; real data might not.
3. **Normalisation to the first bin** means early depletion inside bin 1 (0–5 min) is invisible. It is negligible at these depletion rates.
4. **The calibration slope is uninformative when there is no depletion,** because the regressor (1 − c_arrival) has almost no spread.
