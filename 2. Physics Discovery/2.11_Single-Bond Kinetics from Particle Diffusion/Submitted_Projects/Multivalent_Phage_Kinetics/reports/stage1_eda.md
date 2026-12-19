# Stage 1 — Data validation, preprocessing and quality control

Reproduce: `python scripts/run_stage1.py` (≈40 s). Outputs are in `results/stage1/` and `figures/stage1/`.

## Dataset inventory

| split | movies | tracks | positions | median track length | median frac. steps after a gap | median frac. tracks right-censored |
|---|---|---|---|---|---|---|
| examples_bonds | 3 | 1 412 | 1.11 M | 390 | 3.4 % | 25 % |
| examples_kinetics | 3 | 1 987 | 1.09 M | 281 | 3.5 % | 21 % |
| data | 75 | 37 532 | 28.0 M | 430 | 2.5 % | 23 % |
| test | 75 | 39 750 | 28.2 M | 398 | 2.7 % | 23 % |

* 15 conditions, 5 movies each in `data/` (7 for C06, C09 and C12, which also have example movies). Frame interval is 0.2 s for C10, 5 s for C11 and 1 s for the rest. All movies last 3600 s.
* The test split has the same frame-interval mix as `data/`: 65 movies at 1 s, 5 at 0.2 s and 5 at 5 s. This suggests the same 15 conditions × 5 movies. **The test split does not give N, particle type or noise level**, so N (6 or 18) will have to be inferred from the motion for test movies. The previous pipeline silently set N = 6.
* **All three bond-labelled movies are 9NA/P22 with N = 6, dt = 1 s and standard noise** (C09, C12, C06). Comparisons involving N = 18, high noise or dt ≠ 1 s therefore cannot be validated against frame-level truth. They have to rely on unlabelled data and on the simulator (Stage 8).

## Validation checks (`results/stage1/checks.txt`) — all 12 pass

The basic integrity checks all pass:
* metadata dt equals condition dt, and n_frames · dt equals movie_s;
* the n_tracks column matches the number of tracks in each file;
* no duplicate (track, frame) pairs, no non-positive Δt and no missing coordinates;
* t_s = frame · dt exactly, so every step's Δt equals Δframe · dt;
* labelled bond numbers are always between 1 and N.

Two further checks test the physics of the labels:

* **Jumps of two or more bonds within a single frame do occur:** 974 in 1.1 M gap-free steps. A rough Poisson calculation for a continuous-time chain sampled every Δt predicts about 953. So the labels are snapshots of a continuous-time process, and the HMM must use P = exp(QΔt), which allows |Δk| > 1 per frame, not a "±1 per frame" rule.
* **Tracks that end before the movie end always end at k = 1 or k = 2, never at k ≥ 3.** None of the k = 2 endings is followed by a new track nearby (0 of 44 within 10 frames and 2 µm). The k = 2 endings are about 6 % of early endings, close to the expected rate of two bond losses within one 1 s frame (≈ kloss × occupancy(k=2)/occupancy(k=1) ≈ 5 %). **So early track endings are genuine detachments, and there is no sign of tracking loss or track fragmentation.** Tracks whose last observation is within 3 frames of the movie end are treated as right-censored. A missing final frame happens about 3 % of the time, and that is the only way a k ≥ 3 particle appears to end "early".

## Preprocessing decisions (implemented in `phagekin/io.py`)

* Each movie is sorted by (track_id, frame) with a stable sort. Coordinates are converted from float32 to float64 before differencing.
* dx, dy, Δt, Δframe and dr² are computed only within a track. The first row of each track gets NaN.
* The real Δt is kept. Gaps of up to 6 missing frames occur (median 2.5 % of steps), and they are not folded onto the nominal frame interval.
* Coordinates are never clipped. Positions range from about −90 to +195 µm around the nominal 100 µm field, and 14–26 % of positions per condition lie outside it, because particles wander freely. The field size is a nominal value, not a hard boundary.

## Observations relevant to later stages

1. **Localisation noise is small relative to motion at dt ≥ 1 s.** The model-free covariance estimator gives σ²_eff ≈ 2–10 × 10⁻⁴ µm² (σ ≈ 0.015–0.03 µm) for standard noise and ≈ 3 × 10⁻³ µm² (σ ≈ 0.05 µm) for the high-noise condition C05. For comparison, 4D_kΔt ≈ 0.3 µm² at k = 6, Δt = 1 s. The previous pipeline used a fixed σ_loc = 0.14 µm, which is about 5–10× too large for most movies. These per-movie CVE values are noisy, and some are negative, because the bond-state mixture and wobble contaminate them. Stage 2 will estimate the floor from state-conditioned multi-lag MSD intercepts instead.
2. **Separating states is limited by the intrinsic scatter of each displacement, not by localisation noise.** In 2-D, dr² for a fixed state is exponentially distributed (coefficient of variation 1), while neighbouring states differ in mean by a factor k/(k−1), which is only 1.2 for k = 5 versus k = 6. Telling them apart takes about 20–40 frames, while the per-frame transition probability is about 0.05–0.1. This is the main reason exact bond accuracy will saturate. The one-step distributions in `s1_labelled_states.png` overlap strongly between neighbouring k.
3. **A naive one-lag check suggests the 1/k mobility law holds only approximately.** k · ⟨dr²⟩/(4Δt) rises from about 0.45 to 0.55 µm²/s between k = 1 and k = 6, and it saturates rather than growing linearly. A pure additive noise floor C would make this quantity rise linearly in k (as kC), so noise alone does not explain the shape. Stage 2 has to tell apart:
   * a mobility floor D₀;
   * α ≠ 1;
   * labels that change within a lag;
   * movie-to-movie variation in D_anchor. The same condition differs between movies: C09 is 0.45 here but 0.67 in SAUJ7P.
4. **The first observed state is k = 1 for 95–99.5 % of tracks.** The remainder (k = 2) fits a particle binding within its first frame: P ≈ kon(N−1)Δt ≈ 0.08 for C09. So the prior on the first state should strongly favour k = 1 without forcing it, and it should depend on kon·N·Δt.
5. **Arrival rates decline visibly over the movie in C01, C02, C08 and C13**, and are roughly flat elsewhere (`s1_arrivals_by_condition.png`). This is a first model-free hint of LPS depletion, to be quantified in Stage 6.
6. **Observed track counts are not proportional to label_fraction across movies.** Movies with a label fraction of 0.03 still have about 190 tracks, which suggests label_fraction was chosen per movie to keep track counts in a target range. Within a movie, label_fraction is a random thinning, so n_tracks / label_fraction estimates the total number of particles. Between movies, track counts reflect unknown kon and LPS levels and must not be compared naively.
7. **Right-censoring is heavy where binding is long-lived:** 82 % of tracks in C12 and 94 % in C08 last until the movie ends. For these conditions, track lifetimes alone cannot identify kloss. The kinetic estimates must come from the observed internal transitions.

## Possible failure modes noted

* The test movies have no condition labels, so N must be inferred. Getting N wrong (6 versus 18) would distort the bond calls and kon for that movie.
* The CVE noise estimate is biased by state switches and any confined wobble. Treat it as a diagnostic only.
* Because labelled truth exists only for N = 6, dt = 1 s and standard noise, any claimed validation outside that regime must rely on simulation.

## Verdict

**Stage 1 passes.** The data are internally consistent, no rows are dropped, and displacements respect track boundaries and real Δt. Two label properties are now established quantitatively and will shape the HMM:
* labels behave as a continuous-time chain sampled every Δt;
* early track endings are detachments, not tracking losses.
