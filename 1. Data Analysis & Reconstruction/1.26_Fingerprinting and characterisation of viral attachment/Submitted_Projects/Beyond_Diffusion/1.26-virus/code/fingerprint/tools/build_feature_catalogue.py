"""Build the feature-definition catalogue CSV for the SPT fingerprint project.

Documentation / data-assembly only: reads the screening, reliability and
downsampling outputs and writes exactly one CSV. Nothing else is modified.

Usage:
    python -I build_feature_catalogue.py <output_csv_path>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CLEAN = Path(r"C:\PROJECT_ROOT\cleaned_data")
SCREEN = CLEAN / "feature_screen_all_5000_42"
RELY = CLEAN / "feature_corrections_reliability_v1"
DOWN = CLEAN / "feature_temporal_downsampling_v1"

STATES = ["immobile", "confined", "free", "directed"]
STAT_DEF = {
    "mean": ("arithmetic mean", "mean"),
    "median": ("50th percentile", "median"),
    "sd": ("sample standard deviation (ddof=1)", "standard deviation"),
    "iqr": ("75th minus 25th percentile (numpy linear interpolation)", "interquartile range"),
    "p90": ("90th percentile", "90th percentile"),
    "p95": ("95th percentile", "95th percentile"),
    "cv": ("sd/mean (ddof=1)", "coefficient of variation"),
    "min": ("minimum", "minimum"),
    "max": ("maximum", "maximum"),
}

NOTATION = ("r(f) = (x,y) position in um at frame f; dt = movie frame interval in s; "
            "T = (f_last - f_first)*dt; n = number of detected positions. ")

GAP_ADJ = ("Only frame-adjacent pairs (frame difference exactly 1) contribute; a step that would "
           "span a missing frame is dropped, never interpolated.")
GAP_LAG = ("A lag of k frames uses only position pairs whose actual frame difference is exactly k, "
           "so gaps are spanned without interpolation; missing frames only reduce the pair count per lag.")
GAP_GEOM = ("Computed from observed positions only. Chords between consecutive observations that span a "
            "gap are kept as straight lines (no interpolated points), so gaps shorten the measured path.")
GAP_SEG = ("Missing frames inside a DC-MSS segment stay inside that segment; time weights use "
           "(end_frame-start_frame)*dt, i.e. gaps are counted as occupied time.")
GAP_RUN = ("Run start/end times come from the supplied segment frame numbers, so internal missing "
           "frames count as part of the run; no re-segmentation is performed.")
GAP_WIN = ("Window membership is by observation time; inside a window only frame-adjacent pairs are "
           "used, so gaps reduce the pair count rather than being interpolated.")

DCMSS_UNIT_CAVEAT = ("Supplied DC-MSS D is kept in its original units; the screening unit diagnostic "
                     "indicates it is per frame rather than per second, so values are not directly "
                     "comparable across frame intervals.")
NOT_TESTED_DCMSS = "not tested (requires DC-MSS rerun)"
NOT_TESTED_DERIVED = "not tested (derived after the perturbation experiments)"

FIT_SUPPORT = (">=3 supported positive MSD lags (lag_frames <= floor(min(0.20 s, T/4)/dt), "
               ">=8 pairs, MSD > 0)")
ADJ_SUPPORT = ">=8 adjacent displacement pairs"
MOMENT_SUPPORT = ">=20 adjacent displacement pairs"
TRIPLET_SUPPORT = ">=8 consecutive adjacent step pairs with both steps nonzero"

REG = {}


def d(col, block, origin, defn, units, interp, support, gaps, degen, lim,
      dur=None, freq=None, dur_note="", freq_note=""):
    REG[col] = dict(block=block, origin=origin, definition=defn, units=units,
                    interpretation=interp, support_requirement=support,
                    missing_frame_treatment=gaps, degenerate_cases=degen,
                    limitations=lim, dur=dur, freq=freq,
                    dur_note=dur_note, freq_note=freq_note)


# ============================================================ F1 base (63)
d("D_app_lag1", "F1", "base_screening",
  "mean(|r(f+1)-r(f)|^2 over adjacent frame pairs) / (4*dt)",
  "um^2/s",
  "Apparent short-time 2D diffusion coefficient from one-frame displacements.",
  ADJ_SUPPORT, GAP_ADJ, "NaN if fewer than 8 adjacent pairs.",
  "No localization-error or drift correction, so it is biased upward by static/dynamic "
  "localization noise and downward by motion blur; the probed timescale is dt itself, so "
  "values from movies with different frame intervals are not strictly comparable.")

for s, (sdef, sname) in STAT_DEF.items():
    d(f"step_um_{s}", "F1", "base_screening",
      f"{sdef} of the set {{|r(f+1)-r(f)|}} over adjacent frame pairs",
      "dimensionless" if s == "cv" else "um",
      f"{sname.capitalize()} of the one-frame step length distribution.",
      ADJ_SUPPORT, GAP_ADJ,
      "NaN if fewer than 8 adjacent pairs." + (" NaN if the mean step is 0." if s == "cv" else ""),
      "Step-length statistics are a one-frame (dt-specific) view of mobility and are strongly "
      "mutually correlated; min/max are extreme order statistics that drift with the number of steps."
      if s in ("min", "max") else
      "The step-length family is highly redundant with D_app_lag1 and with the apparent_speed_* "
      "family (which is the same statistic divided by dt).")

for s, (sdef, sname) in STAT_DEF.items():
    d(f"apparent_speed_um_s_{s}", "F1", "base_screening",
      f"{sdef} of the set {{|r(f+1)-r(f)|/dt}} over adjacent frame pairs "
      f"(= step_um_{s}{'' if s == 'cv' else ' / dt'})",
      "dimensionless" if s == "cv" else "um/s",
      f"{sname.capitalize()} of the apparent instantaneous speed over one frame.",
      ADJ_SUPPORT, GAP_ADJ,
      "NaN if fewer than 8 adjacent pairs." + (" NaN if the mean step is 0." if s == "cv" else ""),
      "Exact 1/dt rescaling of step_um_" + s +
      (" (identical values: the cv is scale invariant)." if s == "cv" else ".") +
      " 'Speed' over one frame is not an instantaneous speed: it is dominated by diffusive "
      "displacement plus localization noise and diverges as dt decreases.")

d("step_skew", "F1", "base_screening",
  "bias-corrected Fisher-Pearson skewness (scipy.stats.skew, bias=False) of the adjacent one-frame "
  "step lengths",
  "dimensionless",
  "Asymmetry of the one-frame step-length distribution; large positive values indicate rare long jumps.",
  MOMENT_SUPPORT + " and nonzero step standard deviation", GAP_ADJ,
  "NaN if fewer than 20 adjacent pairs or if all steps are identical.",
  "Third moment: noisy for short trajectories and sensitive to single outlying steps.")

d("step_kurtosis_pearson", "F1", "base_screening",
  "bias-corrected Pearson kurtosis (scipy.stats.kurtosis, fisher=False, bias=False) of the adjacent "
  "one-frame step lengths; a Gaussian variable gives 3",
  "dimensionless",
  "Tail heaviness of the one-frame step-length distribution.",
  MOMENT_SUPPORT + " and nonzero step standard deviation", GAP_ADJ,
  "NaN if fewer than 20 adjacent pairs or if all steps are identical.",
  "Fourth moment: dominated by the few largest steps and very unstable under truncation and "
  "downsampling in the perturbation experiments.")

d("gaussianity_2d", "F1", "base_screening",
  "mean(r^4) / (2*mean(r^2)^2) - 1, where r = |r(f+1)-r(f)| over adjacent frame pairs "
  "(2D non-Gaussian parameter; 0 for an isotropic 2D Gaussian displacement distribution)",
  "dimensionless",
  "Deviation of one-frame displacements from a 2D Gaussian; >0 indicates heterogeneous or "
  "intermittent mobility.",
  MOMENT_SUPPORT, GAP_ADJ,
  "NaN if fewer than 20 adjacent pairs or if mean(r^2) = 0.",
  "Built from the 4th displacement moment, so it is very noisy for short tracks; it also mixes "
  "within-track mobility switching with localization noise.")

d("D_linear", "F1", "base_screening",
  "slope of the unweighted least-squares line MSD(tau) = a*tau + b fitted over the supported lags "
  "(tau = k*dt, k = 1..floor(min(0.20 s, T/4)/dt), >=8 pairs, MSD>0), divided by 4; NaN when the "
  "fitted slope is negative",
  "um^2/s",
  "Short-lag Brownian diffusion coefficient with a free intercept that absorbs localization error.",
  FIT_SUPPORT, GAP_LAG,
  "NaN if fewer than 3 supported lags, or if the fitted slope is negative.",
  "Overlapping MSD estimates are correlated so the unweighted fit is not optimal and has no valid "
  "p-value; a negative slope (sub-diffusive or noise-dominated tracks) silently removes the track.")

d("alpha", "F1", "base_screening",
  "slope of the unweighted least-squares fit of log(MSD(tau)) on log(tau) over the supported lags "
  "(no additive offset term)",
  "dimensionless",
  "Anomalous-diffusion exponent: 1 = Brownian, <1 sub-diffusive/confined, >1 super-diffusive.",
  FIT_SUPPORT, GAP_LAG,
  "NaN if fewer than 3 supported lags.",
  "Exploratory log-log fit, not the DC-MSS or Pinholt et al. 2021 fitting routine; over a horizon "
  "of only <=0.20 s it is strongly affected by localization noise (which flattens MSD and lowers "
  "alpha). Can be negative.")

d("D_alpha", "F1", "base_screening",
  "exp(intercept)/4 from the same log-log fit log(MSD) = alpha*log(tau) + intercept",
  "um^2/s^alpha",
  "Generalized transport coefficient of the fitted power law MSD = 4*D_alpha*tau^alpha.",
  FIT_SUPPORT, GAP_LAG,
  "NaN if fewer than 3 supported lags.",
  "Its physical unit depends on the fitted alpha of each individual trajectory, so values are not "
  "commensurable across trajectories and should not be compared or clustered directly.")

d("mean_fit_msd_um2", "F1", "base_screening",
  "arithmetic mean of the MSD values at the supported fitted lags",
  "um^2",
  "Average mean-squared displacement over the short-lag fitting window.",
  FIT_SUPPORT, GAP_LAG, "NaN if fewer than 3 supported lags.",
  "The set of lags entering the mean depends on dt and on T (horizon = min(0.20 s, T/4)), so the "
  "quantity is not defined at a fixed physical timescale.")

d("msd_ratio_mean", "F1", "base_screening",
  "mean over consecutive supported fitted lags i of (MSD(tau_i)/MSD(tau_{i+1}) - tau_i/tau_{i+1}); "
  "approximately 0 for Brownian motion",
  "dimensionless",
  "Curvature of the MSD over short lags: positive values indicate sub-diffusive (saturating) MSD.",
  FIT_SUPPORT, GAP_LAG, "NaN if fewer than 3 supported lags, or if any MSD in the denominator is 0.",
  "Depends on which lags happen to be supported, so it is not evaluated at a fixed physical "
  "timescale; it is also the least gap-robust of the MSD shape descriptors.")

d("mss_slope", "F1", "base_screening",
  "slope of the unweighted least-squares fit of the six moment-scaling exponents gamma_q "
  "(q = 1..6, see moment_scaling_q*) on q",
  "dimensionless",
  "Moment-scaling-spectrum slope: ~0.5 for Brownian motion, lower for confined, higher for directed "
  "motion; adapted from the moment-scaling-spectrum analysis used by DC-MSS, not an exact reproduction.",
  "all six moment_scaling_q* exponents finite, each from >=3 lags with >=20 pairs and a positive moment",
  GAP_LAG,
  "NaN if any of the six moment exponents is undefined (typically <3 lags with >=20 pairs).",
  "Adapted from (not identical to) the DC-MSS/Ewers-style MSS estimator: unweighted log-log fits, no "
  "offset, short horizon; the high-order moments q=5,6 are noisy for short trajectories.")

for ms, tau in [(50, 0.05), (100, 0.10), (200, 0.20)]:
    d(f"msd_{ms}ms_um2", "F1", "base_screening",
      f"observed MSD at the single integer frame lag k = max(1, round({tau}/dt)), i.e. "
      f"mean(|r(f+k)-r(f)|^2) over pairs with frame difference exactly k; kept only if "
      f"|k*dt - {tau}| <= 0.15*{tau} and the lag has >=8 pairs",
      "um^2",
      f"Mean squared displacement at a fixed physical lag of about {ms} ms.",
      f">=8 pairs at frame lag k = max(1, round({tau}/dt)), and |k*dt - {tau} s| <= 15%",
      GAP_LAG,
      f"NaN when no integer frame lag falls within 15% of {tau} s (the dominant cause for 50 ms at "
      f"dt ~ 20 ms) or when that lag has fewer than 8 pairs.",
      "Uses the nearest available frame lag rather than the exact physical lag, so the realized lag "
      "differs between movies; superseded by interpolated_msd_%dms_um2, which interpolates in MSD "
      "space and is available for essentially every track." % ms)

    d(f"fitted_msd_{ms}ms_um2", "F1", "base_screening",
      f"4 * D_alpha * {tau}^alpha, i.e. the fitted power law evaluated at tau = {tau} s; kept only "
      f"if {tau} s lies inside the fitted lag range [min(tau_fit), max(tau_fit)]",
      "um^2",
      f"Power-law model prediction of the MSD at {ms} ms.",
      FIT_SUPPORT + f" and {tau} s inside the fitted lag range",
      GAP_LAG,
      f"NaN if fewer than 3 supported lags or if {tau} s is outside the fitted lag range.",
      "Model-implied rather than observed, so it carries all assumptions of the log-log fit and is "
      "nearly a deterministic function of alpha and D_alpha."
      + (" In this sample it is never available (0.00%): the fitting horizon is capped at "
         "min(0.20 s, T/4) and the realized frame intervals (~19.9, 23.9, 33.1, 49.8 ms) never put "
         "an integer frame lag at or above exactly 0.200 s (largest observed fit_max_lag_s = 0.19999 s)."
         if ms == 200 else ""))

for q in range(1, 7):
    d(f"moment_scaling_q{q}", "F1", "base_screening",
      f"exponent gamma_{q} from the unweighted least-squares fit of log(mean(|r(f+k)-r(f)|^{q})) on "
      f"log(k*dt), over lags k = 1..floor(min(0.20 s, T/4)/dt) that have >=20 pairs and a positive moment",
      "dimensionless",
      f"Scaling exponent of the {q}th absolute displacement moment with lag time.",
      f">=3 lags with >=20 pairs and a positive {q}th moment",
      GAP_LAG,
      "NaN if fewer than 3 such lags.",
      "The six exponents are nearly collinear with each other and with alpha; high orders (q>=4) are "
      "dominated by the largest displacements. Summarized by mss_slope.")

d("net_displacement_um", "F1", "base_screening",
  "|r(f_last) - r(f_first)|",
  "um",
  "Straight-line distance between the first and last detected position.",
  "n >= 2 detected positions", GAP_GEOM,
  "Never NaN for a validated track (n >= 2 is enforced).",
  "Grows with observation time for any non-confined motion, so it mostly reports trajectory "
  "duration; it is also sensitive to the exact first/last detection.")

d("net_rate_um_s", "F1", "base_screening",
  "|r(f_last) - r(f_first)| / T",
  "um/s",
  "Mean velocity magnitude of the net displacement over the whole observation.",
  "T > 0", GAP_GEOM, "NaN if T = 0.",
  "For diffusive motion this decays as ~T^-0.5, so it mainly encodes duration; it was among the "
  "least duration-robust descriptors in the shortening experiment.")

d("path_observed_um", "F1", "base_screening",
  "sum over consecutive detected positions i of |r_{i+1} - r_i|, including chords that span missing "
  "frames",
  "um",
  "Total observed polyline length of the trajectory.",
  "n >= 2 detected positions", GAP_GEOM,
  "Never NaN for a validated track.",
  "Grows roughly linearly with the number of observations, so it is strongly confounded with "
  "duration and detection density; gap-spanning chords make it gap-biased downward.")

d("path_adjacent_um", "F1", "base_screening",
  "sum of |r(f+1)-r(f)| over adjacent frame pairs only (gap-spanning chords excluded)",
  "um",
  "Total path length accumulated from genuinely consecutive frames.",
  ADJ_SUPPORT + " (0 is returned when there are none)", GAP_ADJ,
  "Returns 0.0 rather than NaN when there is no adjacent pair.",
  "Same duration/detection-count confounding as path_observed_um, and it additionally shrinks "
  "proportionally to the gap fraction.")

d("radius_gyration_um", "F1", "base_screening",
  "sqrt(lambda_1 + lambda_2), where lambda_i are the eigenvalues of the gyration tensor "
  "(1/n)*sum_i (r_i - rbar)(r_i - rbar)^T and rbar is the mean position",
  "um",
  "Root-mean-square spatial spread of the explored region.",
  "n >= 1 detected position", GAP_GEOM,
  "0 for a single position or a perfectly stationary trajectory; never NaN for a validated track.",
  "For unconfined motion it grows with observation time (Rg ~ sqrt(T)), so comparisons across very "
  "different durations are confounded; it is nearly interchangeable with mean_radius_um.")

d("mean_radius_um", "F1", "base_screening",
  "mean over detected positions of |r_i - rbar|, where rbar is the mean position",
  "um",
  "Mean distance of the trajectory from its own centroid.",
  "n >= 1 detected position", GAP_GEOM, "0 for a stationary trajectory; never NaN.",
  "Nearly collinear with radius_gyration_um (same spread, first instead of second moment).")

d("max_excursion_um", "F1", "base_screening",
  "max over detected positions i of |r_i - r(f_first)|",
  "um",
  "Largest distance ever reached from the first detected position.",
  "n >= 1 detected position", GAP_GEOM, "0 for a stationary trajectory; never NaN.",
  "Extreme statistic anchored at the first detection, so it grows monotonically with observation "
  "time and is sensitive to a single mislocalized point.")

for ax in ("x", "y"):
    d(f"bbox_{ax}_um", "F1", "base_screening",
      f"max({ax}) - min({ax}) over detected positions (numpy.ptp)",
      "um",
      f"Width of the axis-aligned bounding box along the image {ax} axis.",
      "n >= 1 detected position", GAP_GEOM, "0 for a stationary trajectory; never NaN.",
      "Not rotation invariant: it depends on the camera orientation, so it mixes shape with the "
      "arbitrary laboratory frame. Redundant with radius_gyration_um.")

d("bbox_diagonal_um", "F1", "base_screening",
  "sqrt(bbox_x_um^2 + bbox_y_um^2)",
  "um",
  "Diagonal of the axis-aligned bounding box; a coarse size measure.",
  "n >= 1 detected position", GAP_GEOM, "0 for a stationary trajectory; never NaN.",
  "Inherits the frame dependence of the bounding box and is highly correlated with "
  "max_pairwise_distance_um and radius_gyration_um.")

d("straightness_observed", "F1", "base_screening",
  "|r(f_last) - r(f_first)| / path_observed_um",
  "dimensionless",
  "Fraction of the travelled path that translates into net displacement; ~1 for directed motion, "
  "~0 for confined motion.",
  "path_observed_um > 0", GAP_GEOM,
  "NaN if the observed path length is 0 (all positions identical).",
  "Bounded in [0,1] but systematically decreasing with the number of observations: longer and "
  "finer-sampled tracks accumulate more path for the same net displacement, so it is not comparable "
  "across durations or frame intervals without stratification.")

d("efficiency_observed", "F1", "base_screening",
  "|r(f_last) - r(f_first)|^2 / ((n-1) * sum_i |r_{i+1} - r_i|^2) over consecutive detected positions",
  "dimensionless",
  "Directional efficiency: ratio of squared net displacement to the mean squared step, normalized by "
  "the number of steps.",
  "n >= 2 and a nonzero sum of squared chords", GAP_GEOM,
  "NaN if the sum of squared chords is 0.",
  "Very unstable under truncation and downsampling (RMSE/IQR >> 1 in both experiments) because both "
  "numerator and denominator change with the number of retained observations.")

d("asymmetry_wagner", "F1", "base_screening",
  "-log(1 - (lambda_2 - lambda_1)^2 / (2*(lambda_1 + lambda_2)^2)), where lambda_1 <= lambda_2 are "
  "the gyration-tensor eigenvalues",
  "dimensionless",
  "Elongation of the explored region: ~0 for isotropic exploration, large for a quasi-1D track.",
  "lambda_1 + lambda_2 > 0", GAP_GEOM,
  "NaN if the gyration tensor is zero (all positions identical).",
  "Adapted from the trajectory-asymmetry index used by Wagner et al. 2017; the exact normalization "
  "here is the 2D two-eigenvalue form coded in this project and was not re-derived from the paper. "
  "It is a shape, not a motion-type, descriptor: short tracks look asymmetric by chance.")

d("projected_position_kurtosis_pearson", "F1", "base_screening",
  "bias-corrected Pearson kurtosis (fisher=False, bias=False) of the detected positions projected "
  "onto the leading eigenvector of the gyration tensor",
  "dimensionless",
  "Shape of the position distribution along the dominant axis of exploration; ~1.8 for a uniform "
  "(confined) spread, 3 for Gaussian.",
  "n >= 20 positions and nonzero projected spread", GAP_GEOM,
  "NaN if n < 20 or if the projected positions are all identical.",
  "Fourth moment of positions (which are strongly autocorrelated), so it is one of the least stable "
  "descriptors in every perturbation experiment.")

d("hull_area_um2", "F1", "base_screening",
  "area of the convex hull of all detected positions (scipy.spatial.ConvexHull .volume in 2D); set "
  "to 0.0 when Qhull raises QhullError (degenerate point set)",
  "um^2",
  "Area of the region explored by the particle.",
  "n >= 3 non-collinear positions for a true hull", GAP_GEOM,
  "0.0 (not NaN) whenever the hull construction fails, which conflates a genuinely zero area with a "
  "failed computation.",
  "Superseded by hull_area_corrected_um2, which distinguishes rank-deficient point sets from other "
  "hull failures. Grows with observation time for unconfined motion.")

d("hull_perimeter_um", "F1", "base_screening",
  "perimeter of the convex hull of all detected positions (ConvexHull .area in 2D); NaN when Qhull "
  "raises QhullError",
  "um",
  "Perimeter of the region explored by the particle.",
  "n >= 3 non-collinear positions", GAP_GEOM,
  "NaN for degenerate (collinear or near-collinear) point sets, 0.20% of the sample.",
  "The saved F1.parquet keeps the raw NaN; the notebook's post-hoc patch (perimeter = 2 * diameter "
  "for rank-deficient point sets) was applied in memory only and is persisted as "
  "hull_perimeter_corrected_um in the additions table.")

d("max_pairwise_distance_um", "F1", "base_screening",
  "maximum pairwise distance between convex-hull vertices (equal to the trajectory diameter); 0.0 "
  "when fewer than two hull vertices are available",
  "um",
  "Diameter of the explored region.",
  "n >= 2 positions", GAP_GEOM, "0.0 for a single distinct position.",
  "Extreme statistic: grows with observation time and is set by two points only.")

d("fractal_dimension_observed", "F1", "base_screening",
  "log(n-1) / (log(n-1) + log(diameter / path_observed_um)), where diameter = "
  "max_pairwise_distance_um; NaN when the denominator is <= 0",
  "dimensionless",
  "Path-tortuosity index: ~1 for a straight track, ~2 for a space-filling random walk, >2 for a "
  "confined back-and-forth track.",
  "path_observed_um > 0, diameter > 0 and log(n-1) + log(diameter/path) > 0", GAP_GEOM,
  "NaN if the path length or the diameter is 0, or if the denominator is non-positive.",
  "Adapted from the Katz-George finite-sample fractal-dimension index as used in the Wagner et al. "
  "2017 descriptor set; it is a finite-sample index, not a true fractal dimension, and it depends "
  "explicitly on n (so on duration and frame interval). Identical values are exported as "
  "trajectory_complexity_index.")

d("trappedness_proxy_raw", "F1", "base_screening",
  "1 - exp(0.2048 - 0.25117 * D_app_lag1 * T / (diameter/2)^2), with diameter = "
  "max_pairwise_distance_um",
  "dimensionless",
  "Index that increases when the particle covers less area than a free walker with the same "
  "short-time D would over the same time.",
  ADJ_SUPPORT + " (for D_app_lag1) and diameter > 0", GAP_GEOM + " " + GAP_ADJ,
  "NaN if the diameter is 0 or if D_app_lag1 is undefined.",
  "Adapted from the Saxton/Wagner trappedness expression: the numerical constants are reused but the "
  "expression is applied to D_app_lag1 and half the maximum pair distance rather than to a "
  "calibrated confinement radius, so it is an uncalibrated index, not a probability, and it can be "
  "negative. Not a recommended core descriptor.")

d("turn_mean_cos", "F1", "base_screening",
  "mean of cos(theta) over consecutive adjacent displacement pairs (a, b), where "
  "cos(theta) = (a.b)/(|a||b|) clipped to [-1,1]; a and b must both come from adjacent frame pairs "
  "and both be nonzero",
  "dimensionless",
  "Mean directional persistence: >0 persistent/directed, <0 anti-persistent (confined or "
  "noise-dominated), 0 for an uncorrelated walk.",
  TRIPLET_SUPPORT, GAP_ADJ + " Triplets that straddle a gap are excluded.",
  "NaN if fewer than 8 valid triplets.",
  "Localization noise induces a systematic negative bias (noise anti-correlates successive steps), "
  "which grows as D*dt approaches the localization variance.")

d("turn_circular_variance", "F1", "base_screening",
  "1 - |mean(exp(i*theta))| over the signed turning angles theta = atan2(a_x*b_y - a_y*b_x, a.b) of "
  "consecutive adjacent displacement pairs",
  "dimensionless",
  "Dispersion of turning angles on [0,1]: 0 = perfectly aligned steps, 1 = uniformly distributed "
  "turning directions.",
  TRIPLET_SUPPORT, GAP_ADJ + " Triplets that straddle a gap are excluded.",
  "NaN if fewer than 8 valid triplets.",
  "Bounded and saturating: almost every noise-dominated track sits close to 1, so it discriminates "
  "mainly among the more directed trajectories.")

d("backtracking_fraction", "F1", "base_screening",
  "fraction of consecutive adjacent displacement pairs with cos(theta) < 0",
  "dimensionless",
  "Share of steps that reverse direction relative to the previous step.",
  TRIPLET_SUPPORT, GAP_ADJ + " Triplets that straddle a gap are excluded.",
  "NaN if fewer than 8 valid triplets.",
  "A thresholded, lower-resolution version of turn_mean_cos; same localization-noise bias.")

d("displacement_autocorr_lag1", "F1", "base_screening",
  "mean(a.b over consecutive adjacent displacement pairs) / mean(|r(f+1)-r(f)|^2 over ALL adjacent "
  "pairs)",
  "dimensionless",
  "Velocity autocorrelation at one frame lag; negative values indicate anti-persistence.",
  TRIPLET_SUPPORT, GAP_ADJ, "NaN if fewer than 8 valid triplets or if the mean squared step is 0.",
  "Mis-normalized: the numerator runs over triplet pairs while the denominator runs over all adjacent "
  "steps, so the value is not bounded in [-1,1] and depends on the gap pattern. Superseded by "
  "displacement_autocorr_normalized.")

# ============================================================ F1 additions (12)
d("hull_perimeter_corrected_um", "F1", "correction_addition",
  "2 * max_pairwise_distance_um if rank(r_i - r_1) < 2 (collinear / single-point set), otherwise "
  "hull_perimeter_um",
  "um",
  "Convex-hull perimeter with the correct limiting value for degenerate (collinear) trajectories.",
  "n >= 2 positions; rank computed with numpy.linalg.matrix_rank", GAP_GEOM,
  "NaN only if the hull fails for a reason other than rank deficiency.",
  "Still a whole-track extent measure that grows with observation time; redundant with "
  "radius_gyration_um and max_pairwise_distance_um.")

d("hull_area_corrected_um2", "F1", "correction_addition",
  "0.0 if rank(r_i - r_1) < 2; otherwise hull_area_um2 when hull_perimeter_um is finite, else NaN",
  "um^2",
  "Convex-hull area that distinguishes a genuinely zero area from a failed hull computation.",
  "n >= 3 non-collinear positions for a nonzero area", GAP_GEOM,
  "0.0 for rank-deficient point sets; NaN when the hull failed for another reason.",
  "Area of the explored region grows with observation time; among the least duration-robust "
  "descriptors in the shortening experiment.")

d("displacement_autocorr_normalized", "F1", "correction_addition",
  "clip(sum(a.b) / sqrt(sum|a|^2 * sum|b|^2), -1, 1) over consecutive adjacent displacement pairs "
  "(a, b); zero displacements are kept as long as the denominator is positive",
  "dimensionless",
  "Properly normalized one-frame velocity autocorrelation, bounded in [-1,1]: >0 persistent, "
  "<0 anti-persistent.",
  ">=8 consecutive adjacent step pairs and a positive denominator",
  GAP_ADJ + " Triplets that straddle a gap are excluded, and numerator and denominator use exactly "
            "the same pair set.",
  "NaN if fewer than 8 pairs or if either step set has zero total squared length.",
  "Still biased negative by localization noise; it measures persistence at the one-frame timescale "
  "only, so values from movies with different frame intervals probe different physics.")

d("alpha_nonnegative", "F1", "correction_addition",
  "max(0, alpha), i.e. the log-log MSD slope clipped at zero",
  "dimensionless",
  "Anomalous-diffusion exponent constrained to the physically meaningful range: 0 = fully confined "
  "or noise-dominated, 1 = Brownian, >1 super-diffusive.",
  FIT_SUPPORT + " and a finite alpha", GAP_LAG,
  "NaN whenever alpha is NaN (fewer than 3 supported lags).",
  "Clipping makes the distribution pile up at exactly 0 for noise-dominated tracks, which creates a "
  "point mass that rank-based methods handle better than Euclidean ones; the short <=0.20 s horizon "
  "biases alpha downwards in the presence of localization error.")

d("D_alpha_nonnegative", "F1", "correction_addition",
  "exp(mean(log(MSD) - alpha_nonnegative*log(tau)))/4 over the supported fitted lags, i.e. the "
  "intercept of a log-linear fit with the slope fixed at alpha_nonnegative",
  "um^2/s^alpha_nonnegative",
  "Transport coefficient of the power law with a non-negative exponent.",
  FIT_SUPPORT + " and a finite alpha", GAP_LAG,
  "NaN whenever alpha is NaN.",
  "Identical to D_alpha whenever alpha >= 0 (the constrained intercept equals the OLS intercept "
  "then). Its unit depends on the per-track exponent, so values are not commensurable between "
  "trajectories.")

d("fitted_nonnegative_msd_100ms_um2", "F1", "correction_addition",
  "exp(intercept) * 0.1^alpha_nonnegative with the intercept of the slope-constrained log fit, "
  "i.e. 4*D_alpha_nonnegative*0.1^alpha_nonnegative; only when 0.1 s lies inside the fitted lag range",
  "um^2",
  "Model-implied MSD at 100 ms using the non-negative-exponent fit.",
  FIT_SUPPORT + " and 0.1 s inside the fitted lag range", GAP_LAG,
  "NaN if fewer than 3 supported lags or if 0.1 s is outside the fitted lag range.",
  "Model-implied; nearly a deterministic function of alpha_nonnegative and D_alpha_nonnegative and "
  "highly correlated with interpolated_msd_100ms_um2, which needs no model.")

for ms, tau in [(50, 0.05), (100, 0.10), (200, 0.20)]:
    d(f"interpolated_msd_{ms}ms_um2", "F1", "correction_addition",
      f"linear interpolation in (lag time, MSD) between the two bracketing integer frame lags "
      f"lo = floor({tau}/dt) and hi = ceil({tau}/dt): MSD({tau}) = interp({tau}; [lo*dt, hi*dt], "
      f"[MSD(lo), MSD(hi)]); each bracketing lag must have >=8 exact-frame-difference pairs; "
      f"returns MSD(lo) when lo == hi",
      "um^2",
      f"Mean squared displacement at exactly {ms} ms of physical lag, comparable across frame intervals.",
      f">=8 pairs at BOTH bracketing frame lags floor({tau}/dt) and ceil({tau}/dt)",
      GAP_LAG + " Only MSD values are interpolated; coordinates are never interpolated and no "
                "extrapolation is performed.",
      f"NaN if floor({tau}/dt) < 1 (frame interval coarser than {tau} s) or if either bracketing lag "
      f"has fewer than 8 pairs.",
      "Linear interpolation between two lags slightly biases the value for a curved (sub-diffusive) "
      "MSD; it is an effective MSD at a fixed timescale, not a diffusion coefficient, and is "
      "deterministically rescaled into D_effective_%dms." % ms)

d("trajectory_complexity_index", "F1", "correction_addition",
  "exact copy of fractal_dimension_observed: log(n-1) / (log(n-1) + log(max_pairwise_distance_um / "
  "path_observed_um))",
  "dimensionless",
  "Path-tortuosity / complexity index: ~1 straight, ~2 random-walk-like, >2 strongly back-and-forth.",
  "path_observed_um > 0, diameter > 0 and a positive denominator", GAP_GEOM,
  "NaN under the same conditions as fractal_dimension_observed.",
  "Renamed (not re-derived) from the Katz-George finite-sample fractal index used by Wagner et al. "
  "2017; adapted, not an exact reproduction. Values are not clipped, so they can exceed 2 or fall "
  "below 1, and they depend explicitly on n (duration and frame interval).")

d("D_dcmss_gap_aware_whole_um2_s", "F1", "correction_addition",
  "exp(mean over k = 1..5 of log(MSD(k)/k)) / 4 / dt, where MSD(k) = mean(|r(f+k)-r(f)|^2) over "
  "pairs with frame difference exactly k; all five lags must have >=8 pairs and a positive MSD",
  "um^2/s",
  "Whole-track DC-MSS-style diffusion coefficient: a fixed-slope-1 log-space MSD fit over the first "
  "five frame lags.",
  ">=8 exact-frame-difference pairs at each of the five frame lags k = 1..5, all MSD(k) > 0",
  GAP_LAG + " Gap-aware: each lag uses only pairs separated by exactly k frames.",
  "NaN if any of the five lags has fewer than 8 pairs or a non-positive MSD.",
  "Reproduces the DC-MSS fixed-exponent estimator convention; it assumes Brownian scaling over lags "
  "1-5 and probes a timescale of 1-5 frames, which varies with dt across movies. It is not a "
  "re-run of DC-MSS segmentation.")

d("D_dcmss_compressed_whole_um2_s", "F1", "correction_addition",
  "same five-lag fixed-slope estimator as D_dcmss_gap_aware_whole_um2_s but with gap-ignorant "
  "index lags (r[i+k] - r[i] over detection indices, ignoring the frame numbers), divided by dt",
  "um^2/s",
  "Gap-ignorant reproduction of the original DC-MSS D, used to test whether the supplied D was "
  "computed on compressed detection indices.",
  ">=8 index-lag pairs at each of k = 1..5, all MSD(k) > 0",
  "Deliberately gap-IGNORANT: detections are treated as if consecutive, so a pair spanning a gap is "
  "mislabelled as a one-frame step. This is the behaviour being diagnosed, not a recommended one.",
  "NaN if any of the five index lags has fewer than 8 pairs or a non-positive MSD.",
  "Diagnostic only: it systematically underestimates D for gappy tracks (its gap RMSE/IQR is ~4x "
  "that of the gap-aware version) and must not be used as a physical coefficient.")

# ============================================================ F2 base (121)
for s in STATES:
    d(f"original_frac_{s}", "F2", "base_screening",
      f"supplied track-level metadata column frac_{s} from the cleaned tracks table (original "
      f"DC-MSS 'All' analysis), copied unchanged",
      "dimensionless",
      f"Fraction of the trajectory assigned to the {s} state by the original pipeline.",
      "the supplied frac_* metadata column must be present and non-missing",
      "Not recomputed here; whatever gap convention the original MATLAB pipeline used is inherited.",
      "NaN when the original metadata value is missing.",
      "Provenance and exact convention (point-based vs time-based, shared boundary points) are not "
      "documented in this project; kept only as a cross-check against the recomputed time_frac_*.")

    d(f"point_interval_frac_{s}", "F2", "base_screening",
      f"sum over segments labelled {s} of (end_idx - start_idx), divided by the same sum over all "
      f"segments; start_idx/end_idx are 1-based inclusive detection indices and adjacent segments "
      f"share a boundary point, so each inter-point interval is counted exactly once",
      "dimensionless",
      f"Fraction of detection intervals spent in the {s} state.",
      "at least one segment with end_idx > start_idx",
      "Counts detection intervals, so an interval that spans a gap counts as one interval regardless "
      "of how many frames it covers.",
      "NaN if the total interval weight is 0.",
      "Weights intervals by detection count rather than elapsed time, so gappy segments are "
      "under-weighted relative to time_frac_*. Superseded by time_frac_*.")

    d(f"time_frac_{s}", "F2", "base_screening",
      f"sum over segments labelled {s} of (end_frame - start_frame)*dt, divided by "
      f"T = (f_last - f_first)*dt",
      "dimensionless",
      f"Fraction of the observed time the particle spent in the {s} motion state.",
      "T > 0 and complete segment coverage (validated: first start_idx = 1, last end_idx = n, "
      "adjacent segments share a boundary point)",
      GAP_SEG,
      "NaN only if T = 0; 0.0 (not NaN) when the state is genuinely absent.",
      "Inherits every limitation of the original DC-MSS labelling (no re-segmentation was performed) "
      "and depends on the segmenter's own frame-rate and track-length sensitivity; short "
      "trajectories cannot express mixed occupancy.")

d("occupancy_entropy", "F2", "base_screening",
  "-(sum over the four states of p_s*log(p_s)) / log(4), where p_s = time_frac_s and zero "
  "probabilities are dropped",
  "dimensionless",
  "Normalized Shannon entropy of the state occupancy: 0 = a single state for the whole track, "
  "1 = equal time in all four states.",
  "at least one positive time_frac_*",
  GAP_SEG,
  "NaN only if all four occupancies are zero or missing.",
  "Normalization by log(4) assumes four reachable states, but most trajectories only ever visit one "
  "or two; the value is bounded and strongly zero-inflated.")

d("dominant_state", "F2", "base_screening",
  "argmax over the four states of time_frac_s, with ties broken by the fixed order "
  "[immobile, confined, free, directed]",
  "categorical",
  "The motion state occupying the largest share of observed time.",
  "the time_frac_* vector must be computable", GAP_SEG,
  "Never missing for a validated track; ties are resolved silently by state order.",
  "Deterministic function of the four time_frac_* values and therefore fully redundant with them; "
  "it also discards how dominant the dominant state is.")

d("dominant_frac", "F2", "base_screening",
  "max over the four states of time_frac_s",
  "dimensionless",
  "Time share of the most occupied state; 1 means a single-state trajectory.",
  "the time_frac_* vector must be computable", GAP_SEG, "NaN only if all occupancies are missing.",
  "Deterministic function of the time_frac_* vector and nearly a monotone transform of "
  "occupancy_entropy and longest_run_fraction.")

d("n_distinct_states", "F2", "base_screening",
  "number of distinct state labels among the track's segments (pandas nunique on class_final)",
  "count",
  "How many different motion states the original segmentation assigned within the trajectory.",
  "at least one segment", GAP_SEG, "Never missing for a validated track; minimum value 1.",
  "Integer with very few levels (1-4) and heavily concentrated at 1; grows mechanically with "
  "observation time. Coarser than occupancy_entropy.")

d("restricted_time_frac", "F2", "base_screening",
  "time_frac_immobile + time_frac_confined",
  "dimensionless",
  "Fraction of observed time spent in a spatially restricted state.",
  "the time_frac_* vector must be computable", GAP_SEG, "NaN only if T = 0.",
  "Exact sum of two selected primary descriptors, so it adds no information.")

for scope in ["global"] + STATES:
    scope_txt = ("all segments of the track" if scope == "global"
                 else f"segments labelled {scope}")
    absent = ("" if scope == "global" else
              f" NaN when the {scope} state is absent from the track.")
    for stat, sdesc in [("median", "median"), ("time_weighted_mean", "time-weighted mean"),
                        ("sd", "sample standard deviation (ddof=1)")]:
        wtxt = (" with weights (end_frame - start_frame)*dt" if stat == "time_weighted_mean" else "")
        d(f"{scope}_D_{stat}", "F2", "base_screening",
          f"{sdesc} of the supplied per-segment DC-MSS diffusion coefficient D over {scope_txt} with "
          f"a finite D{wtxt}; values are used exactly as supplied (no unit conversion)",
          "um^2/frame (as supplied; unit unconfirmed)",
          f"Central value ({sdesc}) of the original DC-MSS mobility over {scope_txt}."
          if stat != "sd" else
          f"Between-segment spread of the original DC-MSS mobility over {scope_txt}.",
          "at least 1 segment with a finite supplied D" if stat != "sd"
          else "at least 2 segments with a finite supplied D",
          GAP_SEG,
          ("NaN if no segment has a finite supplied D."
           if stat != "sd" else "NaN if fewer than two segments have a finite supplied D.") + absent,
          DCMSS_UNIT_CAVEAT + " Superseded by the corresponding "
          f"{scope}_D_dcmss_gap_aware_{stat} and {scope}_D_original_corrected_units_{stat} columns.")

        d(f"{scope}_mss_slope_{stat}", "F2", "base_screening",
          f"{sdesc} of the supplied per-segment MSS slope over {scope_txt} with a finite value{wtxt}",
          "dimensionless",
          f"Central value ({sdesc}) of the DC-MSS moment-scaling-spectrum slope over {scope_txt} "
          f"(~0.5 Brownian, lower = confined, higher = directed)."
          if stat != "sd" else
          f"Between-segment spread of the DC-MSS MSS slope over {scope_txt}.",
          "at least 1 segment with a finite supplied mss_slope" if stat != "sd"
          else "at least 2 segments with a finite supplied mss_slope",
          GAP_SEG,
          ("NaN if no segment has a finite supplied mss_slope."
           if stat != "sd" else "NaN if fewer than two segments have one.") + absent,
          "Supplied by the original DC-MSS run and not recomputed here; its fitting convention was "
          "not independently reproduced. Unlike D it is dimensionless, so the per-frame/per-second "
          "unit question does not apply.")

    for i in range(1, 7):
        d(f"{scope}_gen_D_moment{i}_median", "F2", "base_screening",
          f"median over {scope_txt} of the supplied per-segment generalized diffusion coefficient "
          f"gen_D_moment{i}, using finite values only",
          "unconfirmed (supplied units)",
          f"Central generalized diffusion coefficient of displacement moment {i} over {scope_txt}.",
          "at least 1 segment with a finite supplied gen_D_moment%d" % i, GAP_SEG,
          "NaN if no segment has a finite value." + absent,
          "The exact convention and units of the supplied generalized moments were never "
          "independently reproduced in this project (flagged unit_review_required in the screening "
          "catalogue); the six orders are near-collinear with each other and with the segment D.")

        d(f"{scope}_scaling_power_moment{i}_median", "F2", "base_screening",
          f"median over {scope_txt} of the supplied per-segment scaling power "
          f"scaling_power_moment{i}, using finite values only",
          "dimensionless",
          f"Central scaling exponent of displacement moment {i} over {scope_txt}.",
          "at least 1 segment with a finite supplied scaling_power_moment%d" % i, GAP_SEG,
          "NaN if no segment has a finite value." + absent,
          "Supplied values, not recomputed; the six orders are summarized by the supplied mss_slope, "
          "so they are strongly redundant with it and with each other.")

for s in STATES:
    d(f"{s}_D_app_lag1", "F2", "base_screening",
      f"mean of |r(f+1)-r(f)|^2 over adjacent frame pairs that lie strictly inside a {s}-labelled "
      f"segment (detection indices start_idx-1 .. end_idx-1 inclusive, so the shared boundary point "
      f"is used in both neighbouring segments but never twice in the same segment), divided by 4*dt",
      "um^2/s",
      f"Coordinate-based apparent diffusion coefficient restricted to the {s} state.",
      f">=8 adjacent displacement pairs inside {s} segments",
      GAP_ADJ + " Pairs are collected segment by segment, so a pair never crosses a segment boundary.",
      f"NaN if the {s} state is absent or has fewer than 8 adjacent pairs within its segments.",
      "Conditional on the original DC-MSS labelling, which was not re-derived; structurally missing "
      "for every track that never visits the state, so it describes a self-selected subset.")

    d(f"{s}_step_median_um", "F2", "base_screening",
      f"median of |r(f+1)-r(f)| over adjacent frame pairs inside {s}-labelled segments",
      "um",
      f"Typical one-frame step length while in the {s} state.",
      f">=8 adjacent displacement pairs inside {s} segments", GAP_ADJ,
      f"NaN if the {s} state is absent or has fewer than 8 adjacent pairs.",
      "Same structural missingness as %s_D_app_lag1 and essentially a monotone transform of it." % s)

    d(f"{s}_speed_median_um_s", "F2", "base_screening",
      f"median of |r(f+1)-r(f)| over adjacent frame pairs inside {s}-labelled segments, divided by dt "
      f"(= {s}_step_median_um / dt)",
      "um/s",
      f"Typical apparent one-frame speed while in the {s} state.",
      f">=8 adjacent displacement pairs inside {s} segments", GAP_ADJ,
      f"NaN if the {s} state is absent or has fewer than 8 adjacent pairs.",
      "Exact 1/dt rescaling of %s_step_median_um; a one-frame 'speed' is not an instantaneous speed "
      "and diverges as dt decreases." % s)

d("confined_radius_median_um", "F2", "base_screening",
  "median of the supplied per-segment conf_radius over confined segments with a finite, strictly "
  "positive radius",
  "um",
  "Typical confinement radius reported by DC-MSS for the confined segments of the track.",
  "at least 1 confined segment with conf_radius > 0", GAP_SEG,
  "NaN if the confined state is absent or no confined segment has a positive supplied radius.",
  "Supplied value; the DC-MSS confinement-radius convention was not independently reproduced. "
  "Available for only ~21% of the sample.")

d("confined_radius_sd_um", "F2", "base_screening",
  "sample standard deviation (ddof=1) of the supplied conf_radius over confined segments with a "
  "finite positive radius",
  "um",
  "Variability of the confinement radius between the confined segments of a track.",
  "at least 2 confined segments with conf_radius > 0", GAP_SEG,
  "NaN unless at least two confined segments have a positive supplied radius.",
  "Available for only ~1.4% of the sample (requires two confined segments in one track); not usable "
  "as a population descriptor.")

# ============================================================ F2 additions (38)
for scope in ["global"] + STATES:
    scope_txt = ("all segments of the track" if scope == "global"
                 else f"segments labelled {scope}")
    absent = ("" if scope == "global" else
              f" NaN when the {scope} state is absent from the track.")
    for src, srcdef, srcint, srclim in [
        ("D_original_corrected_units",
         "the supplied per-segment DC-MSS D divided by dt (set to NaN when the supplied D is "
         "missing or negative)",
         "the supplied DC-MSS coefficient re-expressed in per-second units under the hypothesis "
         "that it was computed per frame",
         "Diagnostic for the suspected unit discrepancy in the supplied D. The conversion is a "
         "hypothesis tested by the screening unit diagnostic, not a validated correction, and it "
         "does not fix the gap handling of the original estimator."),
        ("D_dcmss_gap_aware",
         "the gap-aware five-lag DC-MSS-style estimator applied to the segment's own detections: "
         "exp(mean over k=1..5 of log(MSD(k)/k))/4/dt, where MSD(k) uses only pairs with frame "
         "difference exactly k and each lag needs >=8 pairs",
         "a recomputed, gap-aware per-segment diffusion coefficient in physical units",
         "Recomputed from coordinates with the DC-MSS fixed-slope convention, but the segment "
         "BOUNDARIES are still the original DC-MSS ones (no re-segmentation). It assumes Brownian "
         "scaling over frame lags 1-5, so the probed timescale varies with dt."),
    ]:
        for stat, sdesc in [("median", "median"),
                            ("time_weighted_mean", "time-weighted mean"),
                            ("sd", "sample standard deviation (ddof=1)")]:
            wtxt = (" with weights equal to the segment duration (end_frame - start_frame)*dt"
                    if stat == "time_weighted_mean" else "")
            d(f"{scope}_{src}_{stat}", "F2", "correction_addition",
              f"{sdesc} over {scope_txt} of {srcdef}{wtxt}",
              "um^2/s",
              (f"Central value ({sdesc}) over {scope_txt} of {srcint}." if stat != "sd"
               else f"Between-segment spread over {scope_txt} of {srcint}."),
              ("at least 1 segment with a finite value" if stat != "sd"
               else "at least 2 segments with a finite value"),
              GAP_SEG if src.startswith("D_original") else GAP_LAG + " " + GAP_SEG,
              ("NaN if no segment yields a finite value."
               if stat != "sd" else "NaN unless at least two segments yield finite values.") + absent,
              srclim)

        if scope != "global":
            d(f"{scope}_{src}_occupancy_weighted", "F2", "correction_addition",
              f"sum over {scope_txt} of (value * segment_duration_s) / (total duration of ALL "
              f"segments), where value is {srcdef}; defined as exactly 0.0 when the track has no "
              f"{scope} segment, and NaN when the state is present but some of its segment values "
              f"are missing (checked by requiring the covered duration to equal the state's total "
              f"duration)",
              "um^2/s",
              f"Contribution of the {scope} state to the track's overall mobility, weighting each "
              f"segment by how long it lasted relative to the whole trajectory.",
              "either the state is absent (returns 0.0) or every segment of the state yields a "
              "finite value",
              GAP_SEG if src.startswith("D_original") else GAP_LAG + " " + GAP_SEG,
              f"0.0 (not NaN) when the {scope} state is absent; NaN when the state is present but "
              f"its value coverage is incomplete.",
              srclim + " Mixing a genuine zero (state absent) with a mobility magnitude makes the "
                       "distribution strongly zero-inflated; the four state contributions sum to the "
                       "track's duration-weighted mean, so they are not independent.")

# ============================================================ F3 base (90)
d("original_n_segments", "F3", "base_screening",
  "number of supplied DC-MSS 'All' segments for the track (before merging neighbours with equal "
  "labels)",
  "count",
  "How finely the original pipeline cut the trajectory.",
  "at least 1 segment", GAP_RUN, "Never missing for a validated track.",
  "Counts segmentation events rather than state changes: two adjacent segments can carry the same "
  "label. Superseded by n_state_runs.")

d("original_switch_rate", "F3", "base_screening",
  "supplied track metadata column switch_Srate_all, copied unchanged",
  "unconfirmed (supplied units, nominally 1/s)",
  "Switching rate reported by the original pipeline.",
  "the supplied switch_Srate_all column must be present and non-missing", GAP_RUN,
  "NaN when the supplied metadata value is missing.",
  "Convention and units were not reproduced in this project; kept only as a cross-check against the "
  "recomputed switching_rate_per_s.")

d("original_switch_segment_count", "F3", "base_screening",
  "supplied track metadata column switch_Numsegments_all, copied unchanged",
  "count",
  "Segment count reported by the original pipeline.",
  "the supplied switch_Numsegments_all column must be present and non-missing", GAP_RUN,
  "NaN when the supplied metadata value is missing.",
  "Supplied value; duplicates original_n_segments in this sample.")

d("n_state_runs", "F3", "base_screening",
  "number of maximal runs obtained by merging adjacent segments that carry the same class_final "
  "label",
  "count",
  "Number of distinct motion-state episodes in the trajectory.",
  "at least 1 segment", GAP_RUN, "Minimum value 1; never missing.",
  "Accumulates with observation time and with the original segmenter's sensitivity; exactly "
  "n_transitions + 1.")

d("n_transitions", "F3", "base_screening",
  "n_state_runs - 1",
  "count",
  "Number of observed changes of motion state.",
  "at least 1 segment", GAP_RUN, "0 for single-state trajectories; never missing.",
  "Strongly duration dependent (a longer observation can only add transitions) and conditional on "
  "the original DC-MSS segmentation, which was not re-run.")

d("switching_rate_per_s", "F3", "base_screening",
  "(n_state_runs - 1) / T",
  "1/s",
  "Rate at which the particle changes motion state.",
  "T > 0", GAP_RUN, "NaN if T = 0; 0 for single-state trajectories.",
  "Normalizing by T removes the first-order duration effect but not the censoring: short "
  "trajectories give very coarse, high-variance rates and are zero-inflated. Depends entirely on "
  "the original DC-MSS segmentation.")

d("has_switch", "F3", "base_screening",
  "1 if n_state_runs > 1 else 0",
  "dimensionless",
  "Whether the trajectory changes motion state at all.",
  "at least 1 segment", GAP_RUN, "Never missing.",
  "Binary collapse of n_transitions; its prevalence rises with observation time.")

for which, pos in [("first", "first"), ("final", "last")]:
    d(f"{which}_state", "F3", "base_screening",
      f"class_final label of the {pos} merged state run of the trajectory",
      "categorical",
      f"Motion state in which the particle was {'first observed' if which == 'first' else 'last observed'}.",
      "at least 1 segment", GAP_RUN, "Never missing for a validated track.",
      "Boundary runs are truncated by the start/end of observation, so the label reflects the state "
      "at an arbitrary observation boundary, not a biological event (first detection is not proven "
      "attachment). It is a 4-level categorical and needs one-hot or Gower handling in clustering.")

d("first_transition", "F3", "base_screening",
  "string 'a->b' built from the labels of the first two merged state runs; None when there is no "
  "transition",
  "categorical",
  "Type of the first observed state change.",
  "at least 2 merged state runs", GAP_RUN, "Missing for single-run trajectories (81.8% of the sample).",
  "Twelve-level categorical available for only 18% of trajectories; the levels are very unevenly "
  "populated.")

d("first_state_duration_s", "F3", "base_screening",
  "(end_frame - start_frame)*dt of the first merged state run",
  "s",
  "How long the particle stayed in its initial motion state.",
  "at least 1 segment", GAP_RUN, "Never missing; equals T for single-run trajectories.",
  "Left-truncated (the run started before observation) and right-censored for single-run tracks, "
  "where it degenerates to the observation duration itself.")

d("last_state_duration_s", "F3", "base_screening",
  "(end_frame - start_frame)*dt of the last merged state run",
  "s",
  "How long the particle stayed in its final motion state.",
  "at least 1 segment", GAP_RUN, "Never missing; equals T for single-run trajectories.",
  "Right-censored by the end of observation and equal to T for single-run tracks.")

d("longest_run_fraction", "F3", "base_screening",
  "max over merged state runs of (end_frame - start_frame)*dt, divided by T",
  "dimensionless",
  "Share of the observation occupied by the single longest state episode; 1 means no state change.",
  "T > 0", GAP_RUN, "NaN if T = 0; exactly 1.0 for single-run trajectories.",
  "Mechanically forced to 1 for short trajectories (which rarely contain a transition), so it is "
  "strongly duration dependent and heavily piled up at 1.")

d("time_to_first_transition_s", "F3", "base_screening",
  "duration of the first merged state run, reported only when at least one transition occurs",
  "s",
  "Waiting time until the first observed state change.",
  "at least 2 merged state runs", GAP_RUN, "NaN when no transition is observed (81.8% of the sample).",
  "Numerically identical to first_state_duration_s whenever it is defined; it is also a "
  "selection-biased waiting time, since tracks without a transition are set to NaN rather than "
  "being treated as censored observations.")

for stat, sdesc, sint in [("mean", "arithmetic mean", "Mean"),
                          ("median", "median", "Typical"),
                          ("max", "maximum", "Longest"),
                          ("sd", "sample standard deviation (ddof=1)", "Variability of the")]:
    d(f"dwell_{stat}_s", "F3", "base_screening",
      f"{sdesc} of the durations (end_frame - start_frame)*dt of all merged state runs",
      "s",
      f"{sint} observed state-episode duration in the trajectory.",
      "at least 1 merged state run" if stat != "sd" else "at least 2 merged state runs",
      GAP_RUN,
      ("Never missing; equals T for single-run trajectories."
       if stat != "sd" else "NaN for single-run trajectories (81.8% of the sample)."),
      "Observed run durations are not true state lifetimes: the first and last runs are censored by "
      "the observation window, and for single-run tracks every dwell statistic collapses to T.")

for a in STATES:
    for b in STATES:
        if a == b:
            continue
        d(f"transition_{a}_to_{b}_count", "F3", "base_screening",
          f"number of consecutive merged-run pairs whose labels are ({a}, {b})",
          "count",
          f"How many times the particle switched directly from {a} to {b}.",
          "at least 1 merged state run", GAP_RUN, "0 (not NaN) when the transition never occurs.",
          "Raw count accumulating with observation time; extremely sparse (most tracks are 0) and "
          "fully redundant with the per-second rate up to the factor T.")

        d(f"transition_{a}_to_{b}_per_s", "F3", "base_screening",
          f"(number of {a} -> {b} merged-run transitions) / T",
          "1/s",
          f"Rate of direct {a} -> {b} switching.",
          "T > 0", GAP_RUN, "NaN if T = 0; 0 when the transition never occurs.",
          "Zero-inflated to an extreme degree (most trajectories never make a given transition), so "
          "the twelve rates behave like sparse indicators; they also inherit all DC-MSS "
          "segmentation sensitivity and were never tested for reliability.")

        d(f"transition_{a}_to_{b}_conditional", "F3", "base_screening",
          f"(number of {a} -> {b} transitions) / (total number of transitions out of {a})",
          "dimensionless",
          f"Probability that a departure from {a} goes to {b}, given that the particle leaves {a}.",
          f"at least one observed transition out of {a}", GAP_RUN,
          f"NaN whenever the track never leaves the {a} state (including when {a} is never visited).",
          "Structurally missing for 91-98% of trajectories, and where defined it is estimated from "
          "typically a single transition, so it is a 0/1 indicator rather than a probability.")

d("transition_entropy", "F3", "base_screening",
  "-sum over the twelve ordered state pairs of q*log(q), where q = (count of that transition type) / "
  "(total number of transitions); zero-probability types are dropped",
  "nats",
  "Diversity of the transition types used by the trajectory; 0 means all transitions were of one type.",
  "at least 1 observed transition", GAP_RUN, "NaN for single-run trajectories (81.8% of the sample).",
  "Unnormalized Shannon entropy (nats, not divided by log(12)); with a median of one or two "
  "transitions per track it is almost always exactly 0 where defined.")

d("n_toward_immobile", "F3", "base_screening",
  "total number of merged-run transitions whose destination label is immobile",
  "count",
  "How often the particle became immobile during the observation.",
  "at least 1 merged state run", GAP_RUN, "0 (not NaN) when it never happens.",
  "Count accumulating with observation time; very sparse and dependent on the original segmentation.")

d("n_away_immobile", "F3", "base_screening",
  "total number of merged-run transitions whose source label is immobile",
  "count",
  "How often the particle was released from an immobile episode.",
  "at least 1 merged state run", GAP_RUN, "0 (not NaN) when it never happens.",
  "Count accumulating with observation time; very sparse and dependent on the original segmentation.")

d("n_immediate_reversals", "F3", "base_screening",
  "number of consecutive merged-run triplets (s_i, s_{i+1}, s_{i+2}) with s_i == s_{i+2}",
  "count",
  "How often the particle returned to the state it had just left (A -> B -> A).",
  "at least 3 merged state runs", GAP_RUN, "0 (not NaN) when fewer than three runs exist.",
  "Requires at least three runs, which only ~5% of trajectories have, so the column is almost "
  "entirely zeros and a true zero cannot be distinguished from 'too short to observe'.")

for s in STATES:
    d(f"{s}_dwell_median_s", "F3", "base_screening",
      f"median of the durations (end_frame - start_frame)*dt of the merged runs labelled {s}",
      "s",
      f"Typical length of an episode in the {s} state.",
      f"at least 1 merged run labelled {s}", GAP_RUN,
      f"NaN when the {s} state never occurs.",
      "Censored by the observation window (first and last runs are truncated) and structurally "
      "missing for tracks that never visit the state.")

    d(f"{s}_dwell_max_s", "F3", "base_screening",
      f"maximum of the durations of the merged runs labelled {s}",
      "s",
      f"Longest single episode in the {s} state.",
      f"at least 1 merged run labelled {s}", GAP_RUN,
      f"NaN when the {s} state never occurs.",
      "Extreme statistic that is bounded above by T, so it largely tracks observation duration; "
      "strongly correlated with duration (|rho| up to 0.91 with QC duration).")

    d(f"time_to_first_{s}_s", "F3", "base_screening",
      f"(start_frame of the first merged run labelled {s} - f_first)*dt; 0 if the trajectory starts "
      f"in {s}",
      "s",
      f"Waiting time from the first detection until the particle is first seen in the {s} state.",
      f"at least 1 merged run labelled {s}", GAP_RUN,
      f"NaN when {s} is never observed; this is a censored observation, not a missing value "
      f"(QC stores first_{s}_observed and the follow-up time T).",
      "A right-censored time-to-event stored as NaN: analysing it without the censoring indicator "
      "biases it downwards, because long waiting times are exactly the ones that are missing.")

d("time_to_first_release_from_immobile_s", "F3", "base_screening",
  "(end_frame of the first immobile merged run - f_first)*dt, reported only when that run is "
  "followed by another run",
  "s",
  "Time at which the particle first escaped from an immobile episode.",
  "an immobile run that is not the last run of the trajectory", GAP_RUN,
  "NaN when the immobile state never occurs or when the first immobile run runs to the end of the "
  "observation (censored; QC stores release_from_immobile_observed).",
  "Available for only 6.8% of trajectories and doubly selected (requires both an immobile episode "
  "and an observed escape), so the observed distribution is biased towards short immobilizations.")

d("max_excursion_before_immobile_um", "F3", "base_screening",
  "max over detected positions with time <= start time of the first immobile run of "
  "|r_i - r(f_first)|",
  "um",
  "How far the particle wandered from its first detected position before first becoming immobile.",
  "at least 1 immobile merged run", GAP_RUN,
  "NaN when the immobile state never occurs.",
  "Measured from the first detection, which is not a proven attachment point; it is 0 by "
  "construction for trajectories that start immobile and grows with the pre-immobile duration.")

for side, wtxt in [("early", "the first 0.5 s of the trajectory ([0, 0.5] s after the first detection)"),
                   ("late", "the last 0.5 s of the trajectory ([T-0.5, T] s after the first detection)")]:
    d(f"{side}_D_app", "F3", "base_screening",
      f"mean(|r(f+1)-r(f)|^2) / (4*dt) over adjacent frame pairs whose BOTH endpoints fall in {wtxt}; "
      f"computed only if T >= 0.5 s",
      "um^2/s",
      f"Apparent diffusion coefficient during the {side} 0.5 s window of the observation.",
      "T >= 0.5 s and >=8 adjacent displacement pairs inside the window", GAP_WIN,
      "NaN if T < 0.5 s or if the window contains fewer than 8 adjacent pairs.",
      f"Numerically identical to fixed500ms_{side}_D_app in the additions table. A fixed 0.5 s window "
      "contains very few steps at coarse frame intervals, so the estimate is noisy.")

    for s in STATES:
        d(f"{side}_time_frac_{s}", "F3", "base_screening",
          f"(total overlap in seconds between {wtxt} and the merged runs labelled {s}) / 0.5 s, "
          f"where the overlap of a run is max(0, min(run_end, window_end) - max(run_start, "
          f"window_start)); computed only if T >= 0.5 s",
          "dimensionless",
          f"Share of the {side} 0.5 s window spent in the {s} state.",
          "T >= 0.5 s", GAP_RUN,
          "NaN if T < 0.5 s (3.1% of the sample).",
          "Overlap is computed against run boundaries, so a gap inside a run still counts as "
          "occupied; for T between 0.5 and 1.0 s the early and late windows overlap, which makes the "
          "pair of values partly the same data.")

d("late_minus_early_D", "F3", "base_screening",
  "late_D_app - early_D_app, computed only when T >= 1.0 s so that the two 0.5 s windows do not "
  "overlap",
  "um^2/s",
  "Absolute change in apparent mobility between the start and the end of the observation.",
  "T >= 1.0 s and >=8 adjacent pairs in each window", GAP_WIN,
  "NaN if T < 1.0 s or if either window estimate is missing.",
  "Unbounded difference of two noisy estimates, dominated by the mobility scale of the track; "
  "duplicated by fixed500ms_late_minus_early_D in the additions table.")

d("late_over_early_D", "F3", "base_screening",
  "late_D_app / early_D_app, computed only when T >= 1.0 s",
  "dimensionless",
  "Fold change in apparent mobility between the start and the end of the observation.",
  "T >= 1.0 s, >=8 adjacent pairs in each window and early_D_app != 0", GAP_WIN,
  "NaN if T < 1.0 s, if either window estimate is missing, or if early_D_app is 0.",
  "A ratio with a noisy denominator: it is heavy tailed and was by far the least stable temporal "
  "descriptor in every perturbation experiment (see fixed500ms_late_over_early_D). The normalized "
  "contrast (late-early)/(late+early) is the bounded alternative.")

for s in STATES:
    d(f"late_minus_early_frac_{s}", "F3", "base_screening",
      f"late_time_frac_{s} - early_time_frac_{s}, computed only when T >= 1.0 s",
      "dimensionless",
      f"Change in the share of time spent in the {s} state between the start and the end of the "
      f"observation.",
      "T >= 1.0 s", GAP_RUN,
      "NaN if T < 1.0 s (31.3% of the sample).",
      "Difference of two 0.5 s occupancies, each estimated from a handful of frames; bounded in "
      "[-1,1] and almost always exactly 0 for single-state trajectories.")

d("local_D_sd", "F3", "base_screening",
  "sample standard deviation (ddof=1) of the per-window apparent D values computed on "
  "non-overlapping consecutive 0.5 s windows i = 0..floor(T/0.5)-1 (window i covers [i*0.5, "
  "(i+1)*0.5] s); each window value is mean(|r(f+1)-r(f)|^2)/(4*dt) over adjacent pairs inside the "
  "window with >=8 such pairs; windows yielding a non-finite value are dropped and no partial final "
  "window is padded",
  "um^2/s",
  "Within-track variability of mobility over half-second windows: high values indicate intermittent "
  "or switching motion.",
  ">=2 valid 0.5 s windows (so T >= 1.0 s plus enough adjacent pairs per window)", GAP_WIN,
  "NaN if fewer than two windows yield a finite D (31.3% of the sample).",
  "Scales with the mobility level itself (it is an absolute, not relative, spread) and its value "
  "depends on how many windows a track happens to contain, so it is not comparable across very "
  "different durations.")

d("local_D_slope_per_s", "F3", "base_screening",
  "slope of the unweighted least-squares line fitted to the per-window apparent D values against "
  "their window midpoints (i+0.5)*0.5 s, over the same non-overlapping 0.5 s windows as local_D_sd",
  "um^2/s^2",
  "Systematic drift of mobility over the course of the observation: negative means slowing down.",
  ">=3 valid 0.5 s windows (so T >= 1.5 s plus enough adjacent pairs per window)", GAP_WIN,
  "NaN if fewer than three windows yield a finite D (50.8% of the sample).",
  "An unweighted OLS slope over typically 3-5 noisy points; its units make it scale with the "
  "mobility level, and in the shortening experiment it was the least stable temporal descriptor "
  "(RMSE/IQR 4.3, and only 6.7% of 50-spot windows could support it at all).")

# ============================================================ F3 additions (15)
WIN_DEF = {
    "fixed500ms": ("a fixed window of W = 0.5 s", "0.5 s", "fixed physical"),
    "half": ("a relative window of W = T/2", "T/2", "relative (half-track)"),
    "third": ("a relative window of W = T/3", "T/3", "relative (third-of-track)"),
}
for tag, (wdesc, wsym, wkind) in WIN_DEF.items():
    full_req = ("T >= 0.5 s" if tag == "fixed500ms" else "always satisfiable (W is a fraction of T)")
    nonov = ("T >= 1.0 s" if tag == "fixed500ms" else
             ("T >= T (always true, the two halves are adjacent)" if tag == "half"
              else "T >= 2T/3 (always true, the two thirds do not overlap)"))
    for side, rng in [("early", f"[0, {wsym}]"), ("late", f"[T-{wsym}, T]")]:
        d(f"{tag}_{side}_D_app", "F3", "correction_addition",
          f"mean(|r(f+1)-r(f)|^2)/(4*dt) over adjacent frame pairs whose BOTH endpoints lie in the "
          f"time interval {rng} measured from the first detection, using {wdesc}; requires T >= W",
          "um^2/s",
          f"Apparent diffusion coefficient over the {side} {wkind} window of the trajectory.",
          f"{full_req} and >=8 adjacent displacement pairs inside the window", GAP_WIN,
          "NaN if the window does not fit in the trajectory or contains fewer than 8 adjacent pairs.",
          ("Identical to the F3 base column %s_D_app." % side if tag == "fixed500ms" else
           "The window length scales with T, so the estimate is based on more steps (and a longer "
           "physical time) for longer trajectories, which makes values only loosely comparable "
           "across durations.")
          + " Primarily useful as an input to the normalized change rather than on its own.")

    d(f"{tag}_mobility_change_normalized", "F3", "correction_addition",
      f"(late - early)/(late + early) with early = {tag}_early_D_app and late = {tag}_late_D_app; "
      f"computed only when T >= 2*W and early + early > 0, i.e. when the two windows do not overlap "
      f"and the sum is strictly positive",
      "dimensionless",
      f"Bounded contrast of mobility between the {wkind} start and end of the trajectory: -1 means "
      f"the particle stopped, 0 no change, +1 it started moving.",
      f"{nonov}, >=8 adjacent pairs in each window, and early + late > 0", GAP_WIN,
      "NaN if the windows overlap, if either window estimate is missing, or if both estimates are 0.",
      "Bounded in [-1,1] and therefore far better behaved than the ratio, but it saturates: once one "
      "window is near zero the value pins at +-1. It measures change within the observation window "
      "only and cannot distinguish a biological transition from finite-sample noise."
      + (" Requires T >= 1.0 s, so it is missing for 31.5% of the sample."
         if tag == "fixed500ms" else
         " Because the window scales with T, the physical timescale of the comparison differs "
         "between trajectories."))

    d(f"{tag}_late_minus_early_D", "F3", "correction_addition",
      f"{tag}_late_D_app - {tag}_early_D_app, computed only when T >= 2*W",
      "um^2/s",
      f"Absolute change in apparent mobility between the {wkind} start and end windows.",
      f"{nonov} and >=8 adjacent pairs in each window", GAP_WIN,
      "NaN if the windows overlap or either window estimate is missing.",
      "Unbounded and proportional to the overall mobility scale, so it mostly re-encodes how fast "
      "the particle is rather than how much it changed; the normalized contrast is preferred.")

    d(f"{tag}_late_over_early_D", "F3", "correction_addition",
      f"{tag}_late_D_app / {tag}_early_D_app, computed only when T >= 2*W and the early value is "
      f"nonzero",
      "dimensionless",
      f"Fold change in apparent mobility between the {wkind} start and end windows.",
      f"{nonov}, >=8 adjacent pairs in each window, and a nonzero early value", GAP_WIN,
      "NaN if the windows overlap, either estimate is missing, or the early estimate is 0.",
      "Heavy-tailed ratio with a noisy denominator; the worst-behaved descriptor in all three "
      "perturbation experiments (RMSE/IQR between 1.9 and 9.8). Superseded by "
      "%s_mobility_change_normalized." % tag)

# ============================================================ derived (5)
for ms, tau in [(50, 0.05), (100, 0.10), (200, 0.20)]:
    d(f"D_effective_{ms}ms", "F1", "derived",
      f"interpolated_msd_{ms}ms_um2 / (4 * {tau}), i.e. MSD({tau} s)/(4*{tau} s) with the MSD taken "
      f"from the exact-lag linear interpolation between the two bracketing integer frame lags",
      "um^2/s",
      f"Effective 2D diffusion coefficient evaluated at a fixed physical lag of {ms} ms, directly "
      f"comparable between movies recorded at different frame rates.",
      f">=8 pairs at both frame lags bracketing {tau} s",
      GAP_LAG + " Only MSD values are interpolated, never coordinates.",
      f"NaN whenever interpolated_msd_{ms}ms_um2 is NaN (frame interval coarser than {tau} s, or "
      f"fewer than 8 pairs at a bracketing lag).",
      "Not a Brownian D: for anomalous motion it is a timescale-specific effective mobility, so the "
      f"{ms} ms value differs systematically from the 50/100/200 ms siblings. No localization-error "
      "correction, so it is biased upwards at short lags. It is a deterministic rescaling of "
      f"interpolated_msd_{ms}ms_um2, which is why the three reliability numbers are quoted from that "
      "parent column (RMSE/IQR is invariant under multiplication by a positive constant).")

d("step_cv_robust", "F1", "derived",
  "step_um_iqr / step_um_median, i.e. the interquartile range of the adjacent one-frame step lengths "
  "divided by their median; NaN when the median is not strictly positive",
  "dimensionless",
  "Outlier-resistant relative variability of one-frame step lengths: high values indicate "
  "intermittent motion with a mixture of short and long steps.",
  ADJ_SUPPORT + " and a strictly positive median step", GAP_ADJ,
  "NaN if fewer than 8 adjacent pairs or if the median step length is 0.",
  "A robust replacement for step_um_cv, but still a one-frame statistic whose value depends on dt "
  "(it was the single most frame-rate-sensitive of the retained F1 descriptors, median relative "
  "change 11.8% at factor 2). Gap and shortening robustness were never measured because the "
  "descriptor was added after those experiments.")

d("D_ratio_200_over_100ms", "F1", "derived",
  "D_effective_200ms / D_effective_100ms = (interpolated_msd_200ms_um2 / interpolated_msd_100ms_um2) "
  "/ 2; NaN unless D_effective_100ms > 0",
  "dimensionless",
  "Ratio of effective mobility at two physical timescales: ~1 for Brownian motion, <1 for "
  "sub-diffusive/confined motion, >1 for super-diffusive motion.",
  "both D_effective_100ms and D_effective_200ms available, with D_effective_100ms > 0",
  GAP_LAG,
  "NaN if either interpolated MSD is missing or if D_effective_100ms <= 0.",
  "Model-free alternative to alpha (it equals 2^(alpha-1) for an exact power law) but is built from "
  "only two lags, so it is noisier than the fitted exponent; the ratio of two correlated noisy "
  "estimates is heavy tailed. Not covered by the perturbation experiments.")

# ============ duration / frequency statements for descriptors with no experiment
NT = "not tested (requires DC-MSS rerun)"
NTI = "not tested, requires DC-MSS rerun"
SEG_FREQ = ("strong (the DC-MSS segmentation that defines these labels is itself frame-rate "
            "dependent; " + NTI + ")")
SUPPLIED_D_FREQ = ("strong (the supplied per-segment D appears to be expressed per frame, so it "
                   "scales directly with dt; " + NTI + ")")
EXP_FREQ = ("weak (a dimensionless scaling exponent, but it is fitted on frame lags, so the probed "
            "timescale moves with dt; " + NTI + ")")
FIVELAG_FREQ = ("strong (the five-lag estimator probes frame lags 1-5, so the physical timescale "
                "scales with dt; " + NTI + ")")


def setdep(col, dur=None, freq=None):
    if col in REG:
        if dur and not REG[col]["dur"]:
            REG[col]["dur"] = dur
        if freq and not REG[col]["freq"]:
            REG[col]["freq"] = freq


setdep("fitted_msd_200ms_um2",
       dur="strong (needs T >= 0.8 s so that the fitting horizon min(0.20 s, T/4) reaches 0.20 s); "
           "in practice never satisfied together with the frame-lag condition",
       freq="strong (whether an integer frame lag falls exactly on 0.200 s is decided by dt; with "
            "the realized intervals 19.9/23.9/33.1/49.8 ms it never does, so the column is empty)")

OCC_DUR = ("weak (occupancies are normalized by T), but short trajectories cannot express mixed "
           "occupancy so values pile up at 0 and 1; " + NT)
for s in STATES:
    setdep(f"original_frac_{s}", OCC_DUR, SEG_FREQ)
    setdep(f"point_interval_frac_{s}", OCC_DUR, SEG_FREQ)
    setdep(f"time_frac_{s}", OCC_DUR, SEG_FREQ)
setdep("occupancy_entropy", OCC_DUR, SEG_FREQ)
setdep("dominant_state", OCC_DUR, SEG_FREQ)
setdep("dominant_frac", OCC_DUR, SEG_FREQ)
setdep("restricted_time_frac", OCC_DUR, SEG_FREQ)
setdep("n_distinct_states",
       "strong (extra states can only be revealed by a longer observation); " + NT, SEG_FREQ)

AGG_DUR = ("weak (per-segment estimates are averaged), but both the number and the length of "
           "segments grow with T; " + NT)
SD_DUR = ("strong (needs >=2 segments in the scope, which only longer trajectories have); " + NT)
OCCW_DUR = ("strong (the value is exactly 0 whenever the state is absent, and state absence is "
            "itself a function of observation length); " + NT)
for scope in ["global"] + STATES:
    for stat in ["median", "time_weighted_mean", "sd"]:
        dd = SD_DUR if stat == "sd" else AGG_DUR
        setdep(f"{scope}_D_{stat}", dd, SUPPLIED_D_FREQ)
        setdep(f"{scope}_mss_slope_{stat}", dd, EXP_FREQ)
        setdep(f"{scope}_D_original_corrected_units_{stat}", dd,
               "weak (dividing by dt removes the first-order frame-rate scaling of the supplied D, "
               "but the underlying DC-MSS estimator still uses frame lags; " + NTI + ")")
        setdep(f"{scope}_D_dcmss_gap_aware_{stat}", dd, FIVELAG_FREQ)
    for i in range(1, 7):
        setdep(f"{scope}_gen_D_moment{i}_median", AGG_DUR, SUPPLIED_D_FREQ)
        setdep(f"{scope}_scaling_power_moment{i}_median", AGG_DUR, EXP_FREQ)
    if scope != "global":
        setdep(f"{scope}_D_original_corrected_units_occupancy_weighted", OCCW_DUR,
               "weak (per-frame to per-second conversion removes the leading dt scaling; " + NTI + ")")
        setdep(f"{scope}_D_dcmss_gap_aware_occupancy_weighted", OCCW_DUR, FIVELAG_FREQ)
        setdep(f"{scope}_D_app_lag1",
               "weak (a one-frame average within the state), but the state must supply >=8 adjacent "
               "pairs, which fails for short visits; " + NT,
               "strong (a lag-1 statistic: the probed timescale is dt itself); " + NT)
        setdep(f"{scope}_step_median_um",
               "weak (a one-frame median within the state); " + NT,
               "strong (a lag-1 statistic: step lengths grow with dt); " + NT)
        setdep(f"{scope}_speed_median_um_s",
               "weak (a one-frame median within the state); " + NT,
               "strong (step/dt diverges as dt decreases for diffusive motion); " + NT)
setdep("confined_radius_median_um",
       "strong (the supplied confinement radius grows with the length of the confined segment); " + NT,
       "strong (a DC-MSS output computed on frame lags); " + NT)
setdep("confined_radius_sd_um",
       "strong (needs two confined segments in one track, so only long trajectories qualify); " + NT,
       "strong (a DC-MSS output computed on frame lags); " + NT)

COUNT_DUR = "strong (a count that can only accumulate with observation time)"
RATE_DUR = ("weak (normalized by T), but short trajectories give coarse, zero-inflated, "
            "high-variance rates")
CENS_DUR = "strong (durations and waiting times are censored by the observation window)"
for c in ["original_n_segments", "original_switch_segment_count", "n_state_runs",
          "n_transitions", "has_switch", "n_toward_immobile", "n_away_immobile",
          "n_immediate_reversals"]:
    setdep(c, COUNT_DUR + "; " + NT, SEG_FREQ)
for c in ["original_switch_rate", "switching_rate_per_s"]:
    setdep(c, RATE_DUR + "; " + NT, SEG_FREQ)
for a in STATES:
    for b in STATES:
        if a == b:
            continue
        setdep(f"transition_{a}_to_{b}_count", COUNT_DUR + "; " + NT, SEG_FREQ)
        setdep(f"transition_{a}_to_{b}_per_s", RATE_DUR + "; " + NT, SEG_FREQ)
        setdep(f"transition_{a}_to_{b}_conditional",
               "strong (needs an observed departure from the source state, which requires a long "
               "enough observation); " + NT, SEG_FREQ)
for c in ["first_state_duration_s", "last_state_duration_s", "dwell_mean_s", "dwell_median_s",
          "dwell_max_s", "dwell_sd_s", "time_to_first_transition_s", "longest_run_fraction",
          "transition_entropy", "first_transition", "time_to_first_release_from_immobile_s"]:
    setdep(c, CENS_DUR + "; " + NT, SEG_FREQ)
for s in STATES:
    setdep(f"{s}_dwell_median_s", CENS_DUR + "; " + NT, SEG_FREQ)
    setdep(f"{s}_dwell_max_s", CENS_DUR + "; " + NT, SEG_FREQ)
    setdep(f"time_to_first_{s}_s",
           "strong (right-censored waiting time; the longer the observation the larger the values "
           "that can be seen); " + NT, SEG_FREQ)
    setdep(f"early_time_frac_{s}",
           "strong (undefined for T < 0.5 s, and for 0.5 s <= T < 1 s the early and late windows "
           "overlap); " + NT, SEG_FREQ)
    setdep(f"late_time_frac_{s}",
           "strong (undefined for T < 0.5 s, and for 0.5 s <= T < 1 s the early and late windows "
           "overlap); " + NT, SEG_FREQ)
    setdep(f"late_minus_early_frac_{s}",
           "strong (requires T >= 1.0 s: missing for 31.3% of the sample); " + NT, SEG_FREQ)
for c in ["first_state", "final_state"]:
    setdep(c, "weak (the boundary-run label is comparatively stable), but the run itself is "
              "truncated by the start/end of observation; " + NT, SEG_FREQ)
setdep("max_excursion_before_immobile_um",
       "strong (grows with however long the particle was observed before immobilizing); " + NT,
       "weak (a geometric extent over observed positions), but the immobile onset that defines the "
       "window comes from DC-MSS; " + NT)

setdep("step_cv_robust",
       dur="weak (not measured directly; its two inputs had shortening RMSE/IQR 0.36 "
           "(step_um_iqr) and 0.21 (step_um_median) at 200->50 spots)")
setdep("D_ratio_200_over_100ms",
       dur="weak (not measured directly; the two parent interpolated MSDs had shortening RMSE/IQR "
           "0.37 and 0.35 at 200->50 spots)",
       freq="strong (both parents are at fixed physical lags, so the ratio is comparable across "
            "frame rates, but at dt > 0.10 s the 100 ms lag is no longer bracketed and the ratio "
            "becomes undefined; not measured directly)")

# ======================================================== evidence and assembly
rev = pd.read_csv(SCREEN / "feature_review_catalogue.csv")
adav = pd.read_csv(RELY / "additions_availability.csv")
mr = pd.read_csv(SCREEN / "missing_reason_summary.csv")
rs = pd.read_csv(RELY / "reliability_summary.csv")
ds = pd.read_csv(DOWN / "downsampling_summary.csv")

dom = (mr.sort_values("N_missing", ascending=False)
         .groupby("key", as_index=False).first().set_index("key")["reason"])

gap = rs[(rs.experiment == "gaps") & (rs.state == "all") & (rs.level == 0.20) &
         (rs.stratum == "80\u2013199")].groupby("feature").RMSE_over_IQR.mean()
sho = rs[(rs.experiment == "length") & (rs.state == "all") & (rs.stratum == "200") &
         (rs.level == 50)].set_index("feature").RMSE_over_IQR
dsx = ds[(ds.population == "all_attempts") & (ds.source_experiment == "length") &
         (ds.stratum == "200") & (ds.state == "all") &
         (ds.factor == 2)].set_index("feature").RMSE_over_IQR

# name of the perturbation-experiment column that carries each descriptor's evidence
REL_ALIAS = {
    "early_D_app": "temporal__fixed500ms_early_D_app",
    "late_D_app": "temporal__fixed500ms_late_D_app",
    "late_minus_early_D": "temporal__fixed500ms_late_minus_early_D",
    "late_over_early_D": "temporal__fixed500ms_late_over_early_D",
    "local_D_sd": "temporal__local_D_sd",
    "local_D_slope_per_s": "temporal__local_D_slope_per_s",
    "D_effective_50ms": "interpolated_msd_50ms_um2",
    "D_effective_100ms": "interpolated_msd_100ms_um2",
    "D_effective_200ms": "interpolated_msd_200ms_um2",
}
for tag in WIN_DEF:
    for suf in ["early_D_app", "late_D_app", "mobility_change_normalized",
                "late_minus_early_D", "late_over_early_D"]:
        REL_ALIAS[f"{tag}_{suf}"] = f"temporal__{tag}_{suf}"

STATE_DEPENDENT_BLOCKS = {"F2"}


def rel_key(col, block, origin):
    if col in REL_ALIAS:
        return REL_ALIAS[col]
    if block == "F1":
        return col
    return None


# availability lookups
base_av = rev.set_index(["block", "feature"])
add_av = adav.set_index(["block", "feature"]).available_pct

# availability of the derived descriptors, recomputed from F1_augmented with exactly the
# vfp.io.add_derived rules (deterministic functions of already-saved columns)
_F1 = pd.read_parquet(RELY / "F1_augmented.parquet")
_der = {}
for _ms, _tau in [(50, 0.05), (100, 0.10), (200, 0.20)]:
    _der[f"D_effective_{_ms}ms"] = _F1[f"interpolated_msd_{_ms}ms_um2"] / (4.0 * _tau)
_med = _F1["step_um_median"]
_der["step_cv_robust"] = pd.Series(np.where(_med > 0, _F1["step_um_iqr"] / _med, np.nan),
                                   index=_F1.index)
_der["D_ratio_200_over_100ms"] = pd.Series(
    np.where(_der["D_effective_100ms"] > 0,
             _der["D_effective_200ms"] / _der["D_effective_100ms"], np.nan), index=_F1.index)
derived_av = {k: 100.0 * np.isfinite(v.to_numpy(dtype=float)).mean() for k, v in _der.items()}

# selection status -------------------------------------------------------------
PRIMARY = {
    "D_effective_100ms": "primary_F1", "alpha_nonnegative": "primary_F1",
    "radius_gyration_um": "primary_F1", "asymmetry_wagner": "primary_F1",
    "displacement_autocorr_normalized": "primary_F1",
    "trajectory_complexity_index": "primary_F1",
    "time_frac_immobile": "primary_F2", "time_frac_confined": "primary_F2",
    "time_frac_free": "primary_F2", "time_frac_directed": "primary_F2",
    "occupancy_entropy": "primary_F2",
    "global_D_dcmss_gap_aware_time_weighted_mean": "primary_F2",
    "global_mss_slope_median": "primary_F2",
    "switching_rate_per_s": "primary_F3", "longest_run_fraction": "primary_F3",
    "first_state": "primary_F3", "final_state": "primary_F3",
    "half_mobility_change_normalized": "primary_F3",
}
EXTENDED = {
    "D_dcmss_gap_aware_whole_um2_s", "D_app_lag1", "D_effective_200ms", "mss_slope",
    "step_cv_robust", "turn_circular_variance", "turn_mean_cos", "straightness_observed",
    "step_skew", "D_ratio_200_over_100ms",
    "n_transitions", "n_toward_immobile", "n_away_immobile", "n_immediate_reversals",
    "first_state_duration_s", "last_state_duration_s",
    "third_mobility_change_normalized", "fixed500ms_mobility_change_normalized",
    "local_D_sd", "local_D_slope_per_s", "dwell_median_s", "transition_entropy",
}
EXTENDED |= {f"{s}_D_dcmss_gap_aware_occupancy_weighted" for s in STATES}
EXTENDED |= {f"transition_{a}_to_{b}_per_s" for a in STATES for b in STATES if a != b}

STATUS = {}


def setstatus(cols, status):
    for c in (cols if isinstance(cols, (list, set, tuple)) else [cols]):
        STATUS[c] = status


# --- F1 base
setstatus(["step_um_mean", "step_um_median", "step_um_sd", "step_um_iqr",
           "step_um_p90", "step_um_p95"], "excluded_redundant")
setstatus(["step_um_cv", "step_um_min", "step_um_max"], "excluded_unreliable")
setstatus([f"apparent_speed_um_s_{s}" for s in STAT_DEF], "excluded_redundant")
setstatus(["step_kurtosis_pearson", "gaussianity_2d"], "excluded_unreliable")
setstatus(["D_linear", "alpha", "mean_fit_msd_um2"], "excluded_redundant")
setstatus(["D_alpha", "D_alpha_nonnegative"], "excluded_unreliable")
setstatus("msd_ratio_mean", "not_selected")
setstatus([f"moment_scaling_q{q}" for q in range(1, 7)], "excluded_redundant")
setstatus(["msd_50ms_um2", "msd_100ms_um2", "msd_200ms_um2",
           "fitted_msd_50ms_um2", "fitted_msd_100ms_um2"], "excluded_redundant")
setstatus("fitted_msd_200ms_um2", "not_selected")
setstatus(["net_displacement_um", "mean_radius_um", "max_excursion_um", "bbox_x_um",
           "bbox_y_um", "bbox_diagonal_um", "hull_area_um2", "hull_perimeter_um",
           "max_pairwise_distance_um", "fractal_dimension_observed",
           "backtracking_fraction"], "excluded_redundant")
setstatus(["net_rate_um_s", "path_observed_um", "path_adjacent_um", "efficiency_observed",
           "projected_position_kurtosis_pearson", "trappedness_proxy_raw",
           "displacement_autocorr_lag1"], "excluded_unreliable")
# --- F1 additions
setstatus(["hull_perimeter_corrected_um", "hull_area_corrected_um2",
           "fitted_nonnegative_msd_100ms_um2", "interpolated_msd_50ms_um2",
           "interpolated_msd_100ms_um2", "interpolated_msd_200ms_um2"], "excluded_redundant")
setstatus("D_dcmss_compressed_whole_um2_s", "diagnostic_only")
setstatus("D_effective_50ms", "excluded_redundant")
# --- F2 base
setstatus([f"original_frac_{s}" for s in STATES], "diagnostic_only")
setstatus([f"point_interval_frac_{s}" for s in STATES], "excluded_redundant")
setstatus(["dominant_state", "dominant_frac", "n_distinct_states", "restricted_time_frac",
           "global_mss_slope_time_weighted_mean"], "excluded_redundant")
setstatus("global_mss_slope_sd", "not_selected")
for scope in ["global"] + STATES:
    setstatus([f"{scope}_D_median", f"{scope}_D_time_weighted_mean", f"{scope}_D_sd"],
              "excluded_unreliable")
    setstatus([f"{scope}_gen_D_moment{i}_median" for i in range(1, 7)], "excluded_unreliable")
    setstatus([f"{scope}_scaling_power_moment{i}_median" for i in range(1, 7)], "not_selected")
    if scope != "global":
        setstatus([f"{scope}_mss_slope_median", f"{scope}_mss_slope_time_weighted_mean",
                   f"{scope}_mss_slope_sd"], "not_selected")
        setstatus([f"{scope}_D_app_lag1", f"{scope}_step_median_um",
                   f"{scope}_speed_median_um_s"], "not_selected")
setstatus(["confined_radius_median_um", "confined_radius_sd_um"], "not_selected")
# --- F2 additions
for scope in ["global"] + STATES:
    for stat in ["median", "time_weighted_mean", "sd"]:
        setstatus(f"{scope}_D_original_corrected_units_{stat}", "diagnostic_only")
    if scope != "global":
        setstatus(f"{scope}_D_original_corrected_units_occupancy_weighted", "diagnostic_only")
        setstatus([f"{scope}_D_dcmss_gap_aware_median",
                   f"{scope}_D_dcmss_gap_aware_time_weighted_mean",
                   f"{scope}_D_dcmss_gap_aware_sd"], "not_selected")
setstatus("global_D_dcmss_gap_aware_median", "excluded_redundant")
setstatus("global_D_dcmss_gap_aware_sd", "not_selected")
# --- F3 base
setstatus(["original_n_segments", "original_switch_rate",
           "original_switch_segment_count"], "diagnostic_only")
setstatus(["n_state_runs", "has_switch", "time_to_first_transition_s", "dwell_mean_s",
           "dwell_max_s", "early_D_app", "late_D_app", "late_minus_early_D"],
          "excluded_redundant")
setstatus(["first_transition", "dwell_sd_s"], "not_selected")
setstatus([f"transition_{a}_to_{b}_count" for a in STATES for b in STATES if a != b],
          "excluded_redundant")
setstatus([f"transition_{a}_to_{b}_conditional" for a in STATES for b in STATES if a != b],
          "not_selected")
for s in STATES:
    setstatus([f"{s}_dwell_median_s", f"{s}_dwell_max_s", f"time_to_first_{s}_s"], "not_selected")
    setstatus([f"early_time_frac_{s}", f"late_time_frac_{s}",
               f"late_minus_early_frac_{s}"], "not_selected")
setstatus(["time_to_first_release_from_immobile_s",
           "max_excursion_before_immobile_um"], "not_selected")
setstatus("late_over_early_D", "excluded_unreliable")
# --- F3 additions
for tag in WIN_DEF:
    setstatus([f"{tag}_early_D_app", f"{tag}_late_D_app"],
              "excluded_redundant" if tag == "fixed500ms" else "not_selected")
    setstatus(f"{tag}_late_minus_early_D", "excluded_redundant")
    setstatus(f"{tag}_late_over_early_D", "excluded_unreliable")

# ------------------------------------------------------------------- row order
ORDER = []
for b in ["F1", "F2", "F3"]:
    aug = pd.read_parquet(RELY / f"{b}_augmented.parquet")
    base_cols = set(pd.read_parquet(SCREEN / f"{b}.parquet").columns)
    for c in aug.columns:
        ORDER.append((c, b, "base_screening" if c in base_cols else "correction_addition"))
ORDER += [("D_effective_50ms", "F1", "derived"), ("D_effective_100ms", "F1", "derived"),
          ("D_effective_200ms", "F1", "derived"), ("step_cv_robust", "F1", "derived"),
          ("D_ratio_200_over_100ms", "F1", "derived")]


def fmt(v):
    return "" if v is None or (isinstance(v, float) and not np.isfinite(v)) else f"{v:.3f}"


rows = []
problems = []
for col, block, origin in ORDER:
    if col not in REG:
        problems.append(f"NO DEFINITION: {block}/{origin}/{col}")
        continue
    r = REG[col]
    if r["block"] != block or r["origin"] != origin:
        problems.append(f"BLOCK/ORIGIN MISMATCH: {col} registered {r['block']}/{r['origin']} "
                        f"vs parquet {block}/{origin}")

    # availability + missing reason
    if origin == "base_screening":
        key = f"{block}__{col}"
        av = float(base_av.loc[(block, col), "Available_pct"])
        nhc = int(base_av.loc[(block, col), "N_high_corr_partners"])
        qc = base_av.loc[(block, col), "max_abs_qc_rho"]
        nmiss = int(base_av.loc[(block, col), "N_missing"]) + int(base_av.loc[(block, col), "N_infinite"])
        reason = dom.get(key, "")
        if not reason:
            reason = "none (no missing or non-finite values in the 5,000-track sample)" if nmiss == 0 else ""
        qc_txt = "" if pd.isna(qc) else f"{float(qc):.3f}"
        nhc_txt = str(nhc)
    elif origin == "correction_addition":
        av = float(add_av.loc[(block, col)])
        reason = ("none (no missing values in the 5,000-track sample)" if av >= 100.0
                  else "not tabulated (missing_reason_summary covers the 274 base descriptors only); "
                       "see degenerate_cases")
        qc_txt, nhc_txt = "", ""
    else:
        av = derived_av[col]
        reason = ("none (no missing values in the 5,000-track sample)" if av >= 100.0
                  else "not tabulated (descriptor derived after the screening run); "
                       "see degenerate_cases")
        qc_txt, nhc_txt = "", ""

    rk = rel_key(col, block, origin)
    g = gap.get(rk) if rk else None
    sh = sho.get(rk) if rk else None
    dw = dsx.get(rk) if rk else None
    if col == "step_cv_robust":
        g, sh = None, None
        dw = dsx.get("step_cv_robust")

    if rk is None or (g is None and sh is None and dw is None):
        if block == "F2" or (block == "F3" and rk is None):
            g_txt = sh_txt = dw_txt = NOT_TESTED_DCMSS
        else:
            g_txt = sh_txt = dw_txt = NOT_TESTED_DERIVED
    else:
        g_txt = fmt(g) if g is not None and np.isfinite(g) else (
            NOT_TESTED_DERIVED if origin == "derived" else "")
        sh_txt = fmt(sh) if sh is not None and np.isfinite(sh) else (
            NOT_TESTED_DERIVED if origin == "derived" else "")
        dw_txt = fmt(dw) if dw is not None and np.isfinite(dw) else (
            NOT_TESTED_DERIVED if origin == "derived" else "")
    if col == "fitted_msd_200ms_um2":
        g_txt = sh_txt = dw_txt = "not estimable (descriptor is never available)"

    # duration / frequency dependence
    if r["dur"]:
        dur = r["dur"]
    elif sh is not None and np.isfinite(sh):
        word = "weak" if sh < 0.5 else "strong"
        dur = f"{word} (200->50 spot shortening: RMSE/IQR {sh:.2f})"
    else:
        dur = ""
    if r["dur_note"]:
        dur = (dur + "; " + r["dur_note"]) if dur else r["dur_note"]

    if r["freq"]:
        freq = r["freq"]
    elif dw is not None and np.isfinite(dw):
        word = "none" if dw < 0.10 else ("weak" if dw < 0.50 else "strong")
        freq = f"{word} (2x temporal downsampling: RMSE/IQR {dw:.2f})"
    else:
        freq = ""
    if r["freq_note"]:
        freq = (freq + "; " + r["freq_note"]) if freq else r["freq_note"]
    if not dur:
        problems.append(f"NO duration_dependence: {col}")
    if not freq:
        problems.append(f"NO frequency_dependence: {col}")

    status = PRIMARY.get(col) or ("extended_candidate" if col in EXTENDED else STATUS.get(col))
    if status is None:
        problems.append(f"NO STATUS: {col}")
        status = "not_selected"

    rows.append(dict(
        column=col, block=block, origin=origin,
        definition=NOTATION + r["definition"] if origin != "derived" else r["definition"],
        units=r["units"], interpretation=r["interpretation"],
        support_requirement=r["support_requirement"],
        missing_frame_treatment=r["missing_frame_treatment"],
        degenerate_cases=r["degenerate_cases"],
        duration_dependence=dur, frequency_dependence=freq,
        availability_pct="" if not np.isfinite(av) else f"{av:.2f}",
        dominant_missing_reason=reason,
        n_high_corr_partners=nhc_txt, max_abs_qc_rho=qc_txt,
        gap_rmse_over_iqr=g_txt, shortening_rmse_over_iqr=sh_txt,
        downsampling_rmse_over_iqr=dw_txt,
        limitations=r["limitations"], selection_status=status))

cat = pd.DataFrame(rows, columns=[
    "column", "block", "origin", "definition", "units", "interpretation",
    "support_requirement", "missing_frame_treatment", "degenerate_cases",
    "duration_dependence", "frequency_dependence", "availability_pct",
    "dominant_missing_reason", "n_high_corr_partners", "max_abs_qc_rho",
    "gap_rmse_over_iqr", "shortening_rmse_over_iqr", "downsampling_rmse_over_iqr",
    "limitations", "selection_status"])

out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
cat.to_csv(out, index=False, encoding="utf-8")

print("rows:", len(cat))
print(cat.block.value_counts().to_dict())
print(cat.origin.value_counts().to_dict())
print(cat.selection_status.value_counts().to_dict())
print(pd.crosstab(cat.block, cat.selection_status))
print("registered but unused:", sorted(set(REG) - {c for c, _, _ in ORDER}))
if problems:
    print("PROBLEMS (%d):" % len(problems))
    for p in problems:
        print("  ", p)
else:
    print("no problems")
