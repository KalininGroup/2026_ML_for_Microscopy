# Reset decisions with bounded apparatus calibration error

**For the specified 5% calibration box and a 1 nm next-raster target, use an upper NE temperature rise of at most 1/54.865 K, approximately 18.2266 mK.** At the same reading the nominal NE cutoff would be 20.2458 mK. Add readout and bias uncertainty before comparing. This is a sufficient model check. It is not evidence that a particular microscope falls in the box.

The [helper](robust_bound.py) uses only model coefficients. It needs no fit to heating histories, test outcomes or estimated cool-down times. All constants below use the original 40-node network, 1 Hz carried filters, and a first exposure at least 96.0041015625 s after restart. The target is the maximum repeat-minus-cold Euclidean XYZ difference over those exposures. These are analytical sensitivities. No new heating trials were used.

## Declare the box before evaluating the rule

Write the nominal heat and displacement equations as Cx′ = −Hx + S u and p = Pᵀx. Factor P = D A where the six columns of D give these thermal contrasts in the order of the [source model](../background/twin/replay/software/physics.py):

1. Mean of the four corner rises.
2. Corner mean minus head.
3. Left support minus right support.
4. SW minus NE.
5. Head minus mount.
6. Mount minus corner mean.

The rows of A are the three signed nm/K coefficients for each contrast. The admissible models satisfy

    Cx′ = r [−Hx + f u],       p = (D(A+ΔA))ᵀx
    |ΔA_gj| ≤ E_gj = 0.05 |A_gj|,      0.95 ≤ r ≤ 1.05
    f_i = γ S_i (1+δ_i),      |δ_i| ≤ 0.05,      γ ≥ 0.

This allows independent changes of the eighteen expansion coefficients, including the case of six scalar group gains. All mechanical coefficients and the thermal generator stay fixed across each comparison. An unknown common input gain γ cancels. The source uncertainty models uneven effective stage heating at the 36 driven sites, with no new sources at the four other nodes. The loss matrix H remains unchanged up to the common clock multiplier r. A change to physical contact conductance generally changes **both** H and S. Varying the forcing term alone cannot cover such a change.

A uniform rescaling of all heat capacities by c and all conductances by h gives r = h/c. If each of those two common scales varies independently by 5%, use r in [0.95/1.05, 1.05/0.95] instead. Independent local changes in heat capacity, links or contact loss fall outside both boxes.

## Use the bound

Obtain rates and modes from the **nominal** apparatus. The [base monitor](reset_bound.py) accepts the robust gains in place of the fixed-model gains.

~~~python
from robust_bound import robust_factors
from reset_bound import update_stage_bound

rates, U, _ = physics.modes(net)
box = robust_factors(net, rates, U, list(physics.CORNERS.values()),
                     physics.LAG, 96.0041015625, mechanical=0.05,
                     source_fraction=0.05, rate_range=(0.95, 1.05))
bound_nm = update_stage_bound(box["upper_nm_per_K"],
                              measured_rise_K - physics.BIAS, error_K,
                              previous_nm=previous_bound_or_None,
                              slow_rate=box["slow_rate_per_s"], elapsed_s=1)
~~~

Use SW, SE, NW, NE order. The inputs are measured rises relative to ambient. Remove the known output bias once, so the NE channel's −0.02 K bias is added back. Supply simultaneous one-sided upper errors covering calibration and measurement at every decision tick. An upper rise below zero conflicts with the assumed nonnegative thermal history. Do not clip an inconsistent reading into an apparent pass. Discard the previous bound whenever the stage is heated. A previously propagated bound is valid only under zero intervening heating, unchanged model and the same first-exposure delay.

| Assumed calibration class | SW | SE | NW | NE | NE upper rise for 1 nm |
|---|---:|---:|---:|---:|---:|
| Nominal | 264.411 | 56.204 | 263.920 | 49.393 | 20.2458 mK |
| Mechanical ±5% | 280.141 | 60.249 | 279.621 | 52.948 | 18.8865 mK |
| Mechanical and source ±5%, r = 1 | 290.250 | 60.249 | 289.539 | 52.948 | 18.8865 mK |
| Mechanical and source ±5%, r in [.95,1.05] | 312.911 | 62.399 | 312.112 | **54.865** | **18.2266 mK** |
| Mechanical and source ±5%, common h and c independently ±5% | 335.351 | 64.410 | 334.459 | 56.660 | 17.6491 mK |
| Mechanical and source ±10%, r in [.9,1.1] | 370.121 | 68.993 | 368.875 | 60.694 | 16.4761 mK |

The factors are rounded **upward** in nm/K. Thresholds are illustrative rounded ratios. Use the factor times the corrected upper reading in the decision. The helper gives slightly tighter unrounded factors. The parameter `mechanical` also accepts six relative half-widths or an array of shape (6,3).

**Alternative node calibration.** If the actual bound applies directly to each entry of P, use `loads=(np.eye(40),net.P)` and recompute. This admits independent changes to the already summed loads, including a separate multiplicative gain on every node. A relative half-width of 5% on those entries gives NE 55.638 nm/K with fixed source and thermal operator. Adding the 5% source and rate box gives [318.533, 65.570, 317.719, 57.653] nm/K. These values cannot be substituted for an additive perturbation to nominally zero entries.

### What changes in practice

* For a hypothetical upper NE rise of 19 mK the nominal rule reports 0.93847 nm. The 5% mechanical-only bound is 1.00601 nm and the full 5% bound is 1.04244 nm. The latter rules withhold certification. They do not assert that the real displacement exceeds 1 nm.
* For four probes, take the smallest of the four products with their respective upper rises. This is always at least as permissive as using robust NE alone. SE improves it whenever the upper SE rise is below 0.87926 times the upper NE rise. Comparable crossovers for SW and NW are about 0.17534 and 0.17579. These comparisons use the full 5% row.
* At a **direct nominal pass from the same upper readings**, the extra wait needed for a robust certificate is at most 16 whole ambient seconds for NE, or 25 seconds for the four-probe rule. Let R be the maximum ratio of robust to nominal factors over the probes used. At that tick the robust bound is at most R times the target. The carried bound decays at least as fast as exp(−0.95 λ₁ w) with λ₁ = 1/139.01506622 s⁻¹. Thus ceil(log R / (0.95 λ₁)) suffices. R is 1.110785 for NE and at most 1.18343 for the four channels. This is a worst-case additional delay under the model. If the nominal rule instead carries an earlier reading at the faster nominal decay rate, its predicted wait w₀ can incur up to another (1/0.95−1)w₀ before rounding. Use the slower common propagation rate for a clean comparison.
* A uniform-state conversion uses 3.48748 nm/K at restart, or 5.42449 nm/K for the maximum on the matched raster after propagating a uniform 1 K initial rise. Both multiply a common temperature proxy such as the largest corrected corner rise. For an old stage pulse the NE channel dominates the corner readings and the nominal motion per largest lagged corner K tends to 49.39266. The clock-matched uniform multiplier can therefore be too small by a factor of 9.1 even without calibration error. A uniform-state proxy has no general release guarantee here. Report its false passes separately from the extra waiting of the robust rule.
* To compare the two four-probe readouts at one tick, let Y be the largest upper rise. The clock-matched uniform proxy passes a 1 nm threshold for Y up to 184.35 mK. The robust four-probe bound is smaller than that proxy precisely when at least one upper rise yᵢ satisfies Kᵢ yᵢ < 5.42449 Y. For the NE channel that requires y_NE < 0.09887 Y. A larger bound might still pass the requested tolerance.

## Why the bound holds

The [nominal proof](SENSORS.md) uses positive input histories and the Abel identity for sorted decay rates. For an impulse of age n+f at restart, with integral n and f ≥ 0, keep the latest n+1 lag samples. Write λⱼ for the nominal rates and bⱼ = Uⱼᵀf_input for the impulse excitation. Choose the positive first eigenvector. For a nonzero nonnegative source b₁ > 0. Divide both predicted motion and sensor response by r b₁ exp(−rλ₁n). A zero source contributes nothing.

**Source ratios.** Let βⱼ = bⱼ/b₁. The range [βⱼ⁻,βⱼ⁺] follows exactly by sorting the active nodes by Uᵢⱼ/Uᵢ₁ with weights SᵢUᵢ₁. This is a weighted mean with weights multiplied independently by [1−ζ,1+ζ]. At its maximum each ratio below the achieved mean receives the lower multiplier, and each above it the upper multiplier. Otherwise moving that weight toward the appropriate endpoint would increase the mean. Test every sorted split and its reverse. β₁ is identically one, so even uneven source loading cannot change the long-time first-mode ratio. Treating the remaining intervals independently is conservative.

**Numerator.** Put W = UᵀD, l and h equal to the minimum and maximum rate multipliers, and uⱼ = exp{−l[(λⱼ−λ₁)n+λⱼt₀]}. Let β̄ and q be the midpoint and half-width of the source intervals. For every prefix k form

    c = Σⱼ≤ₖ uⱼ β̄ⱼ Wⱼ,      b = Σⱼ≤ₖ uⱼ qⱼ |Wⱼ|,
    a = Σⱼ≤ₖ uⱼ qⱼ |Wⱼ A|.

All absolute values are componentwise. The XYZ length of this prefix is at most

    ‖ |c A| + a + (|c|+b) E ‖₂.

For fixed source the coefficient-box maximum for that prefix is exact. Each output axis can choose its coefficient errors to reinforce the nominal term. Taking running maxima over the prefixes covers faster clocks too. The remaining factors exp{−(r−l)[(λⱼ−λ₁)n+λⱼt₀]} lie in [0,1] and decrease with j. Partial summation therefore cannot increase a previous maximum. The same argument supplies the additional decay exp(−lλ₁w) after waiting w.

**Denominator.** For probe c with lag factor α, the positive lag multiplier for each normalized mode obeys

    Qⱼ(n) = (1−α) exp[−r(λⱼ−λ₁)n] + α exp(rλ₁) Qⱼ(n−1),
    Qⱼ(−1) = 0.

Bound it below by using h in the first exponential and l in the second. Swap them for the upper bound. Take the smaller of U_cj βⱼ⁻ and U_cj βⱼ⁺. Multiply by the upper Q when negative and the lower Q otherwise. Sum these terms into lower sensor prefixes. With nonnegative prefixes, the young-age denominator for 0 ≤ f < 1 is bounded as in the nominal proof, replacing exp(−λₖ) by exp(−hλₖ). For all older ages the same Abel weights apply to numerator and denominator. Nonpositive denominators cannot justify division.

An alternative denominator follows from input positivity. At each age and each fixed clock, the normalized true sensor response is at least (1−ζ)/(1+ζ) times its nominal-source response at that clock. Combine this with the robust numerator. Take the smaller of the **two complete valid ratio bounds**. This comparison concerns whole sensor responses and need not hold for individual modal prefixes. The method checks 59 one-second age bins and one all-older bound. Integrating over prior nonnegative stage input preserves the inequality. No assumption about the number, duration or amplitude of earlier heater cycles is needed.

**Sharpness check and limits.** A very old pulse, the slowest admissible clock and the worst allowed independent mechanical coefficients on mode one give a necessary lower limit for any one-probe multiplier. For the full 5% NE case it is 54.8646952 nm/K, versus the computed upper 54.8646963. This is a calculation with double-precision coefficients. It does not guard against model discrepancy. Unknown lag, timing, cooling below ambient, arbitrary extra heat sources, independent thermal-link changes, a changed mechanical map between the two compared trajectories or unsupported sensor-error limits require a separately justified analysis. Keep such shifts as stress tests. Do not present their empirical behavior as certified.

### Reproduce the coefficient calculation

From this folder with the original Python dependencies, the following uses only model matrices. It loads no trajectories or held inputs.

~~~sh
python3 -IB - <<'PY'
import sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path.cwd()),
    str(Path("../background/twin/replay/software").resolve())]
import physics
from reset_bound import stage_sensor_factors
from robust_bound import robust_factors
net = physics.apparatus()
rates, U, _ = physics.modes(net)
args = net, rates, U, list(physics.CORNERS.values()), physics.LAG, 96.0041015625
nom = robust_factors(*args, mechanical=0)
assert np.allclose(nom["upper_nm_per_K"], stage_sensor_factors(*args)["upper_nm_per_K"])
for mech, src, clock in ((0,0,(1,1)), (.05,0,(1,1)), (.05,.05,(1,1)),
                         (.05,.05,(.95,1.05)), (.05,.05,(.95/1.05,1.05/.95)),
                         (.10,.10,(.9,1.1))):
    box = robust_factors(*args, mechanical=mech, source_fraction=src, rate_range=clock)
    assert np.all(box["upper_nm_per_K"] >= box["slow_lower_nm_per_K"])
    print(mech, src, clock, np.ceil(1000*box["upper_nm_per_K"])/1000)
PY
~~~
