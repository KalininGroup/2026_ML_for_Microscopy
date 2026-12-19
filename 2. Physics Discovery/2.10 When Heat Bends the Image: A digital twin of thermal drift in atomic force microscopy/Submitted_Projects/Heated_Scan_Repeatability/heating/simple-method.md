# A same-probe check for the heating history

**Decision.** A repeat operator already has a known heater programme and four lagged thermometer records. Use the warm part of each record to reject impossible cooling rates, then limit the slowest thermal contribution using each probe separately. No extra read, deconvolution, fitted coefficient, joint source reconstruction or assessment label enters these controls.

## API and comparisons

Place `kernel18.py` on the import path. Prepare once from the nominal `cool16` setup.

~~~python
import simple19
g = simple19.prepare(m)
out = simple19.predict(g, knots, readings, baseline, error_K=.001, details=True)
upper_nm = out["single"]
~~~

The integer heater end time is \(H\). Supply rows **0 through \(H+W\)** at 1 Hz, including the cold row, ramp, hot plateau, cooling segments and post-programme observations. The shape is \((H+W+1,4)\) in SW, SE, NW, NE order. Each returned vector has length \(W+1\) for waits 0 through \(W\), with \(0\le W\le1800\). The default maximum heater duration is 1,024 s and can be changed at preparation. The additional per-source response table occupies about 43 MB in memory at the default settings. No file is opened by the controller.

`error_K` bounds the **baseline-subtracted** error at every read. It may be scalar or one value per probe. Use 0.001 or 0.003 K for a simultaneous 1 or 3 mK bound on this difference. If both baseline and current reading have independent bounded errors, use their sum unless their difference has a tighter justified bound. A standard deviation alone does not suffice.

| Returned key | What it adds |
|---|---|
| `command` | The signed all-future command-only bound from kernel18 |
| `envelope` | Absolute thermometer compatibility at every heating and cooling tick |
| `ratio` | Fixed same-probe comparisons with the end of the hottest plateau |
| `root_box` | One common slowest-mode amplitude across all loads and axes, still allowing the full ±5% range |
| `single` | An upper limit on that common amplitude from individual observed readings |
| `surviving_bins` | Number of rate intervals surviving the envelope and ratio screens |
| `conflict` | No interval survives both screens |

Without `details=True` the result is `single`. When the observations are compatible, the pointwise ordering is

\[
U_{\rm single}\le U_{\rm root\ box}\le U_{\rm ratio}
\le U_{\rm envelope}\le U_{\rm command}.
\]

Compare `single` with `root_box` to attribute a saving to the amplitude reading itself. A comparison with `ratio` also credits the shared-amplitude representation. If a screen conflicts, its dependent outputs become positive infinity starting at that tick. A nonfinite measurement also fails closed. Command-only remains available independently. No compatible interval is a guarantee that the physical assumptions hold.

## Assumptions

The same fixed 40-mode positive thermal network, common rate multiplier \(0.95\le\gamma\le1.05\), four known lag constants and six mechanical loads as in the [kernel18 derivation](../kernel18/METHOD.md) are required. Start cold with equilibrated lag filters. The source has one positive multiplier \(q_j\in[0.95,1.05]\) per heated site, **fixed throughout the entire experiment**. These multiply a common nonnegative piecewise-linear heater programme, starting and ending at zero on increasing integer knots. Source perturbations do not change the passive sink. There is no new heating during the wait. The 18 mechanical coefficients each have an independent fixed ±5% box. A drifting contact, changing electronics response, unmodeled input or subambient forcing can invalidate these bounds.

## The forward calculation

For one probe and tick \(t\), let \(K_t(\gamma)\) be the 36-vector of lagged temperature responses, one per active source at nominal strength. Its ideal cold-subtracted reading is \(K_t(\gamma)^\top q\). A positive heat semigroup and the positive 1 Hz lag filter imply each entry is nonnegative. The code obtains the vector from the exact one-second transition for linearly interpolated forcing. It filters the unit-knot impulse, sums it twice into a ramp and shifts the ramp by each known change in heater slope. This retains all heat acquired before shutdown, including lag-filter memory. At heater times, later slope changes have zero contribution.

The nominal-source absolute envelope is evaluated every second, including the heating history. Within each of 20 rate intervals it bounds the nominal prediction at every intermediate rate by endpoint interpolation with the kernel18 second-derivative remainder. Positivity allows scaling the lower envelope by 0.95 and the upper by 1.05. Disjoint measurement and prediction intervals exclude the bin.

For ratios and amplitude limits, the clock interpolation remainder must hold for **perturbed** source strengths. Let \(r_\ell\) be nominal modal rates, \(U\) the mode basis, \(S\) the nominal source vector, \(b=U^\top S\), \(w=|U|^\top S\), \(M\) the maximum heater rise and \(h\) the largest clock interval width. For the corner at node \(i\), a uniform remainder is

\[
\eta_i=\frac{h^2 M}{8(0.95)^2}\,4e^{-2}
\sum_\ell \frac{|U_{i\ell}|\,(|b_\ell|+0.05w_\ell)}{r_\ell}.
\]

For each fixed physical source the modal coefficient is constant. Differentiating \(\gamma\exp[-\gamma r_\ell s]\) twice and changing variables gives \(x(x-2)e^{-x}\). Each signed lobe has unsigned mass \(4e^{-2}\), and the common heater rise lies between 0 and \(M\). The lag filter is a nonnegative combination with total weight at most one. This proves the bound without assuming the observed temperature is monotone in rate. A numerical allowance of \(10^{-7}\) K is added.

## One-channel temporal ratios

Use the **last knot with maximal commanded temperature** as the pivot \(p\). Compare against the programme knots, integer segment midpoints, early ticks 2, 4, 8, 12, 20 and 32 before shutdown, and elapsed cooling times 0, 4, 10, 20, 35, 50, 70, 95, 120, 150, 180, 220, 260, 320, 400, 500, 620 and 760 s. No post-programme point is used until observed. The pivot is available for every release decision.

At a rate bin, let \(m_t\) and \(m_p\) be the two nominal rises averaged over the bin endpoints. Set \(a=m_p/(m_t+m_p)\), \(b=m_t/(m_t+m_p)\), with a tiny denominator floor and nonnegative numerators. These fixed public weights sum to at most one. Test \(a y_t-b y_p\) rather than dividing by a noisy reading. At endpoint \(z\), set \(v_z=a K_t(z)-b K_p(z)\). The possible ideal contrasts lie between

\[
\min_z \{v_z^\top\mathbf1-0.05\|v_z\|_1\}-\eta_i
\quad\text{and}\quad
\max_z \{v_z^\top\mathbf1+0.05\|v_z\|_1\}+\eta_i.
\]

The same source multiplies both times. Taking the absolute value **after** forming the contrast cancels common source uncertainty. The interpolation and measurement errors need at most one full allowance each because \(a+b\le1\). Discard a bin only on a contradiction. This can help when the spatial heater responses have similar shapes but the relative rise over time is sensitive to the clock.

## One-probe amplitude limit

The slowest eigenvector has one sign on the active sites. Normalize \(p_j=S_j |U_{j1}|/\sum_k S_k |U_{k1}|\). The actual first-mode amplitude relative to its nominal value is \(\alpha=p^\top q\in[0.95,1.05]\).

For one released checkpoint and one probe choose \(d>0\) as the smaller of the two endpoint nominal rises, floored at \(10^{-7}\) K. The identity \(d\alpha=K_t^\top q+(dp-K_t)^\top q\) gives

\[
\alpha \le 1+\frac{y_t+e_i+\eta_i+
\max_z\{0.05\|d p-K_t(z)\|_1-K_t(z)^\top\mathbf1\}}{d}.
\]

Here \(e_i\) is the error bound for the reading. Each inequality stands on its own. Keep the smallest upper limit seen across probes and checkpoints to date, inside the original box. No improvement is guaranteed when signal levels are small relative to thermometer errors. A late or weak reading can never loosen a previously obtained limit.

## Preserve the displacement bound

The command calculation uses the kernel18 signed spatial sums, all mechanical uncertainties, a four-second exposure mesh with a curvature remainder, an absolute infinite tail, and interpolation across the entire clock interval. It covers every exposure from \(96+0.525/128\) seconds after release onward. The separate first-mode calculation fixes \(\alpha\) at 0.95 and 1.05 while letting all other mode projections vary independently inside their source intervals. It removes only the first mode's uncertainty from those radii. The original time and clock remainders apply unchanged. Denote the two resulting bin bounds by \(L,H\).

For fixed other coefficients, clock and exposure, displacement is affine in \(\alpha\) and its norm is convex. Thus `root_box` may use \(\max(L,H)\). If the one-probe limit is \(c\), use

\[
L+\frac{c-0.95}{0.10}\max(H-L,0).
\]

This bounds the maximum over the entire remaining interval. Intersect each bound with the original command envelope and maximize over all surviving bins. Suffix maxima concern only calculated future decay of a completed programme. Measurement compatibility and amplitude limits use prefix accumulations exclusively.

## Verification status

The real-arithmetic inequalities are analytical. The implementation uses binary64 and the kernel18 numerical widening, without a formal floating-point enclosure. The `check_simple19.check(m, g)` fixture uses an independent deterministic recurrence and checks the full-source kernel, an interior rate, 1 and 3 mK bounded errors, worst mechanical loads, a distant tail point, ordering of all five bounds, and future-data isolation.

The first preflight failed at the cold tick. A reading whose exact error was −0.003 K gave a corrected rise plus the declared tolerance of \(-2.60208521\times10^{-18}\) K. Enforcing nonnegativity of the predicted lower endpoint had removed its kernel pad at zero. The absolute screen now widens the *observed* interval outward by \(10^{-12}\) K for subtraction roundoff. This only retains extra possibilities. It cannot eliminate a valid interval. The fixture itself is unchanged and passed on rerun. The traced full call took 9.27 ms on that one fixture. Diagnosis and confirmation used approximately 2.93 CPU seconds at nice 19 with single-threaded numerical libraries. No study bank, generated case or assessment record entered the diagnosis. Practical savings remain a separate question.
