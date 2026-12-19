# Signed heater bound with an optional forward thermometer screen

**Operator decision.** At each integer second after heating ends, bound the displacement caused by the previous temperature programme at the first and every later exposure. The comparison separates what can be certified from the programme alone from what the four lagged thermometers add. It never estimates the hidden terminal state or reverses a lag filter.

## API

~~~python
import kernel18

g = kernel18.prepare(m)                 # once, public cool16 setup
upper0 = kernel18.command(g, knots)     # independent of the thermometers
upper1 = kernel18.predict(g, knots, readings, baseline, error_K=.001)

# To compute both bounds in one pass
out = kernel18.predict(g, knots, readings, baseline, error_K=.001, details=True)
upper0, upper1 = out["command"], out["screened"]
surviving = out["surviving_bins"]
conflict = out["conflict"]
~~~

The two upper vectors have units nm. For a full run use `readings.shape == (1801, 4)`. For a prefix pass the rows already released, starting with tick zero. The returned length equals the supplied length. A standalone `command` call defaults to 1,801 values and accepts an optional `count`. A nonfinite reading or empty set of compatible rate intervals returns positive infinity from that tick onward. Never issue a sensor-assisted release on conflict. The command-only bound remains a separate comparator.

The four channels are SW, SE, NW, NE. `baseline` is the recorded cold reading. `error_K` is a scalar or four-vector of simultaneous bounds on **the baseline-subtracted error**, including drift in that subtraction. With a known cold zero and bounded ±1 mK readout error, use 0.001 K. If independent cold and current errors can each reach 1 mK, use 0.002 K unless a tighter difference bound is justified. A Gaussian standard deviation does not imply such a deterministic bound.

The setup must match the public 40-mode passive network, known time constants for the four 1 Hz readouts, and six mechanical load rows. The clock multiplier is common and constant throughout heating and cooling. Each heated node's source strength may differ independently from nominal by up to 5%. These strengths are fixed across time and multiply one common programme. The sink operator does not change with those perturbations. Every one of the 18 mechanical coefficients may also differ independently from nominal by 5%, with that calibration fixed over the run. There is no previous thermal memory before the cold start and no new external heating during cooling. The lag filters start at equilibrium and carry their state across the end of the programme. The forcing is piecewise linear, starts and ends at zero on integer-second knots and never goes below ambient. The default maximum programme duration is 2,048 s, adjustable at preparation.

## 1. Bound all sources and mechanical loads at a fixed clock

Let \(H\) be the end of heating, \(u(s)\) the commanded rise, \(r_j\) the nominal rates, \(\gamma\in[0.95,1.05]\) the common clock, and \(t\) elapsed time since \(H\). Every mode has a nonnegative forcing factor

\[
f_j(\gamma,t)=\gamma\int_0^H u(s)e^{-\gamma r_j(H+t-s)}\,ds.
\]

Integrate each linear segment analytically. For a segment of length \(d\) with \(x=\gamma r_jd\), the weights of its endpoints are \(d(h-w_1)\) and \(dw_1\), with \(h=(1-e^{-x})/x\) and \(w_1=(1-h)/x\). Multiply by the decay from the segment's end to the evaluation time.

Let \(S_i\ge0\) be the nominal heater strength and \(U\) the normalized modal basis. Write \(b=U^\top S\), \(w=|U|^\top S\) and \(\varepsilon=0.05\). The perturbed mode amplitude is \(b'_j=\sum_i U_{ij}S_i(1+\delta_i)\) with \(|\delta_i|\le\varepsilon\). For \(B=U^\top D\), the displacement is

\[
d(\gamma,t)=\sum_j f_j b'_j B_{j,:}(A+\Delta A),\qquad
|\Delta A|\le\varepsilon|A|.
\]

Here \(D\) maps node rises to six load contrasts and \(A\) maps contrasts to XYZ. Preserve signed cancellation before taking any absolute value. For each column \(\ell\) of the nine-column matrix \([B,\ BA]\), set \(c=\sum_j f_j b_j\ell_j\). An upper bound on \(\left|\sum_j f_j b'_j\ell_j\right|\) is

\[
|c|+\varepsilon\min\left\{
\sum_j f_j w_j|\ell_j|,\;
|c|+2w_1\left[\sum_{j>1}f_j R_j|\ell_j|-f_1|\ell_1|\right]_+
\right\},
\quad R_j=\max_{i:S_i>0}|U_{ij}/U_{i1}|.
\]

The first term inside the minimum allows each modal source error to take its worst sign independently. The second keeps cancellation across heater locations. To verify it, let \(a_i=\sum_j f_j U_{ij}\ell_j\). The exact source uncertainty is \(\varepsilon\sum_i S_i|a_i|\). The first mode is sign-definite on all active sites. Relative to its common contribution sign, any term \(a_i\) pointing the opposite way has magnitude at most \(|U_{i1}|\) times the positive part in brackets. Opposing mass increases a sum of absolute values by twice its magnitude above the signed sum. This argument includes zero first-mode loading.

Denote the resulting upper absolute loads by \(L\) for the six contrasts and \(Z\) for the three nominal XYZ components. The worst displacement norm is at most \(\|Z+\varepsilon L|A|\|_2\). Perturbations in both source and mechanics are included simultaneously.

## 2. Cover all exposure times, including the tail

The first center is \(t_*=96+0.525/128\) seconds after a release. For each clock node evaluate the previous bound on a four-second mesh from \(t_*\) through \(t_*+2048\). Define

\[
c_j=(|b_j|+\varepsilon w_j)
\left\{|B_{j,:}A|+\varepsilon |B_{j,:}|\,|A|\right\}_{2},
\]

where braces with subscript 2 denote the Euclidean norm. On a time segment of length \(d\) starting at \(a\), the norm of the vector's second derivative is bounded by \(\sum_j(\gamma r_j)^2 f_j(\gamma,a)c_j\). The error from vector linear interpolation is at most \(d^2/8\) times that quantity. The norm of any point on the chord is bounded by the chord of the endpoint norm bounds. For a wait falling inside the segment, take the larger of this chord at the requested time and at the right endpoint, then add the remainder.

Take the maximum of that partial-segment bound and every later full-segment bound. Beyond the final mesh point \(T\), use \(\sum_j f_j(\gamma,T)c_j\), which bounds all later times by positivity and decay. This construction permits nonmonotone signed motion and covers the continuous future. No future measurement enters the suffix maximum.

## 3. Cover every clock inside each bin

The default grid has 20 bins and 21 endpoints. Fixed-node checks alone would miss possible extrema. Put \(M=\max u\) and \(x=\gamma r_j(H+t-s)\). The second derivative of \(f_j\) with respect to the clock is an integral of \(x(x-2)e^{-x}u(s(x))/(\gamma^2r_j)\). Its positive and negative lobes each have unsigned area \(4e^{-2}\). Since \(0\le u\le M\), either sign is bounded by one lobe. For \(t\ge t_*+w\) a sharper bound is

\[
|\partial_\gamma^2 f_j|\le \frac{M}{0.95^2r_j}q_j^2e^{-q_j},
\qquad q_j=\max(2,\,0.95r_j(t_*+w)).
\]

For the second branch this follows by integrating the positive tail from \(q_j\) onward. For bin width \(h\), add \(h^2/8\) times the sum of these derivative bounds weighted by \(c_j\) to the larger of the two clock-endpoint bounds. This encloses every clock and every later exposure for the entire bin. The maximum over bins is the command-only result.

## 4. Screen bins using the actual lagged readings

Construct the exact nominal impulse response for each rate endpoint. At a one-second interval the modal state evolves by \(z_k=a z_{k-1}+\gamma b(w_0 u_{k-1}+w_1 u_k)\) with \(a=e^{-\gamma r}\). A unit heater knot contributes \(\gamma b w_1\) at lag zero and \(\gamma b(w_0+a w_1)a^{j-1}\) at positive lag \(j\). Project those coefficients to each corner and apply its original positive 1 Hz lag filter. Two cumulative sums give the response to the ramp \(0,1,2,\ldots\). During prediction, sum shifted copies multiplied by the heater's slope changes, including the final return to zero slope. The entire known heating programme and lag carry enter the prediction.

The same clock interpolation argument bounds the nominal lagged rise at corner \(i\). The per-bin remainder is at most

\[
\eta_i=\frac{Mh^2}{8(0.95)^2}4e^{-2}
\sum_j\frac{|b_j U_{ij}|}{r_j}.
\]

This uses the full lobe bound, since the filter includes earlier heating times. The filter coefficients are nonnegative with total mass at most one. If the endpoint predictions are \(a_i,b_i\), the nominal rise lies between \(\max(0,\min(a_i,b_i)-\eta_i)\) and \(\max(a_i,b_i)+\eta_i\).

The underlying passive operator has nonnegative off-diagonal evolution coefficients. It generates a positive heat semigroup since adding a sufficiently large diagonal constant makes the generator entrywise nonnegative and rescales its exponential by a positive scalar. Starting cold with nonnegative heat, increasing any source raises or preserves all corner responses. Thus **all** source patterns in the box lie between 0.95 times the nominal lower endpoint and 1.05 times the nominal upper endpoint. Compare those intervals to \(Y_i-Y_{i,\mathrm{cold}}\pm\mathrm{error}_i\). Eliminate a bin only on disjoint intervals at a released reading. Take the largest command bound among bins that have survived every observation so far. The true bin cannot be eliminated under the assumptions. Each tick and channel is screened separately. No shared-source sensor fit, de-lagging or use of a future reading is required.

## Limits and check

This is an analytical bound evaluated in binary64, with explicit interpolation remainders, 20 nK extra thermometer allowance, and final numerical widening by \(1+2\times10^{-10}\) plus \(2\times10^{-7}\) nm. The small numerical pads do not constitute machine-verified interval arithmetic. A clock outside the bracket, altered coupling, changed sensor lag, unaccounted drift, new heating or a violated error envelope invalidates the guarantee. A nonempty set of bins does not verify the model. When source and sensor tolerances make the clock predictions overlap, the screen can leave the command-only wait unchanged.

The owner-side `check_kernel18.check(m)` compares the forward calculation with an independent deterministic recurrence and checks an interior multiplier, spatially varying sources, bounded noise, worst mechanical coefficients, sub-mesh times, a remote tail point and causal failure on a contradictory suffix. This checker is supplied for later execution. No history or study was run during implementation. Runtime and practical benefit remain unverified.
