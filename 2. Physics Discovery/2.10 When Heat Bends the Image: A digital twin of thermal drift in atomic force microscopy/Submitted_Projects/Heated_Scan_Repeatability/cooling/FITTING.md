# Study 16 release comparators

Both scores estimate residual peak displacement in nm. Smaller values favor an earlier release. They are **empirical predictors** and require separate unsafe-prefix calibration. The module does not set a cutoff, declare a scan safe, or perform any operation on an instrument.

## API

~~~python
import features16

# Every setup record is a tuple. The iterable is consumed once.
model = features16.fit(m, setup_records)

# Compute the nominal path with the public model, never a held-out device.
nominal = rescan15.predict(m, knots, readings, baseline)["nominal"]
scores = features16.predict(m, knots, readings, baseline, model, nominal=nominal)
ridge_nm = scores["ridge16"]
physics_nm = scores["physics16"]
~~~

- `m` is the public dictionary from `rescan15.setup()`. Only nominal modes `r`, `b`, `U`, corner indices `ids` and the mechanical map `n.P` enter. Sensor lags are 1.2, 1.9, 2.6 and 3.3 s in SW, SE, NW, NE order.
- `setup_records` yields `(knots, readings, baseline, peak_path, nominal_path)`. Only the first call uses measured or simulated setup labels `peak_path`. Provide one nonnegative nm value for each setup tick. Neither calibration labels nor assessment labels belong in `predict`.
- `knots` is the completed time and rise programme with shape `(k,2)`. Times in seconds increase from zero to a whole second. The heating command starts and ends at zero. Cooling after the final knot is unforced.
- `readings` has shape `(n,4)`, normally `(1801,4)`. It starts at the instant the heater programme ends, with 1 s spacing. A prefix of 1 to 1,801 ticks is accepted. `baseline` is the four-channel cold reading, shape `(4,)`, in the same temperature units. Inputs must be finite.
- Pass the public `nominal_path` in both setup and prediction for Study 16. It is the nominal peak sequence from the same public calculation shown above. A four-item setup tuple and `nominal=None` are supported for a different convention using the nominal first exposure at \(96+0.525/128\) s after release. This fallback can differ from a full-raster maximum if the displacement norm is nonmonotone. Do not mix conventions.
- `model` contains `coef`, `intercept` and `histories` as numeric arrays. `predict` returns a dictionary in `SCORES = ("ridge16", "physics16")` order with two arrays of shape `(n,)`. Apply separately calibrated release cutoffs and charge never-released histories in the caller.

## Common inputs and comparison

The public model generates all four lagged corner rises at the nominal rate multiplier and at 0.95 and 1.05. For channel \(i\) at tick \(t\), form

\[
r_i(t)=\log(Y_i(t)-Y_{i,\mathrm{cold}})-\log T_{i,\mathrm{nom}}(t),\qquad
\Delta_h r_i(t)=r_i(t)-r_i(\max(0,t-h)).
\]

For \(h=30,60\) s each difference is \(h\) times a trailing log-rate estimate with the history padded by the tick-zero value. No centered window or future reading is used. Logs have a numerical floor of \(10^{-10}\) in the stated units. The output is the public nominal peak \(P\) times a correction factor limited to [0.25, 4]. The limit controls extrapolation and confers no safety guarantee.

**ridge16.** The 13 predictors are \(\log P\), the four \(r_i\), and their eight trailing differences. Fit a standardized ridge regression with a free intercept and penalty 0.01 to \(\log(P_{\mathrm{setup}}/P)\). Each history receives equal total weight. Within it, weights are proportional to \(\exp[-(\log P/0.8)^2/2]\), concentrating accuracy near the public 1 nm operating criterion. The weights use only the public programme and nominal model. Fitting accumulates first and second moments and retains no setup histories.

**physics16.** Use the same temperature deviations and trailing differences with no setup labels. Approximate \(r_i\approx a+s_i d\), where \(a\) absorbs a common source gain, \(d\) is the fractional cooling-rate perturbation, and \(s_i\) is the nominal log-temperature sensitivity from the symmetric ±5% rate perturbations. Estimate \(d\) by least squares on channel-centered deviations and both trailing differences, with penalty \(0.01d^2\) and \(|d|\le0.05\). The log correction is \(\bar r+(s_P-\bar s)d\), where \(s_P\) is the corresponding log sensitivity of the first-exposure displacement norm. A spatially varying source, sensor drift, different lag or unknown mechanical map can defeat this approximation. It cannot identify a mechanical load change invisible to the thermometers.

## Causality and computation

The one-second transition under linear forcing is \(z_j=\alpha z_{j-1}+b(w_0 u_{j-1}+w_1 u_j)\). The unit-knot kernel has coefficient \(bw_1\) at zero and \(b(w_0+\alpha w_1)\alpha^{j-1}\) at positive lag \(j\). Applying the separate sensor lags and modal XYZ projections once gives a reusable public response. Only the **already completed heater programme** is convolved. Circular wrap affects indices strictly earlier than the terminal knot. Only the terminal and later indices are kept. Measured thermometer histories never enter the convolution. The optional trailing features at a tick use data through that tick only.

The single cached response for the standard programme range occupies 516,432 numeric bytes in memory. No file is opened by the predictor. The learned model contains 120 numeric bytes.

`check_features16.py` uses a deterministic algebraic fixture with 40 positive modes. It checks the public convolution against an independent recurrence, constant gain recovery, trailing indices, suffix perturbations and prefix equality. The maximum recurrence discrepancy was \(4.36\times10^{-14}\) or less. The tested prefix discrepancy was zero. After warming the public kernel, 24 full two-score calls averaged 0.516 ms with a 0.646 ms 95th percentile on one thread. These timings exclude the caller's existing public nominal calculation. No study inputs, draws, pilot or assessment were used. Release time, reliability and the value added by learning remain untested here.
