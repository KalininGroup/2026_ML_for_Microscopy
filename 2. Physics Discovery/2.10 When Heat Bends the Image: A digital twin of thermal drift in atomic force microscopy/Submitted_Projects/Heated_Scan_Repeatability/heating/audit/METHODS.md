# How to interpret the 19C verification

## Two different decisions

A controller sees the prescribed heater programme and released readings. The primary comparator is the earliest release on each history from the preceding 18N rule and the new simple controls, including the same-probe hot-pivot method. The nominee adds the joint source and clock enclosure to that control. It can only improve or tie an eligible minimum. The practical question is whether its incremental gain clears the prespecified two-second and throughput margins.

The communication comparator is stronger. An operator receiving every thermometer report could also apply all the sparse rules. The comparison therefore uses the earliest release from the primary nominee and all four sparse options, case by case. The nominal sparse candidate is the SE and NE pair. Its mean extra wait must have a 97.5th percentile of the paired bootstrap below two seconds and a nearest-rank 95th percentile of individual deficits at most five seconds. A zero-error check remains required.

## Time, access and costs

All thermometers keep their internal 1 Hz filter state throughout heating and cooling. The new sparse rule receives at most eight scheduled reports per selected channel plus one cold baseline per channel. The schedule uses the last heater maximum and final programme time. The programme must be known in advance for selective transmission, or the readings must be buffered locally. A reduction in reported scalar values does not establish fewer physical measurements, lower energy or lower equipment costs.

At elapsed wait zero the full joint method can use the entire completed heating history. At wait 64 it can also use the subsequent readings through that tick. No early bound may depend on that second prefix. The sparse version receives the reports due by each update and uses its own released readings for the older probe fallback. The no-sensor command bound remains available without consulting hidden truth. Batch timings are numerical diagnostics. They are distinct from the billed cycle duration, which includes all prior heating, the extra wait up to 1,800 s and a 256 s repeat slot for every attempt.

## Independent reconstruction

The checker builds the 40-node conductance matrix directly from the stated edges, solves its generalized symmetric eigenproblem, integrates each known linear heating segment, and calculates the carried lagged sensors. It checks the terminal state again by integration by parts. The physical motion is evaluated in the original shared frame at the first exposure, 96.0041015625 s after restart. A signed derivative test must establish that all later realized displacement norms are smaller.

For the six thermal contrasts g at an exposure and nominal mechanical matrix A, the maximum norm across the 18 independent ±5% coefficients is ‖ |g A| + 0.05 |g| |A| ‖₂. The checker also evaluates all modal partial sums in ascending decay-rate order. Their largest support is a sufficient upper bound at every later exposure by summation by parts. This checks the reported issue bounds for each recorded thermal state and all admissible mechanics. It does not exhaust the continuum of unknown thermal states consistent with a reading.

## Lower witnesses

The linear programs choose possible counterexamples. An optimizer status is never evidence by itself. For every accepted alternative the independent checker reconstructs the signed first-exposure response and compares the alternative thermometer prediction with the entire supplied prefix. The saved outward-rounded calculation must also have passed both one-sided error limits.

A true alternative that agrees through the full release agrees through every shorter prefix too. A violation at integer wait w therefore excludes all earlier starts under an all-later promise, including earlier releases based only on a subset of those readings. This argument requires a simultaneous absolute error tube after baseline subtraction. It does not hold automatically if the error follows a known fixed waveform. An unsuccessful search leaves the earlier mechanical lower bound unchanged. It cannot establish optimality.

The reconstruction is independent floating-point arithmetic checking the archived bounds. It is not a directed-rounding proof of the thermal operator or its applicability to a real instrument. Perturbation panels reuse the same histories. Interpret uncertainty per panel and do not pool repeated histories as independent apparatuses.
