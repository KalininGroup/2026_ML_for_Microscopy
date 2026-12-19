# 21R independent decision audit

**Keep the physical restart rule for unfamiliar holders.** The learned forecast passed the nominal 1% risk check in simulation. Its advantage over the strongest equally calibrated alternative fell far short of two seconds, its throughput advantage was uncertain, and three of four transfer conditions exceeded 1% observed failures.

## What learning added

The strict physical rule releases only when its upper bound reaches 1 nm. The calibrated thermal rule uses that same bound as a score and permits an earlier release. All four calibrated methods can also release when the strict rule passes. Each gets the same four thermometer streams. For a fair estimate of what learning contributed, compare ridge with the calibrated alternatives.

| Regular 1 mK, 1,024 holders | Mean wait, s | Early starts | Upper risk, 95% | Valid first repeats/h |
|---|---:|---:|---:|---:|
| Strict physics | 294.535 | 0 | 0.292% | 3.83351 |
| Ridge | 287.262 | 2 | 0.614% | 3.85589 |
| Calibrated thermal bound | 287.466 | 2 | 0.614% | 3.85504 |
| Cooling rate and heater history | 291.813 | 0 | 0.292% | 3.84466 |
| Northeast thermometer | 291.989 | 4 | 0.892% | 3.82892 |

- Against strict physics, ridge saved 7.273 seconds [7.179, 7.367] and increased valid first repeats per hour by 0.0224 [0.0109, 0.0302]. Each of the two early starts missed by one second.
- The calibrated thermal rule was both fastest and highest-yielding among the controls. Ridge saved **0.204 seconds [0.116, 0.292]** and gained **0.00084 valid first repeats/h [−0.01424, 0.01505]** with rival reselection. Each rule had two failures, with no overlap between the affected holders. Ridge started earlier on 441, tied on 245 and started later on 338.
- At regular 3 mK, ridge took **5.706 seconds longer [5.535, 5.870]** and lost 0.02339 valid first repeats/h [0.00844, 0.03837] against the strongest controls. Ridge and calibrated thermal each failed on 3 of 1,024 holders. For each, the one-sided 95% upper limit was 0.755%.

## When a faster decision loses useful scans

The same 384 shifted holders were tested separately under each constant offset after cold subtraction. The table counts early starts beyond the 1 nm criterion. A single condition above 1% observed failures vetoes transfer. There were no deferrals or conflicts.

| Method | +1 mK | −1 mK | +3 mK | −3 mK |
|---|---:|---:|---:|---:|
| Strict physics | 0 | 0 | 0 | 0 |
| Ridge | 0 | 184 | 67 | 96 |
| Calibrated thermal bound | 97 | 97 | 91 | 102 |
| Cooling rate and heater history | 0 | 13 | 0 | 96 |
| Northeast thermometer | 0 | 91 | 0 | 93 |

At −1 mK the learned decision shortened the average wait by 9.771 seconds relative to strict physics. It also cut valid first repeats from **3.838 to 2.020 per hour**. Changing only the sign to +1 mK removed all 184 ridge failures. The calibrated thermal rule failed on the same 97 holders at both signs. Offset sensitivity therefore explains part of the transfer problem. Differences between regular and shifted panels also include heating schedules, clock rates and mechanical responses.

For a holder with uncertain transfer, retain the strict rule and its stated model and calibration requirements. No calibrated shortcut stayed within 1% across these stress conditions. These are simulations. The stress frequencies do not estimate failure rates on real instruments.

[Audit method](METHODS.md) · [Machine-readable decisions and costs](receipt.json) · [Independent score check](scores.json)
