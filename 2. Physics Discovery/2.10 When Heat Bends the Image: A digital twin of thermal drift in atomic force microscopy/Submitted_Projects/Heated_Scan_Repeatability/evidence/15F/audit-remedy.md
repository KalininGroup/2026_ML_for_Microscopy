# Remedy 15 · What the new model adds

**The fixed integrated forecast improved on the original controls during sustained reference motion. Its advantage over the expanded control set remains unestablished.** All figures are simulated 20-second XYZ forecast windows, with a maximum of two successful windows per 272-second scan. No physical correction was executed.

## Where the improvement comes from

| Comparison at full speed | Usable windows | Difference per paid hour, integrated minus comparator | Reported paired 95% interval |
|---|---:|---:|---:|
| Fixed integrated | 1,671 / 2,560 | — | — |
| Strongest of the 24 original controls, fixed robust | 1,277 / 2,560 | +4.074 | +3.330 to +4.756 |
| Strongest of all 30 controls, fixed uncoupled | 1,639 / 2,560 | +0.331 | −0.093 to +0.765 |
| Fixed broad Z error model | 1,582 / 2,560 | +0.920 | +0.300 to +1.530 |

The uncoupled control keeps the same displacement and rate uncertainty, removing their added cross-covariance. It recovers 362 of the 394 additional successes over the original robust method. Coupling contributes a net −3 at the first question and +35 at the second. This falls short of the registered gain of 0.50 windows/h and positive lower endpoint.

Against the fixed robust control, the four contributions to the 394-window gain are +217 on a ramp, +199 on a ramp with lag, −13 on a reversing sweep and −9 on a sweep with lag. All four integrated success fractions fall below 80%. Against the strongest current control for each ramp, the gains are +0.786 and +0.290/h with intervals crossing zero. On the lagged sweep the integrated and model-average methods tie at 481/640 despite 38 wins and 38 losses. On visit-centered motion, position-only leads by 1.406/h.

## Boundaries and timing

- At half speed the gain is +4.570/h over the best original control but +0.455/h against broad Z error (−0.352 to +1.055). The registered half-speed extension fails.
- On quiet inputs integrated loses 0.358/h to the slip model (−0.676 to −0.193). Seven of 12 family-by-condition-by-reference harm limits fail, including all six transfer-holder cells. The largest is 9 newly harmed holders of 160 on clean transfer versus the slip model, with a 9.61% upper limit. Under the registered 10% prevalence scenario the gain against the expanded menu is −0.227/h. Prevalence is hypothetical.
- Giving the warning an immediate switching role improves on deferred switching by 1.375/h (133 additional first-window successes). The two alternatives both have 807 second-window successes. The immediate switch trails unconditional integrated by 0.310/h (−0.548 to −0.083). Its quiet harm limits pass. It still misses stress protection.
- The fixed clock's +1.148/h over conditional integrated arises entirely on the 75/320 holders with a 144 s announcement (+4.897/h there). The other 245 have identical yields. This contrasts fixed forecast questions, not the earlier warning objective.
- All archived forecast counts are valid. Peak reported software time was 12.35 ms against 100 ms. The protocol permits readings strictly before seconds 179 and 241, a 0.10 s issue allowance, and 2 s response. The two forecast windows start at rows 65 and 111 and each scores 2,107 planned exposure centers. These timings do not establish hardware latency.
- Of 510 affected windows per full-speed law, only 89, 151, 96 and 152 retained the paired Z-command discrepancy within 0.20 nm, in ramp, sweep, lagged ramp and lagged sweep order. Requiring both paired forecasts usable as well gives 77, 128, 85 and 130. These are markers of resistance to injected disturbances, not measured image fidelity or saved scans.

## Audit limits

The independent unit is one of 320 holders, split evenly between original severe-late and transfer-early settings. The same holders contribute both questions under every matched counterfactual. The 230,400 scores across controls and conditions are repeated assessments. The strongest original comparison uses the unchanged 13D controls on the new matched panel. No earlier test population was pooled.

The aggregate verifier checked the signed CSV hash chain, pooled rates, original and expanded comparator identities, all primary and advisory point contrasts, paired count identities, exact harm bounds, availability and timing maxima. Receipt. Reported bootstrap intervals come from the archived CSVs. No individual observations, binary prediction or truth arrays were opened, and no new simulation, fitting or bootstrap was performed. This review cannot independently establish the upstream input split, absence of implementation leakage or actual actuation.
