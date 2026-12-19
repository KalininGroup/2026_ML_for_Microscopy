# 19C independent evidence check

**Retain the simpler four-probe controller for this modeled decision.** On the primary 512 histories it saved 4.141 seconds per repeat over the previous 18N rule, with a paired 95% interval of 3.963 to 4.311 seconds. Its advantage was 0.01663 valid repeats per hour [0.01576, 0.01754] including heating, wait and the 256-second scan. Adding the joint source and clock fit advanced just two starts by one second each. The new 18-report schedule also missed its timing target.

## How much did the joint calculation add?

Both arms could use four 1 Hz thermometer histories from the cold baseline. The control took the earliest protected start from 18N and the simpler physical rules. The nominee added the joint bound. Taking a minimum ensures it can tie or improve. The registered question concerned the size of that improvement.

| Panel | Histories | Control mean wait, s | Mean seconds saved by adding joint bound [paired 95%] | Earlier starts |
|---|---:|---:|---:|---:|
| Regular 1 mK, primary | 512 | 298.252 | 0.0039 [0, 0.0098] | 2 |
| Regular 3 mK | 512 | 299.539 | 0.0020 [0, 0.0059] | 1 |
| Irregular 1 mK | 256 | 353.387 | 0 [0, 0] | 0 |
| Irregular 3 mK | 256 | 357.848 | 0.1055 [0.0586, 0.1680] | 20 |

The primary lower endpoints were both zero. The protocol required more than 2 seconds saved and a positive gain in valid repeats per hour. Observed gain was 0.000016 repeats per hour [0, 0.000040]. Against the single-pivot rule alone the nominee saved 0.0176 seconds on average. Used alone the joint bound required a mean wait of 305.479 seconds. Crediting the joint fit with the full 4.145-second advantage over 18N would be misleading.

## What if transmission is restricted?

The reference here is the earliest protected start a fully informed observer could compute, including every sparse rule. It averaged 2,758.16 reported scalar values on the primary panel. The threshold required an upper interval endpoint below 2 seconds of extra wait and a 95th percentile of at most 5 seconds.

| Primary schedule | Mean values reported | Mean extra wait, s [paired 95%] | 95th percentile, s | Worst, s | Over 5 s |
|---|---:|---:|---:|---:|---:|
| New SE and NE | 18 | 13.586 [12.924, 14.248] | 27 | 39 | 418/512 |
| New NE only | 9 | 14.213 [13.537, 14.896] | 28 | 41 | 423/512 |
| New four-probe | 36 | 10.646 [10.025, 11.264] | 24 | 34 | 353/512 |
| Earlier SE and NE cooling schedule | 17.28 | 4.531 [4.365, 4.695] | 8 | 11 | 160/512 |

With an 18-value cap the earlier cooling schedule was faster by 9.055 seconds [8.443, 9.680] on the primary panel. The order reversed under irregular 3 mK drift, where the new pair gained 1.367 seconds [0.672, 2.039] over the earlier pair but still averaged 5.387 seconds behind full information. No sparse schedule met both timing criteria in any panel. All filters still ran at 1 Hz. Transmission counts include the initial cold readings and say nothing about hardware or energy savings.

## What the verification establishes

- The sealed records cover 768 simulated instrument histories used twice with different error patterns. The audit reproduced 14 policies' charges, 60 comparisons, 10,000 paired whole-history bootstrap draws per panel, and both decisions. Only regular 1 mK was primary. The stress checks reuse histories and the error waveforms are prescribed.
- No early, failed, deferred or contradictory release was recorded. The independently reconstructed peak motion differed from the archived value by at most 1.27 × 10⁻¹³ nm. All 21,504 stored release bounds exceeded the independent all-later support for the recorded thermal states and all allowed mechanical coefficients by at least 0.00821 nm. This checks the realized states. It leaves the continuous set of possible thermal histories to the controller's mathematical assumptions. Recorded computation for all methods took at most 0.131 s per history on this host. Hardware latency and commissioning time remain unmeasured.
- Alternative thermal histories strengthened the earliest possible release on 88 of the first 96 irregular 3 mK cases. All 249,076 corresponding temperature constraints were independently satisfied. The smallest slack was 2.09 × 10⁻¹¹ K. At the disputed earlier second each allowed mechanical alternative exceeded 1 nm by at least 8.59 × 10⁻⁶ nm. No other panel supplied a stronger alternative.
- Across those 96 cases the stronger lower limits removed 98 of the original 786 seconds between the mechanical lower limit and the nominee. A remaining gap of 688 seconds precludes an optimality claim. This argument assumes arbitrary errors inside a simultaneous ±3 mK tube. Knowledge of the exact error waveform could exclude the alternatives. The independent cross-check uses floating-point arithmetic.

[Verification method](METHODS.md) · [Signed input digests and audit receipt](receipt.json) · [Accepted alternatives](witness_checks.csv)
