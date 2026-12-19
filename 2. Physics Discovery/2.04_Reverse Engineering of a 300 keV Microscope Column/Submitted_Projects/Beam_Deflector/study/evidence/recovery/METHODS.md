# Reproducibility and scope of the 63-instrument comparison

## Instruments and inputs

This is an internal assessment of the [public L3 calibration challenge](https://github.com/christophys/MLM3_Challenges/tree/a0e4aeb06f9b2c3afc5e7696eb58410f3ee73bab/titan_column_L3) with the pinned [EDMORE practice simulator and evaluator](https://github.com/ben-mengz/EDMORE/tree/324595b30937f25ed0a83df09bc4f7fa627252bd/vendor/talos-twin/tem_twin3/column_oracle). The challenge is by Christoph Koch, Manish Kumar and Meng Zhao. Retain the dependency licenses, notices and modification disclosures with any later software release. Automated coding agents contributed to design, execution, analysis and documentation.

Two independent reviews checked the available local usage history, declarations, fixture assignments, prior reservations and cross-level exclusions. All 63 eligible practice identifiers in the resulting pool were included. A planned 40-instrument subset was superseded before selection. Hash ordering set worker assignment only. The pool was restricted by provenance and is not a randomized sample of the organizers' hidden population. Independence beyond the available history cannot be established.

Each instrument used a fresh public practice service on numeric loopback with the original public HTTP handler and an added recorder of permitted requests and responses. The exact patched launcher, original immutable source and bundled training-only calibration basis were used. No new fitting to the panel was allowed. The comparative replay used the same measurement records, verified command order and independent final charge. Every candidate estimate, positive SD and identification label had to agree with the actual client output before grading.

Every instrument cost 102 images at 130 µs each and binning four, at 0.5 unit per virtual image. Total acquisition was 6,426 images, 3,213 metered units, 0.83538 s integrated virtual exposure. All eight arms used the same data. Replay did not acquire more images. The alternatives are matched offline controls. Their incremental CPU times do not imply end-to-end deployment speeds. The independent final receipt explicitly checks both image count and budget, separately from the launcher's own status message.

## Frozen alternatives

| Table key | Optional gun correction | Relative radial residual scale | Extra gun-current term |
|---|---|---:|---|
| original | Earlier joint and source-adjusted prediction | Earlier fit | Earlier fit |
| distance | Fitted displacement only | 0.5 | Automatic |
| no_current | Fitted displacement and radius | 0.5 | Off |
| full | Fitted displacement and radius | 0.5 | Automatic |
| physical_match | No fitted radial offset | 0.5 | Automatic |
| static_match | Fitted per-view constant | 0.5 | Automatic |
| physics | No fitted radial offset | 4 | Automatic |
| static | Fitted per-view constant | 1 | Automatic |

All models use the same previously calibrated source inference, including current information. Optional fits have their own frozen width models. Under the automatic screen the full method used the extra current information in 48 of 63 cases. Only the gun deflector's height, gain and rotation can be revised. If source support or optional fitting fails, retain the original prediction and count the failure. A shared underlying failure can remain visible in diagnostics even when recovered by the optional step. This comparison does not isolate the value of using any learning at all.

## Scoring and uncertainty

The official scoring routine was checked against independent arithmetic for 63 × 8 × 52 = 26,208 property evaluations. For absolute error e and reported SD s in prior units the accuracy is max(0, 1−e) and the interval component is 1/(1+s+10 max(0,e−2s)). The numeric score is 60% mean accuracy and 40% mean interval component. The organizer also asks for identification classes. The categories use **one** reported SD divided by the prior SD, with cutoffs at 0.1 and 0.5. They are judged separately. The false-precision diagnostic described in [the results](README.md) instead uses **two** reported SDs.

Paired intervals in the comparison table are descriptive 2.5th and 97.5th percentiles from 100,000 paired resamples of whole instruments with seed 196262316241. For each best-control metric the most favorable of seven competitors was selected again on each draw. These intervals condition on the fitted models and available practice population. There is no multiplicity-adjusted claim about all coordinates. In contrasts.csv, positive values favor the full method. In paired_triples.csv, the difference is comparator minus full. Numeric differences no larger than 10⁻¹² in magnitude count as ties.

The predeclared primary required at least 0.0005 mean gain over distance and positive lower endpoints for score gain and height-error reduction. This passed. Extra current needed positive lower limits for both versus no_current. It failed. Preference across all eight further required a positive lower score gain versus the best rival and no newly false tight property, lost whole-column coverage, new correction failure or new height miss above 5 mm relative to distance. The best-rival lower limit was negative and one newly false tight property occurred. Overall preference therefore failed.

## Interruption and custody

The initiating supervisor was interrupted after its last count of 54 completed comparisons. Six separately running workers completed their original work. The private review verified six terminal files, the full 63 acquisition and forecast chains, all final client/server status records and the original eligibility and solver fingerprints. A separate supervisor-only recovery created the missing global receipt and meter. No measurements, estimates or study identities were regenerated. The original supervisor's exit status and exact CPU time are unavailable.

The verified six-lane CPU total was 10,100.01 s. The conservative charge was 12,476.01 s, adding 2,376 s for the unmeasured parent, full elapsed time through recovery and overhead. The first grading invocation then lacked the dependency location and stopped during import, before saving any label, score or result. Both empty output directories and the error record were preserved. Two reviewers approved a new isolated working location with the same 17 pinned source files, exact forecast tree and explicit dependency roots. The unchanged grader ran there using identical inputs. Staging, grading and cleanup checks consumed 82.87 CPU s. With an extra 30 seconds for the failed import and audits the conservative total was 12,588.88 CPU s under the 15,600-second ceiling. The grade closed at 17:17:58 Denver on 16 December 2026.

The [manifest](manifest.json) identifies the hashed source, candidate launcher and archive, recovery, forecast, environment amendment, terminal receipt and nine aggregate files. The [terminal receipt](complete.sha256) contains hashes for withheld private artifacts as well as the aggregate manifest. It is retained to authenticate the latter. Only the [aggregate manifest](aggregate.sha256) has all referenced files in this directory. The [verifier](verify.py) checks their integrity and arithmetic. A full rerun needs separately cleared simulator subjects and study records. None of the 63 subjects can be treated as an unused validation cohort in a later study.
