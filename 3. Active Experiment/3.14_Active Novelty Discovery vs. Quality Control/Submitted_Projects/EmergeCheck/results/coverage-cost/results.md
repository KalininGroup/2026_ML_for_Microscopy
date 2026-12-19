# Cost of completing discovery

Extended replay of GP + QC with Matérn 5/2 on the same 60 mixed-fault episodes from the main benchmark. Cost is measured in spectroscopy calls per episode.

| Calls available per episode | Mean discovery |
|---:|---:|
| 50 | 17.66% |
| 100 | 27.18% |
| 200 | 39.29% |
| 6,139 | 99.48% |

**58 of 60** episodes reached 100%. The last increase in mean discovery occurred at call **6,139**, **30.7 times** the 200-call budget. Each run ends when it completes discovery or reaches its maximum demonstrable coverage.

A separate evaluator replay checks each reference region for an eligible reading. The policy measures each pixel once, so a region counts as discoverable only when it contains an eligible reading for that scenario. Finished episodes contribute their final fraction to the mean. The stopping rule uses the reference regions retrospectively.

Run `python -m micnovelty coverage-cost --report-only` to redraw the figure from saved data. Run `python -m micnovelty coverage-cost --workers 8` in the benchmark environment to repeat the replay.

For example, `PTO_BEPS_3um` with seed 4145 found all 6 regions in 2,270 calls. This case is the lower median among complete episodes that required more than 200 calls.
