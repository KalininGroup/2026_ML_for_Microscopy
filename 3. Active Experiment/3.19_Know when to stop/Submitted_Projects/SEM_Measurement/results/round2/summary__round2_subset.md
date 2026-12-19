# Round 2 · round2_subset · subset_v1 · U@0.1 macro per specimen

| policy | U@0.1 | coverage | wrong stops | cost (C) |
|---|---:|---:|---:|---:|
| claude_design_lit | +0.24 [+0.13, +0.44] | 0.65 | 10% | 1.15 |
| claude_design_nolit | +0.24 [+0.19, +0.30] | 0.61 | 9% | 1.02 |
| always_low | -0.26 | 1.00 | 42% | 0.08 |
| always_high | +0.32 | 1.00 | 19% | 1.16 |
| calibrated_rule@0.1 | -0.06 | 0.54 | 17% | 0.98 |
| rule_policy@0.1 | +0.22 | 0.88 | 19% | 0.95 |
| oracle_view | +0.73 | 1.00 | 6% | 0.80 |
| training_mean | -1.51 | 1.00 | 83% | 0.08 |
| random_up@0.5 | +0.06 [-0.12, +0.29] | 1.00 | 29% | 0.60 |
| random_matched@0.1 | +0.04 [-0.10, +0.19] | 1.00 | 28% | 1.10 |
| high_gate@2/3 (designed after round 1; fixed before round 2) | +0.40 | 0.65 | 4% | 1.16 |
| agent_v1_frozen_sonnet | +0.14 [+0.05, +0.23] | 0.64 | 13% | 1.01 |
