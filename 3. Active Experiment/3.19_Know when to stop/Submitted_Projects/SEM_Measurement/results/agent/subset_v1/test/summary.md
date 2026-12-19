# Agent · subset_v1 · test

| run | reps | U@0.1 mean [min, max] | coverage | accepted MAE | wrong stops | cost (C) | USD | change vs full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| claude-opus-5-5__lam0.1__full | 3 | +0.42 [+0.33, +0.53] | 0.76 | 2.12 | 0.08 | 1.11 | 5.79 |  |
| claude-opus-5-5__lam0.1__no_literature | 3 | +0.33 [+0.21, +0.42] | 0.78 | 2.25 | 0.11 | 1.17 | 5.81 | action 10%, views 25% |
| claude-opus-5-5__lam0.1__no_metadata | 3 | +0.26 [+0.26, +0.28] | 0.74 | 2.73 | 0.15 | 0.36 | 3.74 | action 19%, views 89% |
| claude-opus-5-5__lam0.1__no_vision | 3 | +0.44 [+0.39, +0.46] | 0.58 | 2.06 | 0.01 | 1.24 | 4.37 | action 19%, views 38% |
| claude-sonnet-5-5__lam0.1__full | 3 | +0.41 [+0.38, +0.46] | 0.61 | 2.08 | 0.03 | 1.01 | 1.83 |  |

Pre-registered bar (max. non-LLM rule @0.1): **+0.34**

| control (llm_subset) | U@0.1 |
|---|---:|
| always_low | -0.20 |
| always_high | +0.44 |
| calibrated_rule@0.1 | +0.34 |
| rule_policy@0.1 | +0.18 |
| random_matched@0.1 | +0.14 |
| oracle_view | +0.80 |
| high_gate@0.67 (POST HOC, designed after seeing test) | +0.49 |
