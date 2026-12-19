# POST HOC robustness of `high_gate@2/3` vs `always_high` (2026-12-17)

Written after an external review, from saved per-episode results only (no training, no API). Utility at λ = 0.1, macro over specimens unless noted. Not pre-registered.

## Gap, bootstrap and counts

| set | n | high_gate | always_high | gap | 95 % CI (regions) | P(gap ≤ 0) | wrong stops avoided | correct rejected | gap without VEGA3 |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| round1 (llm_subset) | 48 | +0.49 | +0.44 | +0.04 | [-0.17, +0.27] | 0.41 | 6 | 10 | -0.06 |
| round2 (round2_subset) | 48 | +0.40 | +0.32 | +0.08 | [-0.19, +0.38] | 0.31 | 7 | 10 | -0.01 |
| all shifted (496) | 496 | +0.43 | +0.25 | +0.18 | [+0.05, +0.29] | 0.00 | 88 | 88 | +0.02 |

## Wrong-stop penalty

| set | penalty | high_gate | always_high | gap |
|---|---:|---:|---:|---:|
| round1 (llm_subset) | −1 | +0.51 | +0.59 | -0.08 |
| round1 (llm_subset) | −2 | +0.49 | +0.44 | +0.04 |
| round1 (llm_subset) | −3 | +0.47 | +0.30 | +0.17 |
| round2 (round2_subset) | −1 | +0.45 | +0.51 | -0.06 |
| round2 (round2_subset) | −2 | +0.40 | +0.32 | +0.08 |
| round2 (round2_subset) | −3 | +0.36 | +0.13 | +0.23 |
| all shifted (496) | −1 | +0.46 | +0.46 | +0.00 |
| all shifted (496) | −2 | +0.43 | +0.25 | +0.18 |
| all shifted (496) | −3 | +0.39 | +0.04 | +0.35 |

## Per microscope (mean over episodes, not macro)

| set | microscope | n | always_high | high_gate | always_high wrong-stop rate | high_gate coverage | wrong stops avoided | correct rejected |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| round1 (llm_subset) | Helios G4 PFIB CXe | 15 | +0.69 | +0.69 | 7% | 100% | 0 | 0 |
| round1 (llm_subset) | Helios NanoLab | 8 | +0.90 | +0.77 | 0% | 88% | 0 | 1 |
| round1 (llm_subset) | VEGA3 XMH | 12 | -0.10 | +0.23 | 33% | 33% | 4 | 4 |
| round1 (llm_subset) | Zeiss Gemini | 13 | +0.38 | +0.31 | 15% | 46% | 2 | 5 |
| round2 (round2_subset) | Helios G4 PFIB CXe | 10 | +0.89 | +0.89 | 0% | 100% | 0 | 0 |
| round2 (round2_subset) | Helios NanoLab | 11 | +0.62 | +0.53 | 9% | 91% | 0 | 1 |
| round2 (round2_subset) | VEGA3 XMH | 13 | -0.26 | +0.05 | 38% | 38% | 4 | 4 |
| round2 (round2_subset) | Zeiss Gemini | 14 | +0.21 | +0.28 | 21% | 43% | 3 | 5 |
| all shifted (496) | Helios G4 PFIB CXe | 132 | +0.71 | +0.75 | 6% | 92% | 5 | 5 |
| all shifted (496) | Helios NanoLab | 96 | +0.68 | +0.65 | 7% | 84% | 4 | 11 |
| all shifted (496) | VEGA3 XMH | 128 | -0.63 | +0.01 | 51% | 27% | 58 | 35 |
| all shifted (496) | Zeiss Gemini | 140 | +0.31 | +0.35 | 18% | 59% | 21 | 37 |

## Does vision change the agent's actions? (Opus, round 1, 3 reps each)

- Action disagreement between repetitions of `full`: 8%
- `full` vs `no_vision`: 19%
- `full` vs `no_literature`: 9%
- `full` vs `no_metadata`: 19%
- Wrong-stop rate (fraction of all episodes): full 8%, no_vision 1%, no_literature 11%, no_metadata 15%
