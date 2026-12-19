# Dataset summary

| trace | steps | unique selected positions | unique offered positions | mean step distance (px) | score values | selected-index counts (0–19) |
|---|---|---|---|---|---|---|
| gpt_decision_trace_0 | 100 | 100 | 1968 | 127.4 | — | 1 2 4 3 3 9 3 4 4 3 9 6 6 6 6 10 4 5 4 8 |
| gpt_decision_trace_1 | 100 | 98 | 1968 | 140.2 | — | 5 8 6 3 0 8 5 0 0 4 3 4 3 5 10 6 7 11 9 3 |
| gpt_decision_trace_2 | 100 | 100 | 1965 | 125.0 | — | 8 2 4 4 3 6 5 1 4 4 6 4 3 7 4 11 6 7 6 5 |
| simulated_decision_trace_0 | 100 | 99 | 1968 | 78.3 | 1 | 6 6 5 5 6 6 6 6 2 3 3 9 6 6 5 3 2 4 4 7 |
| simulated_decision_trace_1 | 100 | 99 | 1968 | 94.4 | 1 | 4 4 5 9 2 6 7 4 7 6 6 4 2 4 8 4 6 4 3 5 |
| simulated_decision_trace_2 | 100 | 99 | 1968 | 116.3 | 1 | 7 5 4 6 1 4 2 4 3 4 7 7 3 9 6 7 6 2 8 5 |
| simulated_decision_trace_3 | 100 | 100 | 1968 | 132.2 | 1 | 4 5 7 9 5 8 5 13 4 2 5 2 5 0 6 4 4 5 6 1 |
| simulated_decision_trace_4 | 100 | 99 | 1968 | 105.2 | 1 | 5 2 5 3 3 4 6 7 7 3 8 7 3 3 4 11 7 5 5 2 |
| simulated_decision_trace_5 | 100 | 99 | 1968 | 88.4 | 1 | 4 10 1 6 5 9 2 8 3 4 9 2 2 4 5 4 4 4 4 10 |
| simulated_decision_trace_6 | 100 | 100 | 1968 | 128.5 | 1 | 3 7 4 9 2 4 4 5 3 5 5 3 7 1 5 5 10 4 9 5 |

- Identical candidate sets at every step: gpt_decision_trace_0, gpt_decision_trace_1, simulated_decision_trace_0, simulated_decision_trace_1, simulated_decision_trace_2, simulated_decision_trace_3, simulated_decision_trace_4, simulated_decision_trace_5, simulated_decision_trace_6.
- Every candidate patch is an exact 20×20 crop of the min-max normalized Amplitude2 image.
- `position` in the traces = (col + 10, row + 10) of the patch's top-left corner (its centre).
- Candidate locations: `candidates/candidate_positions.csv`.
