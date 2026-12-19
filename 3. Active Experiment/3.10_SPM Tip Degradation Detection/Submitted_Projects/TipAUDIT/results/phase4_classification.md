# Phase 4 - damage-type classification

Combined detector, streamed, alarm threshold set on the training scans. Macro-F1 over the five classes; a damaged scan without an alarm counts as predicted clean.

| Scans | Two-rule baseline | Ours | Ceiling (every alarmed scan typed correctly) |
| --- | --- | --- | --- |
| Training scans (150) | 0.40 | 0.73 | 0.86 |
| Validation scans (50) | 0.40 | 0.78 | 0.87 |

Confusion matrix, training scans (150) (rows: true type, columns: our answer):

| True type | clean | blunting | fracture | double tip | debris | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 29 | 0 | 0 | 0 | 1 | 0.72 |
| blunting | 4 | 26 | 0 | 0 | 0 | 0.90 |
| fracture | 2 | 0 | 20 | 2 | 6 | 0.73 |
| double tip | 14 | 1 | 5 | 10 | 0 | 0.47 |
| debris | 1 | 1 | 0 | 1 | 27 | 0.84 |

Confusion matrix, validation scans (50) (rows: true type, columns: our answer):

| True type | clean | blunting | fracture | double tip | debris | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| clean | 9 | 0 | 0 | 1 | 0 | 0.72 |
| blunting | 1 | 9 | 0 | 0 | 0 | 0.90 |
| fracture | 1 | 1 | 7 | 0 | 1 | 0.78 |
| double tip | 3 | 0 | 0 | 7 | 0 | 0.74 |
| debris | 1 | 0 | 1 | 1 | 7 | 0.78 |
