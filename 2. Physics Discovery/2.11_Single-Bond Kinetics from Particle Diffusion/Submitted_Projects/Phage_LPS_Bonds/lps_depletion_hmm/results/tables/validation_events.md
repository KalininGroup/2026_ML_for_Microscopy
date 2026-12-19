# Bond events (WP9; 2026-12-17T07:49:03Z, code c424df7+uncommitted)

Events: unit changes of k between consecutive positions of a track, matched one-to-one within ±3 frames (same track and sign). Prediction: the per-position posterior mode (the submitted bonds), not a Viterbi path. Timing: predicted − true frame of matched events. Counts pooled over movies. In-sample: the examples' δ and τ_D were measured on them (WP2); the twins are not.

| data                  | decoder         | events   |   movies |   n_true |   n_pred |   n_match |   precision |   recall |    f1 |   timing_mae_frames |   timing_bias_frames |
|:----------------------|:----------------|:---------|---------:|---------:|---------:|----------:|------------:|---------:|------:|--------------------:|---------------------:|
| examples (real)       | v5, fitted      | all      |        3 |    65224 |    31029 |     12953 |       0.417 |    0.199 | 0.269 |               1.491 |                0.046 |
| examples (real)       | v5, fitted      | binding  |        3 |    33237 |    16118 |      6819 |       0.423 |    0.205 | 0.276 |               1.501 |                0.058 |
| examples (real)       | v5, fitted      | loss     |        3 |    31987 |    14911 |      6134 |       0.411 |    0.192 | 0.262 |               1.481 |                0.033 |
| twins of the examples | fitted          | all      |       30 |   664027 |   324304 |    136020 |       0.419 |    0.205 | 0.275 |               1.484 |                0.039 |
| twins of the examples | fitted          | binding  |       30 |   337945 |   167932 |     70574 |       0.42  |    0.209 | 0.279 |               1.485 |                0.05  |
| twins of the examples | fitted          | loss     |       30 |   326082 |   156372 |     65446 |       0.419 |    0.201 | 0.271 |               1.483 |                0.026 |
| twins of the examples | true parameters | all      |       30 |   664027 |   332091 |    139356 |       0.42  |    0.21  | 0.28  |               1.489 |                0.037 |
| twins of the examples | true parameters | binding  |       30 |   337945 |   171807 |     72303 |       0.421 |    0.214 | 0.284 |               1.491 |                0.05  |
| twins of the examples | true parameters | loss     |       30 |   326082 |   160284 |     67053 |       0.418 |    0.206 | 0.276 |               1.487 |                0.023 |

F1 per bond example:

| movie   |   all |   binding |   loss |
|:--------|------:|----------:|-------:|
| 8PXAOX  | 0.294 |     0.302 |  0.287 |
| 9HV39E  | 0.278 |     0.281 |  0.275 |
| BWPU3Z  | 0.172 |     0.193 |  0.146 |

