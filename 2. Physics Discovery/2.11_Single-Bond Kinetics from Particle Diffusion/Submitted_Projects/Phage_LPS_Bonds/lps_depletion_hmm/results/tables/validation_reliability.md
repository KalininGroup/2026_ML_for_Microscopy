# Bond posterior calibration (WP9; 2026-12-17T07:48:44Z, code c424df7+uncommitted)

Bond examples, posteriors v4 (= the submitted bonds). p_mode: posterior probability of the decoded k at a position; hit: decoded k = true k. Passes (07 § 12) when |hit rate − mean p_mode| ≤ 0.03 in every bin. In-sample for δ and τ_D (WP2).

| movie   |   positions |   share_exact |   mean_p_mode |
|:--------|------------:|--------------:|--------------:|
| 8PXAOX  |      349055 |        0.5066 |        0.5297 |
| 9HV39E  |      361964 |        0.5797 |        0.5963 |
| BWPU3Z  |      398980 |        0.5889 |        0.5988 |

| p_mode_bin   |   positions |   mean_p_mode |   hit_rate |     gap |
|:-------------|------------:|--------------:|-----------:|--------:|
| [0.3, 0.4)   |          87 |        0.3941 |     0.4253 |  0.0311 |
| [0.4, 0.5)   |      272677 |        0.4701 |     0.4573 | -0.0128 |
| [0.5, 0.6)   |      485266 |        0.5459 |     0.528  | -0.0179 |
| [0.6, 0.7)   |      228871 |        0.6385 |     0.6199 | -0.0186 |
| [0.7, 0.8)   |       69315 |        0.7426 |     0.7281 | -0.0145 |
| [0.8, 0.9)   |       23778 |        0.8465 |     0.8292 | -0.0173 |
| [0.9, 1.0)   |       30005 |        0.9597 |     0.9537 | -0.0061 |

Expected calibration error (position-weighted |gap|): 0.0163; largest bin gap 0.0311.

