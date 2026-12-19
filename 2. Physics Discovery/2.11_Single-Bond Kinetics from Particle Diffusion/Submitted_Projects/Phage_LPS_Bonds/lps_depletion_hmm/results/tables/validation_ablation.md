# Ablation (WP9; 2026-12-17T08:09:43Z, code c424df7+uncommitted)

Bond share exact by the organisers' score.py; examples: the three bond examples (in-sample for δ and τ_D, WP2); twins: WP4 twin T0 of each (true k known, not used for any constant). v0 (baseline WP1, windowed D on the ladder) scored 0.424 on the examples (score log). Raw scorer output: results/tables/validation_ablation_score.txt.

| step                                         |   examples: share exact (all) | examples: per movie                      |   twins: share exact (all) | twins: per movie                               |
|:---------------------------------------------|------------------------------:|:-----------------------------------------|---------------------------:|:-----------------------------------------------|
| HMM, 1/k ladder (δ = 0), no particle scale   |                        0.4944 | 8PXAOX 0.455, 9HV39E 0.545, BWPU3Z 0.483 |                     0.5077 | 8PXAOXT0 0.496, 9HV39ET0 0.543, BWPU3ZT0 0.481 |
| + measured ladder (δ of the particle)        |                        0.4958 | 8PXAOX 0.458, 9HV39E 0.548, BWPU3Z 0.482 |                     0.5098 | 8PXAOXT0 0.495, 9HV39ET0 0.544, BWPU3ZT0 0.487 |
| + particle mobility scale (τ_D = 0.133) = v1 |                        0.5603 | 8PXAOX 0.507, 9HV39E 0.580, BWPU3Z 0.589 |                     0.559  | 8PXAOXT0 0.519, 9HV39ET0 0.578, BWPU3ZT0 0.576 |
| + δ free per movie (v2 … v5 bonds)           |                        0.56   | 8PXAOX 0.507, 9HV39E 0.580, BWPU3Z 0.589 |                     0.5589 | 8PXAOXT0 0.519, 9HV39ET0 0.578, BWPU3ZT0 0.575 |

The same fits on the three twins: errors of the rate and mobility parameters against the twins' truth (log10; one twin per bond example, so indicative):

|                                              |   kon mean abs error |   kloss mean abs error |   D_anchor mean abs error |   kon mean signed error |   kloss mean signed error |   D_anchor mean signed error |
|:---------------------------------------------|---------------------:|-----------------------:|--------------------------:|------------------------:|--------------------------:|-----------------------------:|
| HMM, 1/k ladder (δ = 0), no particle scale   |               0.1257 |                 0.0857 |                    0.0625 |                 -0.1257 |                   -0.0857 |                      -0.0625 |
| + measured ladder (δ of the particle)        |               0.106  |                 0.0814 |                    0.0223 |                 -0.106  |                   -0.0814 |                      -0.0223 |
| + particle mobility scale (τ_D = 0.133) = v1 |               0.0155 |                 0.0176 |                    0.0022 |                 -0.008  |                   -0.0168 |                      -0.0002 |
| + δ free per movie (v2 … v5 bonds)           |               0.016  |                 0.0175 |                    0.0042 |                 -0.0085 |                   -0.0172 |                      -0.003  |

Kinetics on the three kinetics examples (mean |log10 error|, score log): v0 flux balance → v1 HMM rates → v2 δ free → v3 depletion clock c(t) → v5 class hierarchy and decisions:

| version   | date (UTC)           | code                |   bonds |   kon |   koff |   kdig |   D_anchor |
|:----------|:---------------------|:--------------------|--------:|------:|-------:|-------:|-----------:|
| v0        | 2026-12-15T21:51:05Z | b06039f             |   0.424 | 0.165 |  0.285 |  0.462 |      0.023 |
| v1        | 2026-12-15T23:08:52Z | 0e7d20f+uncommitted |   0.56  | 0.019 |  0.177 |  0.526 |      0.013 |
| v2        | 2026-12-16T00:18:21Z | 5b42f31+uncommitted |   0.56  | 0.026 |  0.181 |  0.524 |      0.004 |
| v3        | 2026-12-16T21:33:16Z | 8d4157f+uncommitted |   0.56  | 0.011 |  0.238 |  0.569 |      0.004 |
| v5        | 2026-12-17T07:30:09Z | c424df7             |   0.56  | 0.005 |  0.11  |  0.077 |      0.004 |

