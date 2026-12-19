# Accept on masks from our own models: the old judge and v6 on the same draws

In these tables, `given` refers to the challenge masks, and all other rows use masks from models we trained ourselves. Those subsets test one, two, or three models drawn at random (`rand3`), from one architecture (`fam3`), or from repeated seeds (`seeds3`), plus mixed pools such as `g2o1` with two given masks and one of ours. Rows labelled `v6` use the previous judge version, and `old` uses the version before that; we did not re-measure v7 on these masks. We omit our trained model masks because of file size, so these tables cannot be reproduced from this repository alone. Only rows with three or more masks apply to v7, because v7 never auto-accepts one or two masks. The bad-mask rate counts each image or volume sequence once, showing the 95% interval followed by the raw fraction in brackets.

## lamella: 132 images, bad = below 0.9957

| masks | mode | judge | accepted | bad among them | below 99% right |
|---|---|---|---|---|---|
| given3 | cautious | old | 55% of 132 | 1% (0% to 2%) [1% of 72] | 0% |
| given3 | cautious | v6 | 55% of 132 | 1% (0% to 2%) [1% of 73] | 0% |
| given3 | balanced | old | 63% of 132 | 3% (0% to 6%) [4% of 83] | 0% |
| given3 | balanced | v6 | 64% of 132 | 3% (0% to 6%) [4% of 85] | 0% |
| given3 | lenient | old | 80% of 132 | 15% (5% to 26%) [10% of 106] | 0% |
| given3 | lenient | v6 | 80% of 132 | 15% (5% to 25%) [8% of 106] | 0% |
| rand3 | cautious | old | 6% of 396 | 38% (12% to 69%) [41% of 22] | 0% |
| rand3 | cautious | v6 | 6% of 396 | 38% (12% to 69%) [41% of 22] | 0% |
| rand3 | balanced | old | 11% of 396 | 50% (25% to 78%) [38% of 42] | 0% |
| rand3 | balanced | v6 | 11% of 396 | 50% (25% to 78%) [38% of 42] | 0% |
| rand3 | lenient | old | 27% of 396 | 63% (45% to 81%) [56% of 108] | 0% |
| rand3 | lenient | v6 | 27% of 396 | 63% (45% to 81%) [56% of 108] | 0% |
| seeds3 | cautious | old | 1% of 132 | 0% (0% to 0%) [0% of 1] | 0% |
| seeds3 | cautious | v6 | 1% of 132 | 0% (0% to 0%) [0% of 1] | 0% |
| seeds3 | balanced | old | 4% of 132 | 0% (0% to 0%) [0% of 5] | 0% |
| seeds3 | balanced | v6 | 4% of 132 | 0% (0% to 0%) [0% of 5] | 0% |
| seeds3 | lenient | old | 5% of 132 | 0% (0% to 0%) [0% of 7] | 0% |
| seeds3 | lenient | v6 | 5% of 132 | 0% (0% to 0%) [0% of 7] | 0% |
| all8 | cautious | old | 0% of 132 | - | - |
| all8 | cautious | v6 | 0% of 132 | - | - |
| all8 | balanced | old | 3% of 132 | 0% (0% to 0%) [0% of 4] | 0% |
| all8 | balanced | v6 | 3% of 132 | 0% (0% to 0%) [0% of 4] | 0% |
| all8 | lenient | old | 17% of 132 | 37% (9% to 71%) [32% of 22] | 0% |
| all8 | lenient | v6 | 17% of 132 | 37% (9% to 71%) [32% of 22] | 0% |
| g2o1 | cautious | old | 16% of 264 | 0% (0% to 0%) [0% of 42] | 0% |
| g2o1 | cautious | v6 | 16% of 264 | 0% (0% to 0%) [0% of 41] | 0% |
| g2o1 | balanced | old | 26% of 264 | 8% (2% to 16%) [10% of 68] | 0% |
| g2o1 | balanced | v6 | 26% of 264 | 7% (1% to 15%) [9% of 68] | 0% |
| g2o1 | lenient | old | 51% of 264 | 15% (7% to 23%) [16% of 134] | 0% |
| g2o1 | lenient | v6 | 51% of 264 | 15% (7% to 23%) [16% of 134] | 0% |

Quality of the mask put first, mean over all draws: old 0.9817, v6 0.9817. Seconds for one call, middle: old 0.5, v6 0.3.
