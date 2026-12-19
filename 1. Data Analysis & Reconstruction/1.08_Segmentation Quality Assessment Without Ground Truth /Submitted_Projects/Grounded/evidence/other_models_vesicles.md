# Accept on masks from our own models: the old judge and v6 on the same draws

In these tables, `given` refers to the challenge masks, and all other rows use masks from models we trained ourselves. Those subsets test one, two, or three models drawn at random (`rand3`), from one architecture (`fam3`), or from repeated seeds (`seeds3`), plus mixed pools such as `g2o1` with two given masks and one of ours. Rows labelled `v6` use the previous judge version, and `old` uses the version before that; we did not re-measure v7 on these masks. We omit our trained model masks because of file size, so these tables cannot be reproduced from this repository alone. Only rows with three or more masks apply to v7, because v7 never auto-accepts one or two masks. The bad-mask rate counts each image or volume sequence once, showing the 95% interval followed by the raw fraction in brackets.

## vesicle: 30 images, bad = below 0.7968

| masks | mode | judge | accepted | bad among them | below 0.75 | below 0.70 |
|---|---|---|---|---|---|---|
| given | cautious | old | 100% of 30 | 0% (0% to 0%) [0% of 30] | 0% | 0% |
| given | cautious | v6 | 90% of 30 | 0% (0% to 0%) [0% of 27] | 0% | 0% |
| given | balanced | old | 100% of 30 | 0% (0% to 0%) [0% of 30] | 0% | 0% |
| given | balanced | v6 | 90% of 30 | 0% (0% to 0%) [0% of 27] | 0% | 0% |
| given | lenient | old | 100% of 30 | 0% (0% to 0%) [0% of 30] | 0% | 0% |
| given | lenient | v6 | 90% of 30 | 0% (0% to 0%) [0% of 27] | 0% | 0% |
| one | cautious | old | 80% of 99 | 50% (23% to 79%) [43% of 79] | 27% | 10% |
| one | cautious | v6 | 80% of 99 | 50% (23% to 79%) [43% of 79] | 27% | 10% |
| one | balanced | old | 80% of 99 | 50% (23% to 79%) [43% of 79] | 27% | 10% |
| one | balanced | v6 | 80% of 99 | 50% (23% to 79%) [43% of 79] | 27% | 10% |
| one | lenient | old | 81% of 99 | 50% (23% to 79%) [44% of 80] | 28% | 11% |
| one | lenient | v6 | 81% of 99 | 50% (23% to 79%) [44% of 80] | 28% | 11% |
| two | cautious | old | 91% of 45 | 47% (20% to 76%) [41% of 41] | 24% | 10% |
| two | cautious | v6 | 91% of 45 | 47% (20% to 76%) [41% of 41] | 24% | 10% |
| two | balanced | old | 91% of 45 | 47% (20% to 76%) [41% of 41] | 24% | 10% |
| two | balanced | v6 | 91% of 45 | 47% (20% to 76%) [41% of 41] | 24% | 10% |
| two | lenient | old | 93% of 45 | 47% (20% to 76%) [43% of 42] | 26% | 12% |
| two | lenient | v6 | 93% of 45 | 47% (20% to 76%) [43% of 42] | 26% | 12% |
| rand3 | cautious | old | 83% of 150 | 22% (10% to 35%) [17% of 124] | 5% | 0% |
| rand3 | cautious | v6 | 83% of 150 | 22% (10% to 35%) [17% of 124] | 5% | 0% |
| rand3 | balanced | old | 83% of 150 | 22% (10% to 35%) [17% of 124] | 5% | 0% |
| rand3 | balanced | v6 | 83% of 150 | 22% (10% to 35%) [17% of 124] | 5% | 0% |
| rand3 | lenient | old | 83% of 150 | 22% (10% to 35%) [17% of 124] | 5% | 0% |
| rand3 | lenient | v6 | 83% of 150 | 22% (10% to 35%) [17% of 124] | 5% | 0% |
| fam3 | cautious | old | 100% of 30 | 20% (7% to 33%) [20% of 30] | 7% | 0% |
| fam3 | cautious | v6 | 100% of 30 | 20% (7% to 33%) [20% of 30] | 7% | 0% |
| fam3 | balanced | old | 100% of 30 | 20% (7% to 33%) [20% of 30] | 7% | 0% |
| fam3 | balanced | v6 | 100% of 30 | 20% (7% to 33%) [20% of 30] | 7% | 0% |
| fam3 | lenient | old | 100% of 30 | 20% (7% to 33%) [20% of 30] | 7% | 0% |
| fam3 | lenient | v6 | 100% of 30 | 20% (7% to 33%) [20% of 30] | 7% | 0% |
| all11 | cautious | old | 93% of 30 | 21% (7% to 36%) [21% of 28] | 7% | 0% |
| all11 | cautious | v6 | 93% of 30 | 11% (0% to 21%) [11% of 28] | 7% | 0% |
| all11 | balanced | old | 93% of 30 | 21% (7% to 36%) [21% of 28] | 7% | 0% |
| all11 | balanced | v6 | 93% of 30 | 11% (0% to 21%) [11% of 28] | 7% | 0% |
| all11 | lenient | old | 93% of 30 | 21% (7% to 36%) [21% of 28] | 7% | 0% |
| all11 | lenient | v6 | 93% of 30 | 11% (0% to 21%) [11% of 28] | 7% | 0% |
| g2o1 | cautious | old | 46% of 90 | 0% (0% to 0%) [0% of 41] | 0% | 0% |
| g2o1 | cautious | v6 | 46% of 90 | 0% (0% to 0%) [0% of 41] | 0% | 0% |
| g2o1 | balanced | old | 46% of 90 | 0% (0% to 0%) [0% of 41] | 0% | 0% |
| g2o1 | balanced | v6 | 46% of 90 | 0% (0% to 0%) [0% of 41] | 0% | 0% |
| g2o1 | lenient | old | 46% of 90 | 0% (0% to 0%) [0% of 41] | 0% | 0% |
| g2o1 | lenient | v6 | 46% of 90 | 0% (0% to 0%) [0% of 41] | 0% | 0% |

Quality of the mask put first, mean over all draws: old 0.8195, v6 0.8208. Seconds for one call, middle: old 10.1, v6 6.2.
