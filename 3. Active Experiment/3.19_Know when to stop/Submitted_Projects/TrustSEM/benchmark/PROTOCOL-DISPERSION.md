# Written protocol (preregistration): does the dispersion among trees (MiMo's S9) rank images we never used? (16 Dec ~23:45, BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

**Signal:** risk = standard deviation among the 120 trees of the fraction that each one predicts (`candidates/mimo2_s9_sem.py`).
No masks. **Already seen (it is not blind):** on the internal bench, P5 p = 0.009 (seed 12345), 0.568 (1), 0.035 (2), 0.037 (3): 3 of 4 seeds below 0.05, accepted ones 9.1-9.8 versus 13.9-14.1 (seed 1: 13.5).
~45 ideas tested the same day: a p of 0.009 among so many may be luck.

**Test (identical to `PROTOCOL-CONFIRMATION.md`):** 24 Helios NanoLab images, BSE low dwell, 5 and 20 kV (8 per specimen), which were not
used to choose the signal. Training is on the 4 regions of ONE specimen (10 kV) and the 16 images of the other two are evaluated; three
training runs. Seeds 12345, 1, 2 and 3: risk and error of each image are AVERAGED; a single test.
**Statistic:** mean error of the 8 (50 %) with lowest risk; reference: permute the risk within each specimen and kV.
**Confirmed** only if p <= 0.05 (one-tailed), gain >= 1 pp and positive gain in the 3 training runs.
If not, it is closed like the others. The proxy "predicted fraction" is also reported. Nothing is changed after seeing the numbers.
The delivered method remains B whatever happens; the held-out evaluation is not evaluated.

## Result (16 Dec ~23:30): NOT CONFIRMED
New images (24, 5 and 20 kV): mean error 14.75 pp; dispersion among trees: accepted ones 13.42 pp, gain **-0.02 pp**, **p = 0.525**;
per training run -0.17, +0.12, +0.00. Proxy (predicted fraction): gain -0.12, p = 0.541. Closed: it is not a doubt signal.
The signal passed the internal bench in 3 of 4 seeds (12 regions), but it improves nothing on images that were not used to choose it.
