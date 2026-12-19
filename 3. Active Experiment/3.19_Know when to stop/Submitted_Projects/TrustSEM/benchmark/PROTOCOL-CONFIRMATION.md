# Written protocol (preregistration) C1: does U1's doubt rank images we never used? (16 Dec, BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

Design reviewed with Fable and MiMo (notas/consultas/CONFIRMACION-*.md).

**New images:** Helios NanoLab, BSE, low dwell, **5 and 20 kV** (those of the challenge are 10 kV): 24, 8 per specimen.
**Training:** the 4 regions of ONE specimen (10 kV); evaluation is on the 16 images of the other two. Three training runs.
**Seeds 12345, 1, 2, 3:** the risk and the error of each image are AVERAGED; there is a single test (they do not count as replicates).
**Statistic:** mean error of the 8 (50 %) with lowest risk. Reference: permute the risk within each specimen and kV.
Gain = reference - observed, averaged over the 3 training runs.

**The signal is confirmed** only if: p <= 0.05 (one-tailed), gain >= 1 pp and positive gain in the 3 training runs.
**It is to U1's credit** only if, in addition, its gain exceeds that of the baseline method by >= 1 pp.
**Also reported:** the same test using as risk the predicted fraction (trivial proxy) and the mean risk per kV.

Nothing is changed after seeing the results. Limits: they are the same 3 specimens (perhaps the same fields at another voltage);
it proves nothing about new specimens, materials or instruments.

## Result (16 Dec ~16:33). `python benchmark/confirmation.py` (`--informe` re-reads the rows)
U1, new images: error 14.11 pp · at 50 % by doubt 11.51 · gain **+0.90** · **p=0.224** · per training run -0.42 +0.79 +2.33.
Baseline: error 14.74 · at 50 % 13.70 · gain +0.37 · p=0.366. Proxy (predicted fraction): no signal.
**Not confirmed** (p > 0.05, gain < 1 and one negative training run). The signal seen in the union does not hold up on new images.
Descriptive, it was not the test: U1 errs somewhat less than the baseline at 5 and 20 kV (14.11 versus 14.74).
