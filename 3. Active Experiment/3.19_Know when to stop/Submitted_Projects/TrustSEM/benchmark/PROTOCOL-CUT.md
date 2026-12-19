# Ideal cut (2026-12-16, written BEFORE running). Exploratory, development only; does not touch the 11.82.
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.
- Ideal cut = threshold on the normalized and smoothed (sigma 2) cheap BSE intensity that maximizes IoU with the mask.
- There is a simple pattern if its deviation is <= 0.05 or if magnification or etching explain >= 50 % of its variance.
- R1 (1 parameter): cut = mean of the ideal cuts of the training images. R2 (only if magnification/etching explains >= 50 %):
  mean per that group. Development: trains on 1 specimen, tests the other two (24 rows).
- It is accepted only if MAE < 13.96 and it does not worsen B on any test specimen. If not, the line is closed; no variants.

## Result
No pattern: deviation of the cut 0.133; magnification explains 3 %, etching 22 %, specimen 58 % (not estimable without labels).
R1: 22.14 pp (B: 13.96) -> REFUTED. Line closed, no variants.
