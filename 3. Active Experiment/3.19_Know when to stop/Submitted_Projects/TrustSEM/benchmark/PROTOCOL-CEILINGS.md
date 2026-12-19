# Diagnosis of ceilings (2026-12-16, written BEFORE running it). Measurement with masks: it is NOT a method.
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.
In each region the cut that maximizes the IoU is chosen using its mask ("perfect cut") and the fraction error is measured:
- I  : on the smoothed intensity (sigma 2), any polarity -> is the information in the brightness?
- Bx : on the probability of B trained on ANOTHER specimen -> does it rank the pixels well and only fail at where to cut?
- Bi : on the probability of B trained on the same specimen (without that region) -> ceiling of the algorithm.
Reading: if Bx with perfect cut <= 7 pp (versus 14 with cut 0.5), the problem is WHERE TO CUT in each image.
If I <= 5 pp, the brightness is enough and B is superfluous; if I is high and Bx low, the texture contributes. If all are high, information is missing.

## Result (bse_low / bse_high), fraction error in pp
I 4.12 / 3.41 · Bx@0.5 13.97 / 13.21 · Bx perfect cut 5.95 / 5.19 · Bi perfect cut 2.50 / 1.62.
Reading according to the rule: the information is in the image and B ranks the pixels well; the problem is WHERE TO CUT in each image.
They are ceilings (they use the mask), not attainable results.
