# Changes made after the registered evaluation

16 December 2026, 15:35 to 15:55 · Post hoc · [PROTOCOL.md](PROTOCOL.md), [trust118.py](trust118.py), [evaluate.py](evaluate.py) and the registered results are unchanged

The shipped tool is [tool118.py](tool118.py). It reuses the registered finder calls and signals and differs in these ways.

1. **Margin clipped, model refitted.** The registered model's margin feature was unusable (scale near 10¹²). The tool clips the margin to −0.25…1.75 and uses the refit from [repair.py](repair.py), fitted on the same dev half. It still does not meet the registered rule.
2. **Bias bound refuses more.**
   - Oxygen behaviour "unknown" returns uncalibrated. An oxygen-only shift of 10 pm reads as 2 to 4 pm with no Ti shift, so an unknown case has no lower limit above zero.
   - If any simulated plane in the stated thickness range failed a gate, the result is uncalibrated. The first version silently dropped such planes.
   - An apparent shift below the thermal null spread (1.9 to 3.0 pm) is not bounded.
3. **Fourth decision wired, once per declared shift.** When the user declares a Ti–O column shift read with the archived fit, the tool returns "Apply bias bound / calibrate" with the gain range, or "Uncalibrated" with the reason. Spacings are never relabelled: they come from the starter's centroids, and the protocol marks another locator as uncalibrated. The registered `decide` never produced this decision.
4. **The shipped rule is scored** in [shipped.py](shipped.py): a fixed threshold per changed spacing, which is what the tool does. The registered evaluation scored a top-half ranking.
