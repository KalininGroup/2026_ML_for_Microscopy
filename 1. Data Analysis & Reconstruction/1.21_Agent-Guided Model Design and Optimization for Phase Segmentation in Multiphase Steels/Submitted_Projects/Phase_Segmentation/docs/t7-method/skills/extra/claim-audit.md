---
ai: claude-code
date: 2026-12-17
status: draft
---
# Audit a reported number before you use it
Role: main. Use when: a `read_paper` passage reports a number or a comparison that you may put in `evidence` or base an `expect` on.

A reported number is the authors' claim, chosen by them. Check how it was chosen before you lean on it.

1. **Best or typical?** Look for "best", "top", "maximum", or "mean over n runs". The best of several runs is higher than what one new run will give. If the text does not say, assume it may be the best.
2. **Same conditions?** Do the compared entries differ only in the change, or also in data, split, training length or tuning effort? If the new method got more tuning, part of the gap is tuning.
3. **Spread and count.** Look for n and a ± value. A gap smaller than the spread is no result. No spread given: the gap is unproven, whatever its size.
4. **Who picked the comparison?** A gain over an old or untuned baseline, or on the few datasets or classes where the method won, says little about the rest. Ask which cases are missing.
5. **Summary against results.** Words such as "consistently", "significantly" or "robust" in an abstract or conclusion need many cases or a test behind them. Find the results passage they rest on and use that, not the words.
6. **Relative or absolute.** "Improves by 15%" may be relative to a small number. Convert to the unit of your `metric` before you compare it with `expected_size`, and say that you converted.
7. **Missing is unknown.** A detail the paper does not report is not evidence that the authors skipped it, and not evidence that they did it.

Then label the number in `expect`: "direction only", "size usable" or "not usable", with the reason in a few words. Most numbers from other data are "direction only".
