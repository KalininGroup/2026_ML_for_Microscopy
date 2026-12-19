# Protocol: cutoff equivalence on two repeated-scan series

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · written and hashed before any detection was run for this check

## Question

The [rule study](../rule-118/README.md) found that filtering an image first and then running the starter finder at 0.25 gives the detections the starter's own smoothing pipeline gives at another cutoff, one that can be computed from the image. That was shown on the ten experimental frames, the 94 Wei images and the synthetic set. Does it hold on two experimental series that were not part of that control?

## Data

- Zhang et al., 500-frame HAADF series of SrTiO₃, read and resampled to 352 × 352 px exactly as `repeat-118/repeat118.py` does (`frames()`).
- Vasudevan and Duscher, 25-frame SrTiO₃ stack, 512 × 512 px (`stack()`).

All 525 frames are used. No labels, references or truth of any kind enter this check.

Both series were used before, in `repeat-118`, where the starter was run on test frames at 0.25 and 0.55. The equivalent cutoff was never computed on them and the two pipelines were never compared at it.

## Procedure, per frame

With `x` the frame and `g` its Gaussian filter at σ = 1 px:

1. `first` = `starter_fast.predict(g, 0, 4, 0.25)`, filtering first.
2. `t_eq = (lo2 + 0.25·(hi2 − lo2) − lo) / (hi − lo)`, where `lo, hi` are the 1st and 99th percentiles of `x` and `lo2, hi2` those of `g`. This is the formula in `rule-118/control.py`.
3. If 0 ≤ `t_eq` ≤ 1, `equiv` = `starter_fast.predict(x, 1, 4, t_eq)`. The frame counts as identical when `equiv` and `first` have the same number of sites and no coordinate differs by 10⁻⁹ px or more. The tolerance is the one the rule study settled on.
4. `shipped` = `starter_fast.predict(x, 1, 4, 0.25)`, the starter as shipped. Record the site counts of `shipped` and `first`.

## Decision rule

The equivalence **holds on a series** if at least 99% of its frames with 0 ≤ `t_eq` ≤ 1 are identical. Frames outside that range are counted and reported, not scored. Every frame that is not identical is listed by index.

## Reported without a rule

The median, 5th to 95th percentile and range of `t_eq` per series, whether the median lies below or above 0.25, and the total site counts of `shipped` and `first`.

## Limits fixed in advance

Frames of one series are repeated scans of one field of view, so this adds two specimens, not 525 independent images. Both are bulk SrTiO₃. The Zhang frames are interpolated to another pixel size before the finder sees them. The check says nothing about which cutoff is right.

## Not to be done

No change of σ, tolerance, percentiles or frame selection after the run. No second run with other settings to rescue the rule.
