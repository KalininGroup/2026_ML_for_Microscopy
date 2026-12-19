# What evidence favours one angle over the rest?

This is a post-seal explanation, written after seeing the four measured
angles, fitted values and the original single-axis ablations. The earlier
fit is unchanged. No author angle enters this calculation. We explain
the best discrete angle. The mean over bootstrap winners has a different
definition.

Partition the exact pixels of each measured panel into four regions before
looking at any subset results. Gate columns within 0.25 of an integer in
nominal filling are called near, including zero. The remaining columns are
interior. In each, call |V| <= 6 mV central and the rest outer. The same
limits apply to all scans irrespective of resolution. Repeat at (0.15, 4)
and (0.30, 8). These are regions where a feature could occur. A pixel
is not itself proof of pinning, a reset or a branch. The outer region
of Oh's zoom ends at 10 mV. Do not compare region areas as if equal.

For each of 16 subsets fit every one of the 86 original materials afresh
with all 405,756 instrument settings. Project out offset and slope and
normalize separately on the retained rows in each column. Each represented
column gets its original weight, an unrepresented column contributes
zero, and the denominator stays the number of columns in the complete
field. Thus the empty subset has value zero. Define the value of a subset
as the least loss *away* from the full-field winning angle minus the least
loss *at* that angle. Reoptimize both material nuisance parameters and the
instrument. Report the exact Shapley allocation over all 24 orderings,
single-block removals and reversals. Contributions can cancel, add up to
the full preference margin and need not be positive. Compare all 86 complete
losses against the existing calculation. Verify subset scores and group
efficiency using independent literal calculations. Fit a shared material
to the paired scans of each device as an additional diagnostic with
equal panel mass and separate instruments.

For a holdout test choose the reference angle from all four regions of
the training fold only, using the buffered splits in extension/analyze_real.py.
Reoptimize the same restricted and unrestricted alternatives on each subset
of training pixels, then measure both on the corresponding subset of the
other fold without re-selection. Calculate the same signed contrast and
exact allocation. Report the two held-out signs separately and attribute
negative margins as negative. If a single region owns the largest positive
contribution in all four full scans and also the fold-average contrast
in each scan at the primary partition, call its dominance consistent.
Otherwise avoid general claims. Report how many individual full-data
angle choices predict their withheld columns better. These comparisons
are descriptive for two devices. No statistical independence is assumed.
