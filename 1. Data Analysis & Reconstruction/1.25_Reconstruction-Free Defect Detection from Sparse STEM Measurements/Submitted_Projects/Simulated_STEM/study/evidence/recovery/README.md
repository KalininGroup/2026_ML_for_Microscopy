# What happens when a field has only one to four defects?

**The proposed fallback did not pass.** On a new synthetic panel, adding a short-list fallback to a conservative direct detector improved the number of successful sparse fields from 140 to 152 out of 384. It also raised intact-field incidents from 2 to 11 out of 288. The latter is an observed 3.82%, but the one-sided exact 95% upper limit is **6.24%**, above the required 5%. Better simple alternatives were available.

## The decision a reader can change

A silent output can result from the alarm threshold even when the detector has placed the correct location first. The most extreme example here is the completion-first Max96 reader. On 192 simulated singleton parents its first-ranked location matched **360/384 individual views**, including 168/192 with added noise. Nevertheless **zero** singleton parents achieved the required precision and recall in both views.

Continuous compares the score at rank k with a reference table. It uses R(k) = 128 k / (1 + number of reference values at least as large as the score). A list must end on a rank whose ratio strictly exceeds its gate. This calibration produced a gate of 128 for completion-first Max96. Since R(1) cannot exceed 128, the reader can only issue an empty or multi-site list. Neither can meet 90% precision and 75% recall when the field has one defect. For applications looking for isolated vacancies, check whether the calibrated rule can return exactly one site. A silent list cannot establish absence.

## Matched comparison

Each parent cost 209,715 positions (nominally 20% of a 1,024² field). The paired native and read-noise views use the same positions and underlying field. Report a positive parent as successful only if **both** variants achieve at least 90% precision and 75% recall. Treat any call or withdrawal on either intact view as an incident. Use each parent once for these counts. All rules had access to different subsets of the same 416 calibration blanks, listed in the setup column. Every test row uses the same 720 parents.

| Reader and rule | Setup blanks | One /192 | Two to four /192 | Combined /384 | Dense /48 | Intact incidents /288 | Upper 95% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct Max96 | 224 | 81 | 59 | 140 | 48 | 2 | 2.17% |
| Direct Margin4, proposed | 416 | 84 | 68 | 152 | 48 | 11 | 6.24% |
| Direct Peak1 | 416 | 114 | 59 | 173 | 48 | 5 | 3.62% |
| Direct Second96 | 224 | 100 | 94 | 194 | 48 | 5 | 3.62% |
| Completed Max96 | 224 | 0 | 44 | 44 | 47 | 0 | 1.03% |
| Completed Peak1 | 416 | 117 | 44 | 161 | 47 | 5 | 3.62% |
| Completed Raw416 | 416 | 124 | 80 | 204 | 0 | 7 | 4.52% |

- **Max96** uses the largest parent maximum over 96 development blanks after constructing a reference table on 128 separate blanks. **Second96** takes the second-highest maximum on the same 96. The same direct results as Second96 occurred here with the separately calibrated All288 variant. The maximum over the first 62 produced the same direct operating gate as Max96.
- **Margin4** leaves existing outputs untouched. For a silent valid reading it considers one to four positions. It standardizes the score at rank k minus half the score at k+1, using paired maxima from the reference blanks. It chooses the largest standardized margin, breaking ties in favor of shorter lists. **Peak1** instead considers only the best raw score and at most one added candidate. Each fallback uses 192 additional blanks. Its threshold is the fifth highest parent maximum over the entire ranked choice and both variants, with existing incidents charged as positive infinity. A one-call rescue cannot recover a field requiring two or more true sites.
- **Raw416** uses the 14th largest of 416 paired intact maxima, with no ranked reference table. It recovered the most sparse parents in the prespecified comparison, yet failed the paired field requirement for every 149-defect parent. The alternative comparisons are descriptive. No winner selected on these outcomes has received a new independent evaluation.

Margin4 gained 12 sparse parents over Max96, a change of +3.13 percentage points [1.56, 4.95], below the required 20 additional successes. The changes were +3 singleton and +9 two-to-four. A successful Max96 parent cannot be lost by adding calls only to silence. Across all fields the additional 61 true calls cost 50 extra false calls. Of the latter, 25 were on intact fields. At four true detections per false inspection, the net change was −139. The strongest alternative led Margin4 by 52 parents, a gap of 13.54 points [9.90, 17.45]. This range reselects the strongest of 23 prespecified alternatives in each of 10,000 stratified whole-parent resamples. It is descriptive for one realized setup and simulated population.

## Limits and execution

The simulation represents a stationary WSe₂-like monolayer at 80 keV with randomized pose, orientation, optical nuisance and detector noise. Single vacancies remove one atom per selected Se pair. The nominal camera uses Poisson noise plus read SD 0.45 and a paired digital stress adds Gaussian noise with SD 0.25 times measured intensity spread. Use native centers, one-to-one matching within three pixels, and at most 150 sites. A physical prior matches this generated source. The 416 setup blanks cost 87,241,440 simulated visits and the 720 assessment parents cost 150,994,800. These are alternative software comparisons, not a laboratory safety bound, hardware timing or EMSeek measurement.

An interruption after calibration and during assessment acquisition left 407 consecutive stored observation and witness pairs. A separately reviewed continuation checked their structure and hashes, preserved their bytes, appended only the missing 313 using the previously locked schedule, and performed a single complete assessment ranking and grading. The partial assessment first acquired a full hash inventory after interruption. In-flight work with no saved output cannot be ruled out. No threshold, calibration or evaluation criterion changed. No partial panel was treated as complete.

## How to inspect the evidence

Run `python3 -IB verify.py` from this folder using the Python standard library. No study data files outside this folder are required. The script checks hashes, pooled counts, comparisons, exact blank limits and decision arithmetic. It cannot reconstruct field-level bootstrap ranges or verify the original simulations independently. 

- [Counts](counts.csv) reports one row per reader and rule. [Gates](gates.csv) records scalar settings and setup costs. Cutoffs alone do not reconstruct the full numerical reference distribution.
- [Summary](summary.csv) separates both variants and all burden groups. The combined row sums site appearances across paired views but counts field successes and incidents once. The field `top1_hit` is a singleton ranking diagnostic only.
- [Paired comparisons](paired.csv) uses direct Margin4 as the first policy. On intact rows the `wins` column means additional incidents, hence harm. On positive rows it means additional successes.
- [Decision](decision.json) records the predeclared gates. [Costs](costs.csv) covers setup and test. [Execution identifiers](provenance.txt) permit reconciliation with the private archive.
