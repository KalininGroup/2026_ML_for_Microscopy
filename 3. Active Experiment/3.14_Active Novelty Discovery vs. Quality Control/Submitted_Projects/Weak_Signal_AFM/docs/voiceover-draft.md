# Challenge 3.14 · When a weak signal follows the tip

[Two-page summary](summary-draft.pdf) · [Editable summary](summary-draft.md) · [Synthetic audio preview](voiceover-preview.m4a) · [README results](../README.md#challenge-314-novelty-or-artifact)

_257 spoken words. Read the paragraphs only. Italics are on-screen captions. The audio preview (1 min 42 sec) has everything except section 8, which we added on Dec 17._

_Allow a beat between scenes. Aim for 130–140 words per minute._

## 1. Is it the sample or the tip?

In conductive A F M, does low current mean the sample is insulating, or is the tip losing sensitivity?

*Recorded conductive AFM curves  /  Simulated sensitivity loss*

## 2. Four checks for an unusual reading

From ten measurements, a Gaussian process predicts the current. We check each curve’s shape and compare it with the prediction. If a reading looks odd, we test nearby points. If they disagree, we measure the original point again.

*100 runs × 4 strategies  /  50 measurements per scan, including repeats*

## 3. How many artifacts did we catch?

In four hundred simulated scans, we caught ninety-two percent of the artifacts we added. Repeating isolated measurements cut false rejections by ninety-eight percent, down to three. The trade-off was fifty-one fewer artifacts caught.

*990 of 1,076 artifacts of the four added kinds caught, closest earlier rule 21%  /  38% of five other kinds  /  17% of bad readings with a normal shape  /  3 of 18,924 unmodified readings discarded*

## 4. How surprising is surprising enough?

A lower threshold confirmed more known regions but flagged more sites we couldn’t verify. We kept it at three standard deviations.

*Lowering z from 3 to 2.5 raised confirmations from 216 to 243*

## 5. When neighbors agree for the wrong reason

With a weak tip, even neighbors agree for the wrong reason. Look at the dark middle map. We revisited two conductive sites. Both currents fell below half their starting values, so we stopped and rebuilt the map without the suspect batch.

*One replay  /  90% loss at measurement 15  /  Scan stopped at 20*

## 6. When does a warning help?

At thirty percent loss, our adaptive check warned us in all eighty scans. The readings stayed in the map, and error rose slightly. At ninety percent loss, stopping and removing suspect readings more than halved the average error.

*80 scans per condition  /  Lower relative map error is better*

## 7. What changes when voltage cycles?

On three other scans, comparing matching phases of each voltage cycle cut false rejections from six hundred twenty-four to thirty-six.

*Three PTO recordings  /  2,859 unmodified readings and 141 added artifacts*

## 8. What if an AI agent decides?

Our fixed rules often miss artifacts we didn’t plan for. So we let Claude, an AI agent, run twenty-four new scans. It caught forty-one of forty-two of these artifacts. Our fixed rules caught eighteen of thirty-five.

*Five other kinds of artifact  /  24 new simulated scans  /  The final map is not clearly better*

## 9. What is next?

Next, we want to test these checks on a real microscope.
