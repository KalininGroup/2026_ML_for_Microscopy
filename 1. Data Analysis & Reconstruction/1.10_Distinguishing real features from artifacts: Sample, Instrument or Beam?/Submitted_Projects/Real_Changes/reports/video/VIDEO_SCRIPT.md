# Video script

304 spoken words, 1:59 at a calm pace. Written by `scripts/video/explainer.py`; change the text there. All scenes on one page: `reports/video/storyboard.png`.

## 1. Task definition

**0:00 Question.** When electron micrographs change, a microscopist needs to know why. Our transparent method finds the cause.

**0:06 Goal.** There are three possible causes. Nothing is wrong, and the specimen only moved. Or the microscope changed, like a focus jump. Or the beam damaged the specimen.

## 2. Data

**0:16 Given.** We get ninety recordings of five frames. Thirty come with answers, and sixty we must answer. A simple baseline sets the bar.

**0:25 Split.** Six hundred simulated recordings and your thirty tune the method by five-fold cross-validation, so each of yours is judged by a model tuned without it. Another hundred and twenty are kept apart from tuning.

## 3. Method

**0:37 Measure.** The key idea is to mimic the microscope, shifting and blurring one frame until it matches another. What remains is real change in the specimen.

**0:46 Patterns.** Comparing every frame with every other gives a pattern. All alike means the sample is fine. A sudden change means the instrument changed, at that frame. Fading with time implies beam damage.

**0:58 Extras.** Other checks catch what the similarity measure does not, such as a bad pixel or drift the stage did not log.

**1:05 Rules.** Six physics rules are checked in order, and the first that fires decides. Only thresholds are learned, so every answer traces back to one value. Close to a threshold, the answer is marked as not sure.

## 4. Result

**1:18 Synthetic.** On a hundred and twenty recordings kept apart from tuning, we get 113 right against 56.

**1:25 Result.** On your thirty, we get 28 right against 17. Both mistakes by our model were for frozen protein samples.

**1:32 Score.** That is a challenge score of 87.7 against 51.2. On validation, we reach 94.4.

**1:40 Onset.** Four frames are already enough.

**1:42 Recap.** Every answer names its rule, and experts can add new ones.

**1:48 Submission.** For your sixty, our model predicts 23 real samples, 17 instrument faults and 20 cases of beam damage. All code is open and reproducible. Thank you.
