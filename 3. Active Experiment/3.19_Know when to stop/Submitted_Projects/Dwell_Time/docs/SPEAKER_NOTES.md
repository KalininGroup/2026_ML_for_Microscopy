# Speaker notes: Know when to stop

Twelve slides. Each one has two scripts:

- **Video (2 min):** the short line for the recorded video. Read together, these come to about 300 words, which is two minutes at a calm pace. Times are cumulative.
- **Live talk:** a fuller version for a live presentation or a judge call (about 6 minutes in total).

Questions judges may ask, with short answers, are at the end.

---

## Slide 1. Title

**Video (0:00 to 0:08)**
> "Hi, I'm Alif Jawad from the University of Arizona. This is challenge 3.19, Know when to stop."

**Live talk**
> "Challenge 3.19 asks when an SEM image is already good enough to report a carbide fraction in high-chromium cast iron. My answer is that for this measurement, voltage decides image quality, not dwell, and a simple gate can tell you when not to trust a number."

---

## Slide 2. The question

**Video (0:08 to 0:20)**
> "The data are SEM images of high-chromium cast iron: twelve regions, four microscopes, three voltages, two dwell times, and one expert mask per region. After a cheap scan, do I report the carbide fraction, scan again, or refuse?"

**Live talk**
> "The dataset is the HCCI set from Saarland on Zenodo. Every image of a region shares one expert mask, because the frames are registered. So I know the true carbide fraction for every image, on every microscope and setting. A report counts as correct if it is within 5 percentage points. The system is also allowed to say 'I can't tell'."

*Point at:* the four number tiles.

---

## Slide 3. The main finding

**Video (0:20 to 0:32)**
> "The main finding: for this measurement, beam voltage decides quality. Going from 5 to 20 kV cuts the median error by about sixteen points. A dwell twenty to thirty-five times longer changes almost nothing."

**Live talk**
> "These are paired comparisons: same region, same microscope, only one setting changed. From 5 to 20 kV, 26 of 32 pairs improved and one got worse. Longer dwell moved the median by less than a point at every voltage. The starter benchmark offers dwell as the knob. For this measurement it is the wrong knob."

---

## Slide 4. One region, three settings

**Video (0:32 to 0:40)**
> "You can see it here. At 5 kV the threshold wanders through the matrix. At 20 kV, even the cheap scan follows the carbides."

**Live talk**
> "Pink is the expert carbide boundary. Green is a plain dark-phase threshold. Left is 5 kV, cheap scan. Middle is the starter's setting, 10 kV with long dwell. Right is 20 kV, cheap scan. The 20 kV image is noisier than the long-dwell one, and still better, because the phases have contrast."

---

## Slide 5. Why voltage

**Video (0:40 to 0:50)**
> "The reason: at 5 kV, carbide and retained austenite share most of their grey levels. At 20 kV they separate."

**Live talk**
> "D is the separation in standard deviations. It goes from 0.5 at 5 kV to 3 at 20 kV, and the histogram overlap drops from 58 to 13 percent. I eroded the mask edges by 0.2 microns to remove registration error, and I repeated it without normalisation. The trend holds. I can't say which physical mechanism causes it: backscatter yield, channeling, surface layers or contamination. The data can't separate those."

---

## Slide 6. Where the error comes from

**Video (0:50 to 0:58)**
> "Which phase gets confused depends on the heat treatment, and errors can cancel, so a plausible number can still be wrong."

**Live talk**
> "Using the seven-class masks, I split the error by phase. In the as-cast state, fresh martensite gets counted as carbide. After quenching, retained austenite does. And at 5 kV in one quenched region, the net error was only 4.6 points while 39 percent of pixels were wrong. Missed carbide cancelled extra area. That's why a stopping rule can't just accept a number because it looks reasonable."

---

## Slide 7. The method

**Video (0:58 to 1:10)**
> "So I compute two thresholds. If they agree, I report. If they're more than ten points apart, the image is ambiguous, and I withhold the number or spend more time."

**Live talk**
> "Blur at a physical scale chosen on training data. Take a two-level Otsu split and a three-level one. Their gap, w, measures how much the answer depends on where you draw the line. The estimate subtracts part of that gap, with a coefficient fitted per voltage on held-out folds. The gate accepts if the gap is at most twice the tolerance and the estimate is between 10 and 70 percent. On the official benchmark the controller can only add dwell. In the expanded test it can first raise the voltage to 20 kV."

*Be clear:* the gate is a heuristic, not a confidence interval.

---

## Slide 8. Official replay

**Video (1:10 to 1:24)**
> "On the official replay, error drops from the starter's fourteen points to under five. The gate cuts wrong reports from four of twelve to one of seven, at no extra cost."

**Live talk**
> "Against the starter first: its best baseline is 14.26 points, my estimator gets 4.76 on the same cheap scans. With the gate, one wrong report out of seven accepted. Three of the five it withheld would have been wrong. Long dwell at 28 times the cost gets nine right but still three wrong. Twelve regions is small: random withholding would do this well 15 percent of the time. So I tested on more data."

---

## Slide 9. Expanded test at 20 kV

**Video (1:24 to 1:40)**
> "On 34 held-out units at 20 kV, one wrong report in twenty accepted. Long dwell, at twenty-one times the cost, gives ten wrong. Most of this comes from withholding the as-cast specimen, and I report that."

**Live talk**
> "Every fold holds out both the specimen and the microscope. The gate withholds all twelve as-cast units; seven of them would have been wrong. A fair question is whether it only learned 'as-cast is hard'. A rule that withholds by label does as well here, but on the official set it makes three wrong reports where the gate makes one. On a fourth microscope, the PFIB, wrong reports fall from 16 of 33 to 4 of 24. I had opened that set once after round one, so it's a check, not a blind test."

---

## Slide 10. Four outcomes

**Video (1:40 to 1:44)**
> "I score four outcomes, not one number, so refusals are visible."

**Live talk**
> "Correct accepts, wrong stops, refusals that were justified and refusals that weren't. The gate pays with a few unnecessary refusals and gets far fewer wrong stops. Whether that trade is worth it depends on whether a wrong number costs more than a missing one."

---

## Slide 11. Tested and rejected

**Video (1:44 to 1:52)**
> "Learned risk models, a second detector and dwell rules all failed held-out tests. They're in the report."

**Live talk**
> "Learned risk models looked fine in one split and reversed in another. A second detector made wrong stops worse, 15 of 56 against 7 of 43. My own round-one dwell rule failed on the lockbox microscope. I froze it with hashes before opening that data, and I report the failure as it was."

---

## Slide 12. Recommendation

**Video (1:52 to 2:00)**
> "So: spend the time on voltage, not dwell, and let a simple gate decide. Code and report are on GitHub. Thank you."

**Live talk**
> "If you have a time budget, spend it on beam voltage. Then use a check that knows when the image is ambiguous. The limits: the gate is a heuristic, as-cast regions are withheld rather than solved, and three specimens is a small sample. Everything is public, including the failures and the frozen round-one code. Thank you."

---

## Questions judges may ask

**Isn't the gate just learning "as-cast is hard"?**
At 20 kV, mostly yes, and the report says so. A label rule does as well there. On the official 10 kV replay the gate does better than the label rule (1 wrong of 7 against 3 of 8), and the gate doesn't need labels.

**Is w a confidence interval?**
No. The bracket [f3, f2] contains the true value for 56 of 103 development units. It measures how sensitive the answer is to the threshold, and it works as a heuristic flag.

**Why not a neural network?**
Twelve regions, three specimens. Learned risk models already overfit to the specimen (AUC 0.39 to 0.71, reversing between folds). A simple, physically scaled estimator generalised better.

**Does this mean dwell never matters?**
No. For this two-class estimator, it didn't. A texture-based estimator that needs low noise did benefit from long dwell on the lockbox microscope.

**How is cost counted?**
In multiples of one cheap image. A long dwell costs its dwell ratio (about 20 to 35). A voltage change is charged as one long image plus the new image, which is an assumption, not a measured time.

**How independent is the test?**
Specimen and microscope are held out together in every development fold. The PFIB lockbox was frozen with hashes and opened once after round one; later results on it are labelled post-lockbox.

**How sure are you with 12 regions?**
Not very, and the report says so. With random withholding, one wrong stop or fewer happens with probability 0.15 on the official set and 0.0039 at 20 kV. Those are conditional on these units, not population tests.
