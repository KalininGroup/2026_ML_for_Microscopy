# Narration for the 1:38 video (synthetic voice reads exactly this)

**Title.** Hi, I'm Sakibul Islam Sazzad. For challenge one point two five, I find atomic defects in tungsten diselenide directly from sparse STEM scans, without reconstructing the image.

**Question.** I use all one hundred seven labelled frames: train on the first thirty five, and test once on seventy two held-out frames. Both pipelines get exactly the same measured pixels.

**Method.** First, I fit the periodic lattice to the measured pixels only; its maxima are the atomic columns. At each column I measure the intensity deficit, either from the raw samples, or from a harmonic reconstruction. The same classifier decides for both.

**Result.** With twenty percent of pixels, direct detection reaches F one of point seven eight five, with eleven picometre error. Reconstruction gives point seven seven seven, and is slower. A row-skip scan with the same dose only reaches point four nine.

**Physics.** And the physics. The lattice gives a pixel size of twenty point five picometres. Blue-labelled defects sit on selenium columns at exactly half intensity, a single selenium vacancy. Green ones are dark: both selenium atoms are gone.

**Failures.** Double vacancies are found almost perfectly; the faint single vacancies cause the misses. And one in five false alarms looks vacancy-dark in the full frame, so the labels miss defects.

**Takeaways.** So: reconstruction is not needed, scan geometry matters most, and the defects are identified physically. Everything reruns with one command. The code is on GitHub. Thanks!

