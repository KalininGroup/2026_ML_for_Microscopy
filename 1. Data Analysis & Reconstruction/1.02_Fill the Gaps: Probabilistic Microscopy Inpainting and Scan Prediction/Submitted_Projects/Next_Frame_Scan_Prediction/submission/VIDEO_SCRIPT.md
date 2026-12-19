# Video script

Narration of `Fill_the_Gaps_video.mp4` (2 min 51 s), read and recorded by Jason Marolany on 18 December. Silences longer than 0.6 s were shortened to 0.45 s (no word cut), and the text is burned in as captions, timed on the pauses of the voice; the same captions are in `Fill_the_Gaps_video.srt`. Blocks 1 and 8 were rewritten on 18 December: block 1 in the first person, block 8 for the two new results on the last slide.

**Slide 1, cover.** I'm Jason Marolany, and this is Fill the Gaps. Scanning microscopes are slow, and living cells move while we scan them. So we measure only some of the lines, fill in the rest, and say how sure we are of each pixel.

**Slide 2, data.** We train on four ion conductance microscopy scenes, and test on two others. A whole neuron dataset is kept out. Graphene images test a second technique. Masks and metrics come from the official scripts.

**Slide 3, method.** We start from a classical fill. A small neural network then predicts a correction, and an uncertainty for each pixel. Measured pixels never change.

**Slide 4, accuracy.** On unseen scenes, we reach 41.1 decibels, against 40.1 for the best classical method, and we win in 95 percent of cases. On the unseen dataset: 32.0, against 31.4. On graphene, our first model failed on a silicon cluster. We fixed it after seeing that, so this score is not a blind test.

**Slide 5, uncertainty.** Can we trust the uncertainty? On the test scenes, our 90 percent intervals hold the truth 92 percent of the time. On a new dataset, our calibration does not transfer. There, the raw network gives 90 percent.

**Slide 7, next frame.** Now the main result. The uncertainty chooses the lines of the next frame. With 20 percent of the lines, we gain 0.8 and 1.6 decibels over regular lines, on two real sequences.

**Animation, chosen lines over time.** Here is one of them. The chosen lines gather at the cell edge, and follow it as it moves. The model only sees its own past reconstructions.

**Slide 8, more realistic fills and limits.** Two more results. Our average image is smoother than reality. So a second network draws several plausible images, with a more realistic texture. On graphene, a light constraint brings back part of the lattice. There are limits: few test scenes, large holes are still hard, and line skipping was simulated. In short: we fill the gaps, we know where we are unsure, and that tells the microscope where to look next. Thank you.
