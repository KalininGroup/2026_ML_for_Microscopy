# Narration for the 1:15 video (synthetic voice reads exactly this)

**Title.** Hi, I'm Sakibul Islam Sazzad. For challenge one point two four, I track individual defects in molybdenum disulfide through a full bias sweep of conductive AFM, with no prior knowledge.

**Drift.** The topography is featureless, so I align the scans on the defects themselves, using contrast that ignores sign. Drift is up to four nanometres per sweep. Frames where no defect is visible get interpolated positions, and a flag.

**Method.** A defect is a blob that recurs across the sweep. For each bias I compare it with the same scan rows around it, which cancels line streaks, and use four repeats for an error bar.

**I-V.** The background turns on at plus point six volts, as expected for n-type material. The two strong defects pass up to two nanoamps less, and vanish into the background across the gap.

**In-gap state.** But inside the gap, the same defects carry extra current: an occupied in-gap state. It peaks at minus point four volts sweeping down, and minus point six sweeping up. The ten nanometre scans show the same point two volt shift.

**Takeaways.** Two defect classes, one in-gap level, and every unreliable bias flagged. The code is on GitHub. Thanks!

