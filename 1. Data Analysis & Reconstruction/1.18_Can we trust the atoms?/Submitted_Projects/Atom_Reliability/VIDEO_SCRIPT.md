# Video script (2 min 00 s)
One idea per scene. Final numbers come from the single final evaluation.

| Time | On screen | Voice |
|---|---|---|
| 0:00–0:13 | `figures/nano_banana_en.png`, middle row. First only the clean image, full screen. Then the red crosses appear | "This image looks perfect. It is also wrong. The program that cleaned it invented thirty-six atomic columns. So, can we trust the atoms?" |
| 0:13–0:27 | A real HAADF image: point at a bright spot, then draw a column of atoms under it | "In this kind of image a bright spot is not one atom: it is a whole column seen from above. With few electrons the image is mostly chance. Cleaning helps us see, but it can lose a column, move one, or draw one that never existed." |
| 0:27–0:43 | `figures/real_noise_en.png`, zoom into the first image of the middle row until the horizontal streaks are visible | "We found a clue in real images: the noise leaves a horizontal trace, from scanning line by line. The challenge's synthetic images do not have it. So we trained with noise like the real one." |
| 0:43–1:04 | Boxes appear one by one: raw image, two networks averaged (AtomDuo), official finder, checks on the raw image. End on the last column of `figures/validation_figure.png`, top row | "AtomDuo uses two networks: one cleans the image, the other marks the columns, and we average them. We also erased columns in real images and punished the networks for drawing them back. The official finder locates the atoms. Then we doubt each one. Green, it holds. Red, look again. We never delete an atom." |
| 1:04–1:24 | Simple bars: noisiest real series 0.31 and 0.69; cleanest real series 0.98 and 0.96; erased columns drawn back 63 % → 12 % | "Does cleaning help? With noise, yes: on the noisiest real series the score goes from zero point three one to zero point six nine. On the cleanest one, a simple blur still beats us. And training against repainting cut redrawn columns from sixty-three to twelve percent." |
| 1:24–1:38 | `figures/validation_figure.png`, bottom row, left to right | "This is our worst case: two lit pixels per column. The networks turn stray pixels into spots, and forty-one columns are invented. Every atom is marked red: do not trust this image. But on real images our warnings are much weaker, and we say so." |
| 1:38–1:50 | `figures/experimental_figure.png` and one line: F1 0.964 (Gaussian 0.927) | "We froze the method and ran the final test once. On ten experimental images, the score is zero point nine six four, against zero point nine two seven for the Gaussian blur." |
| 1:50–2:00 | Text: *Clean is not the same as true.* Team names and data credits | "Clean is not the same as true. We do not just list atoms. We say which ones to check." |

## Before recording
- Scene 2 needs a real HAADF image with a short caption; the thickness explanation (a thick column of light atoms can outshine a thin column of heavy ones) should be checked by our physicists before it is said aloud.
- The bars of scene 5 compare F1 with an approximate reference (the average of neighbouring frames). Show that as a small note. AtomDuo saw other frames of those series, without labels.
- If the final result goes against us, say the number anyway. The scene works the same.
- Credits: "Data: ParticleLocSeg, Eliasson and Erni 2024, CC BY 4.0" and the eight team names from `SUMMARY.md`.
