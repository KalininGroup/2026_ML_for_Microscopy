# Demo pitch, 3-minute version (9 slides)

About 460 words, roughly 3 minutes spoken. Slide numbers follow the deck after removing the old slides 4, 11 and 12.

---

**Slide 1: One scan is all we need**

Every time an electron microscope scans a sample, it damages it a little. So we asked: what if one scan were enough? We're team sparewinner, and we rebuild a patterned film and find its defects from a single  scan.

**Slide 2: SPARE: see the defect, spare the film**

The challenge is to return a clean image and every defect location from as few scans as possible.  So we used exactly one scan per field.

**Slide 3: What we're up against**

Pattern 1 is noisy but readable. Pattern 2 is close to static: the noise is almost half the brightness range, it's streaky along the scan, and more than a quarter of the pixels are clipped to pure black or white. Hidden in there are small dark defects.

**Slide 4: Our pipeline in three steps**

Our method has three steps. We denoise, we find what breaks the pattern, and we undo the clipping. We also check for drift by lining frames up with phase correlation. On these fields the drift was under a quarter of a pixel, so it doesn't move a defect. Everything runs on a CPU with numpy, and we use no trained models.

**Slide 5: Pattern 1: learn the lines, keep the rest**

Pattern 1 repeats every eight pixels, so in the spectrum its lines become a few sharp peaks. Keeping those peaks rebuilds the lines from every pixel at once. What's left is the defect. Against the ten scans we didn't use, we reach 0.99 SSIM, compared with 0.71 for the raw scan. The defect sits at the same spot in all eleven scans, so we know it's really in the data.

**Slide 6: Pattern 2: average along the lines**

Pattern 2's lines run along the scan, so each pixel is averaged with look-alike patches along its own line. Clipping squeezes the contrast, so we measure it from the scan itself and reverse it. A light blur and a guided filter clean up the flat areas but keep the edges sharp. You can see the same scan before and after.

**Slide 7: Finding defects: what breaks the line**

Lines don't break, so a running median along each row gives us the defect-free film. Anything small and dark that breaks it is a defect, and we report one point at its centre. From one scan we find all four defects. In thirteen random tests on separate sets of scans, they stayed in the same place and kept their shape, with no false alarms.

**Slide 8: Results**

We changed one thing per run, so we know what each idea was worth. Compared with a plain average, our denoising added about eleven points. Going to one scan added fourteen, and undoing the clipping 2.3. We finished at 93.44 for Pattern 1 and 81.60 for Pattern 2, both from one scan. We also reproduced the organisers' labelled synthetic example exactly.

**Slide 9: What we learned**

Where does it fail? From a single Pattern 2 scan, the faintest pit is sometimes missed, which gives an F1 of 0.88 on average. And even a perfect image from one 1 kilovolt scan tops out around 86.8. We also chose not to train on the seventeen public scans, because that would use frames we never declared. The code is on GitHub, and one command reproduces it. One scan, a clean film, every defect found. Thank you.
