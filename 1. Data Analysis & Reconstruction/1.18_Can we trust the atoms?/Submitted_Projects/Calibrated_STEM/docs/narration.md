# Narration (source text for the AI voice-over)

One section per slide of `docs/slides.pdf`. Written for text-to-speech: numbers and terms are
spelled so that a synthetic voice reads them correctly. `scripts/make_narration.py` turns this
file into the ElevenLabs texts; `scripts/build_video.py` assembles slides + audio.

## Slide 1
Denoising makes atomic-resolution electron microscopy images look cleaner. But look: on the right, the weak columns of this nanoparticle are gone. Can we trust the atoms we measure?

## Slide 2
Enhancement can shift, merge, invent or erase atomic columns, and image-quality scores cannot tell which measurements survived. Our rule: every reported column must be supported by the raw counts.

## Slide 3
So we always go back to the raw image. We fit all candidate columns together with the real detector noise, and ask: does the raw data need this column, and how precisely can we locate it? The answers are calibrated once, on synthetic data.

## Slide 4
On nearly five thousand unseen synthetic images, the F1 score rises from 0.956 for the starter to 0.996, and the position error drops by about forty percent. On the ten experimental images we also beat the best starter, in both detection and position. Most of this gain comes from our learned detector.

## Slide 5
Here is the danger the challenge warns about. A deliberately misconfigured denoiser wipes out weak columns. Our trust layer flags them as supported by the raw data, but missing: it recovers 96 percent of them, and 91 percent of its flags are right. At very low dose, the flags are much weaker.

## Slide 6
On synthetic data, invented columns are caught almost perfectly. On other materials it drops a lot, so there a flag is a hint, not a verdict. On the experimental images, our 95 percent uncertainty circles contain 94 percent of the errors.

## Slide 7
Our experimental false positives are edge columns missing from the references. On the Wei benchmark, our scale estimate failed on dumbbell lattices. A post-hoc fix helps there, but hurts some simple crystals.

## Slide 8
Don't trust the prettier image. Trust the evidence in the raw counts. Everything is frozen, hashed, and in one notebook.
