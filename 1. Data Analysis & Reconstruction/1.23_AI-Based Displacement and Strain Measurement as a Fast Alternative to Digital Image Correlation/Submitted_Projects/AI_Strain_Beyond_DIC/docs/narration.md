# Narration (source text for the AI voice-over)

One section per slide of `docs/slides/deck.pptx`. Plain spoken English for text-to-speech:
no symbols, numbers written as they are said. Every number comes from `results/tables/`.

## Slide 1
Digital image correlation measures how a sample deforms between two microscope images. It is accurate, but slow. We trained a neural network to do it for every pixel, in about half a second.

## Slide 2
Each image should be analysed before the next one arrives. Classical correlation solves one optimisation per point: four and a half minutes per frame on our processor. And we must know where to trust it.

## Slide 3
Real images have no ground truth, so we made our own: microstructure textures warped by known fields, including bands, cracks and noise. A small network refines the displacement for all pixels at once. An ensemble of three gives a calibrated confidence.

## Slide 4
Against a carefully built subset correlation, the error drops from zero point zero three two to zero point zero two two pixels, and strain error falls by thirty percent. It also wins on finite element fields never seen in training, and it is almost five hundred times faster.

## Slide 5
Every pixel gets the probability that its error is below one tenth of a pixel. It is well calibrated, with an area under the curve of zero point nine eight, and it lights up exactly at cracks and bands.

## Slide 6
On a real nickel superalloy, both methods agree to about four hundredths of a pixel. On a very noisy image, correlation strain is mostly noise. Our field is six times smoother and shows the crack tip, but its confidence is low, and it says so.

## Slide 7
Where it fails: correlation is slightly better on uniform stretching. Inside open cracks every method fails, so cracks are flagged, not measured. And we had only two real pairs, with scan distortion stripes of about half a percent.

## Slide 8
Dense displacement and strain in under a second, with a map that tells you where not to trust it. Everything is in our repository. Thank you.
