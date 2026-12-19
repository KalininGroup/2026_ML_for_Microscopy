# Narration

Spoken text for `docs/slides.md`, read by a synthetic voice (ElevenLabs). Numbers come from `results/scoreboard_dev.csv` and `results/metadata_only.json`.

## Slide 1

Three series of a frozen protein. On the left, only the stage moved. In the middle, the microscope's astigmatism changed. On the right, the electron beam is damaging the specimen. Can we tell them apart automatically?

## Slide 2

Each case has five images, two seconds apart, with the stage log, the voltage and the dose. The answer is sample, instrument, or beam, and an automatic microscope needs it before trusting its images. Only thirty cases are labelled.

## Slide 3

In this benchmark, specimen, voltage and dose already identify every labelled beam case: ten out of ten, without reading a pixel. No protein case lies in the grey gap. So the images matter for the harder question: sample, or instrument?

## Slide 4

For that, we decide like a microscopist. Does the defect stay fixed on the detector? Does the stage log explain the motion? Are the aligned frames equal, up to counting noise? Every answer carries its reason.

## Slide 5

The public baseline scores fifty-one. Our rules score eighty-nine. We added the dose rule after seeing errors on these same cases; without it, we get seventy. Between sample and instrument, we get sixteen out of twenty.

## Slide 6

We also gave Claude the same measurements as tools, plus the simulator. Here, it tests two hypotheses, and catches an instrument change our rules missed. It scores eighty-seven: with thirty cases, we cannot tell it apart from the rules. But it explains every case.

## Slide 7

Where does it fail? In graphene, a detector defect makes our test jump forty-fold. But some unchanged crystals also look like instrument changes, and our rules get three of them wrong. With so few cases, we expect a lower score on the hidden test.

## Slide 8

In short: here, metadata identify the beam cases, and physics tests on the images decide between sample and instrument. Code, agent traces and pre-registration are public. Thank you.
