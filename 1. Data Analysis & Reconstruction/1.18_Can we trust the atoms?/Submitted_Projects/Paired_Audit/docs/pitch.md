# Can we trust the atoms?

[Watch in English](https://youtu.be/J8UPOrzKdXU) · [Ver en español](https://youtu.be/egNMDTie2NU) · [Transcript and storyboard](../presentation/STORYBOARD.md) · [Two-page paper](summary.pdf)

[![A column of atoms in a strontium titanate crystal. Play the English documentary.](figures/film-en.jpg)](https://youtu.be/J8UPOrzKdXU)

A bright spot in a crystal can reveal a column of atoms. If a microscopist could keep just half of a noisy image collection, how many reliable measurements could they preserve?

On 4,596 simulated views, the two patch models each retained **475 more images** meeting the F1 threshold of 0.80 than detector confidence, with 2,298 images kept. PixelFlow also caught **265 more unmatched peaks** than the plain patch model when reviewers inspected the lowest-scoring tenth of detections. In a separate test on **94 experimental images**, Gaussian smoothing cut mean position error by a third at 25,683 sites matched in both conditions.

## Try it on the crystal

Open the [interactive viewer](https://agnuxo.github.io/Trustworthy-Atoms/) and choose the Wei collection. Select `wei-0009` and inspect reference 342. Toggle Gaussian smoothing and follow the predicted centre relative to the reference mark. Then change the retention fraction to compare the rankings. The viewer shows individual examples and uses the complete evaluation cohorts for its tables. A [downloadable copy](../review.html) also works offline.

The [study](../README.md) includes uncertainty, transfer tests, sensitivity to noise and the conditions needed for adoption. The [reproduction guide](reproduction.md) explains how to verify the 23 prediction files on CPU.

## Film and accessibility

Each edition runs 2 min 16 s at 1920 × 1080 and 30 frames per second. Narration, titles and graphics follow the chosen language. Captures of the research viewer retain its English interface. Both films include timed captions.

|Language|Film|SubRip|WebVTT|Technical check|
|---|---|---|---|---|
|English|[MP4](video/Trustworthy-Atoms-118-EN.mp4)|[SRT](Trustworthy-Atoms-118-EN.srt)|[VTT](Trustworthy-Atoms-118-EN.vtt)|[JSON](video/QA-en.json)|
|Español|[MP4](video/Trustworthy-Atoms-118-ES.mp4)|[SRT](Trustworthy-Atoms-118-ES.srt)|[VTT](Trustworthy-Atoms-118-ES.vtt)|[JSON](video/QA-es.json)|

|Start|Chapter|
|---|---|
|00:00|A column of atoms|
|00:11|Choosing the most reliable half|
|00:23|What changes with the same detector?|
|00:36|A nine-pixel window|
|00:48|PixelFlow and local structure|
|01:01|Where to look first|
|01:18|A real crystal, before and after filtering|
|01:30|Measuring 94 experimental fields|
|01:47|Exploring the viewer|
|01:58|Reproducing all 23 prediction files|

[![Versión en español. Una columna de átomos en un cristal de titanato de estroncio.](figures/film-es.jpg)](https://youtu.be/egNMDTie2NU)

## Credits

**Francisco Angulo de Lafuente · Agnuxo1Lab** · [ORCID](https://orcid.org/0009-0001-1634-7063) · [Code and figures](../presentation/BUILD.md)

The [ParticleLocSeg](https://doi.org/10.5281/zenodo.10887716) and [Wei](https://doi.org/10.18126/E73H-3W6N) data are used under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Adaptations include crops, contrast scaling for display, filtering, point overlays and plots. See the [source notices](../NOTICE.txt) for authors, papers and software. Reference marks come from the supplied data. Predicted positions come from the challenge starter. All figures represent local measurements. The film includes both simulated and experimental fields.

Kokoro supplied the synthetic narration. The [original instrumental score](../presentation/score.py) was generated for these films. OpenAI ChatGPT and Codex assisted with development, analysis checks, drafting, graphics and production. Claude provided feedback on the protocol, selected error counts, the paper and the film script. One earlier editorial request reached its response limit. All coordinates, assignments and metrics were computed locally by the released numerical code.

The [earlier technical edition](https://github.com/Agnuxo/Trustworthy-Atoms/releases/tag/v1.0.0) preserves the same scientific results.
