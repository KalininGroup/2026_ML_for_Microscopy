# Narration script for the 2-minute video

Slide-by-slide script for `Presentation_2min.pptx` (the same text is in each slide's speaker notes).
Slides 1–6 and 8 shorten the frozen `PRESENTATION.md` script with the same numbers; it says "pre-specified" where the frozen script says "pre-registered" (no external preregistration exists). Slide 7 adds the post-freeze Wei benchmark check (separate supplement).
It runs 265 words. Times below are the actual times in the MP4 video (synthetic voice, about 134 words per minute including pauses): total **1:58**; exact subtitle times are in `Presentation_2min.srt`.

| # | Slide | Start–end | Words |
|---|---|---|---:|
| 1 | Can we trust the atoms? | 0:00–0:08 | 19 |
| 2 | Same detector, two views | 0:08–0:19 | 30 |
| 3 | Fusion did not help on synthetic data | 0:19–0:30 | 25 |
| 4 | Agreement ranks failures | 0:30–0:56 | 52 |
| 5 | Why the official confidence fails | 0:56–1:05 | 24 |
| 6 | Disagreement depends on the domain | 1:05–1:15 | 19 |
| 7 | Independent check: the Wei benchmark | 1:15–1:38 | 50 |
| 8 | Limits and reproducibility | 1:38–1:58 | 46 |

## Script

**[1] Can we trust the atoms?** (0:00–0:08)

Can we trust the atoms? When an atom-column finder fails, does it know? I tested a model-free warning signal.

**[2] Same detector, two views** (0:08–0:19)

I ran the official baseline detector twice: on the raw image and after light Gaussian smoothing. Disagreement between the views is a warning sign; agreement is not proof of correctness.

**[3] Fusion did not help on synthetic data** (0:19–0:30)

First, fusion did not help: with every choice frozen on synthetic validation, the Gaussian view alone was best, with one failure in 252 test images.

**[4] Agreement ranks failures** (0:30–0:56)

Main result: agreement correlates with per-image F1 at 0.61; the official confidence, near zero. In a pre-specified replication on 470 new synthetic scenes, the most-trusted quarter contains 0.14 percent failures under agreement, but 6.9 percent under the official confidence, worse than random. My pre-specified primary score, Combined, was a weaker failure flag.

**[5] Why the official confidence fails** (0:56–1:05)

Why? Post hoc, I found that on heavily clipped images the noise estimate drops to zero, so confidence becomes one; every such image failed.

**[6] Disagreement depends on the domain** (1:05–1:15)

On the ten exploratory experimental images, disagreement means smoothing suppresses real columns; Gaussian false positives sit at the border.

**[7] Independent check: the Wei benchmark** (1:15–1:38)

After the freeze, under a protocol hashed in advance, I tested the independent Wei benchmark. The detector transfers poorly: 53 of 94 images fail. Agreement still tracks F1, at 0.63, but is statistically indistinguishable from the official confidence, at 0.56. When both views miss the same columns, agreement stays high.

**[8] Limits and reproducibility** (1:38–1:58)

Limits: the experimental images were explored before freezing, the replication shares its simulator, and Wei is one dataset. Everything is frozen, hashed and recomputed exactly. Agreement is a strong synthetic failure flag; on real data, a warning sign, not yet better than the detector's own confidence.

## Recording notes

* Advance the slide at the start of each block; slides 4 and 5 carry the main result and deserve the most time.
* Say “pre-specified” and “post hoc” where the script does: the distinction is part of the scientific claim.
* The synthetic results are the primary evidence; present the experimental results (slides 3 and 6) as exploratory.
* Slide 8 must keep the sentence on prior exploration of the experimental images.
* Slide 7 (Wei) is a post-freeze supplement: say "after the freeze"; its numbers come from `trust_atoms_wei_supplement/outputs/wei_eval/wei_results.json` (see `Supplementary_Wei_Addendum.pdf`).
* Every other number in the script appears in `outputs/summary_tables.md` or `outputs/supplementary_tables.md`.
* The MP4 video uses an AI-generated voice reading this script, with burned-in subtitles; the exact subtitle timings are in `Presentation_2min.srt`.
