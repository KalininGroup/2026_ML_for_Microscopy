# Presentation — 2-minute video script and slide outline

The script runs about 300 words, roughly 2 minutes at a brisk pace (150 words per minute). Every number comes from the
notebook.

## Slide outline

| # | Slide | Visual | Time |
|---|---|---|---|
| 1 | Can we trust the atoms? | Title, the question, one sentence of the method | 0:00–0:15 |
| 2 | Same detector, two views | One experimental image: Raw and Gaussian detections overlaid (Figure 3a) | 0:15–0:35 |
| 3 | Fusion did not help | Figure 1 (F1 vs error; FP/FN bars) | 0:35–0:55 |
| 4 | Agreement ranks failures; official confidence does not | Figure 2 top row + Figure S1(a) | 0:55–1:25 |
| 5 | Why the official confidence fails (post hoc) | Figure 3c (saturated failure image), rank 1/252 vs 243/252 | 1:25–1:40 |
| 6 | What disagreement means depends on the domain | Experimental border FPs; ROI table (post hoc, descriptive) | 1:40–1:52 |
| 7 | Limits and reproducibility | Limitations bullets; "frozen → hashed → recomputed exactly" | 1:52–2:00 |

## Script

**[1]** Can we trust the atoms? When an atom finder fails, does it know? I tested a simple,
model-free warning signal.

**[2]** I ran the official baseline detector twice on every image: once on the raw image, once
after light Gaussian smoothing. Where the two views agree, I trust the result. Where they disagree,
something may be wrong.

**[3]** First, fusion. I froze every choice on synthetic validation scenes before evaluating the synthetic test set. On
synthetic test data, the Gaussian view alone gave the best F1, 0.97; adding raw-only columns
brought in mostly false positives. On ten experimental images, union scored slightly higher, so
the detection ranking depends on the domain.

**[4]** The main question is reliability. Cross-view agreement correlates with per-image F1 at
0.61; the official confidence is near zero. I then ran a pre-registered replication on 470 unseen
synthetic scenes. Among the 25 percent most-trusted images, agreement lets through 0.14 percent
failures, and the official confidence 6.9 percent, worse than random. My pre-registered primary
score, which also penalizes displacement, was best for localization error but not for catching
failures.

**[5]** Why does the official confidence fail? A post-hoc look at the failures shows that on heavily clipped images its noise estimate drops
to exactly zero, so confidence becomes one. Every such image was a failure.

**[6]** On experimental data, disagreement means something else: smoothing suppresses real
columns. And, descriptively, every false positive of the Gaussian view sits within 2 pixels of the
image border, which suggests a boundary or labelling convention rather than a proven label error.

**[7]** Limits: there are only ten experimental images, none of them fail, and I had explored
them before freezing the method, so they are not an independent test. The replication uses
the same simulator. Everything is frozen, hashed, and recomputed exactly from the data. Agreement
is a useful synthetic failure flag; experimental confirmation is still needed.
