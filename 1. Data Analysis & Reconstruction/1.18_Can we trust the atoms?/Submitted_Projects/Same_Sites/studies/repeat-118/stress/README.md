# Cutoff losses and the match radius, against repeated-scan truth

17 December 2026 · Rohitdutt Pujari · challenge 1.18 · [Protocol](PROTOCOL.md), hashed before the sealed frames were scored for these experiments · [Parent study](../README.md)

Two experiments close the two limits of the parent study. One passes, one fails in part, and the parent's pass turns out to be robust to the match radius.

## A · Cutoff losses

At the shipped 0.25 cutoff, smoothing drops almost no real column in these series. The starter was therefore run at 0.55, a cutoff chosen on the pilot blocks to create cutoff losses. It is not the starter's setting. This tests the mechanism, not the shipped pipeline.

On the 17 sealed Zhang blocks there were 9,518 scored candidates. 7,137 were cutoff losses, and 5,908 of those were real (83%).

**A1. A spacing that returns when filtering first is real.** 817 of 830 returned spacings were real, 98.4% (interval 97.5 to 99.2). The bar was 90% with a lower end of 85%. It passes. On the second series all 59 returned spacings were real. The same rule reached 36% on synthetic images in [rule-118](../../rule-118/README.md), so its reliability depends on the images. How much it returns depends on the cutoff too: 817 of the 5,908 real cutoff losses here (13.8%) at 0.55, against 19 of the 32 lost spacings on the ten experimental frames at the starter's 0.25, counted with a 2 px match in the [evidence study](../../evidence-118/README.md).

The rule is precise and returns little: 14% of the real cutoff losses on Zhang and 30% on the second series. Most real columns lost to the cutoff stay lost when filtering first.

**A2. The evidence score does not clear enough.** It kept 99.0% of real cutoff losses and cleared 64.0% of spurious ones (interval 59.5 to 68.0). The bar was 80% cleared. It fails, as the pilot suggested it would.

| Rule at its pilot threshold | Real cutoff losses kept | Spurious cleared | Area under the curve |
|---|---:|---:|---:|
| Evidence score | 5848 of 5908 (99.0%) | 786 of 1229 (64.0%) | 0.957 |
| Pair length | 5806 of 5908 (98.3%) | 772 of 1229 (62.8%) | 0.914 |
| Cutoff margin | 5791 of 5908 (98.0%) | 419 of 1229 (34.1%) | 0.816 |
| Raw confidence | 5582 of 5908 (94.5%) | 37 of 1229 (3.0%) | 0.495 |

At these thresholds pair length clears about as many as the evidence score, though it ranks them less well (0.914 against 0.957). Raw confidence ranks cutoff losses at chance on Zhang (0.50) and weakly on the second series (0.64).

Second series, 326 cutoff losses, 194 real:

| Rule at its pilot threshold | Real cutoff losses kept | Spurious cleared | Area under the curve |
|---|---:|---:|---:|
| Evidence score | 194 of 194 (100.0%) | 97 of 132 (73.5%) | 0.989 |
| Pair length | 189 of 194 (97.4%) | 96 of 132 (72.7%) | 0.925 |
| Cutoff margin | 194 of 194 (100.0%) | 48 of 132 (36.4%) | 0.853 |
| Raw confidence | 135 of 194 (69.6%) | 65 of 132 (49.2%) | 0.640 |

## B · Match radius

The parent left out candidates with an endpoint 2 to 3 px from a column. Here its primary outcome is rescored with a match radius of 1.5 px and of 3 px, no band, and the same threshold.

| Series | Radius | Real spacings | Real kept | Spurious cleared | Meets 95% and 80% |
|---|---|---:|---:|---:|---|
| Zhang | 1.5 px | 563 | 98.9% (98.1 to 99.7) | 85.1% (83.1 to 87.1) | yes |
| Zhang | 3.0 px | 2883 | 96.3% (95.5 to 96.9) | 96.6% (95.9 to 97.1) | yes |
| Vasudevan and Duscher | 1.5 px | 82 | 100.0% (100.0 to 100.0) | 89.0% (87.4 to 90.6) | yes |
| Vasudevan and Duscher | 3.0 px | 362 | 98.9% (98.3 to 99.7) | 97.8% (97.4 to 98.1) | yes |

The bar is met at both radii on both series, so the parent's pass does not depend on the band. The post hoc bound of 51% assumed that every band candidate was a real spacing and that the score would treat it as the frozen threshold did. Why the 3 px result is so much better than that bound was not analysed.

Real spacings the score keeps differ from the consensus spacing by a median of 1.707 px at the 3 px radius and 0.995 px at 1.5 px. The score does not select the better-located spacings: the 108 real spacings it clears at 3 px have a smaller median difference (0.999 px). At 1.5 px it clears only 6, too few for a median to mean much.

## What these two experiments add

- With real truth, the return rule is reliable on bulk SrTiO₃ (98% and 100%) and returns a minority of the losses.
- The evidence score separates noise peaks from columns at the shipped cutoff, and that holds from 1.5 to 3 px. It does not clear enough spurious cutoff losses to be used for them.
- The candidate spacings, those with an endpoint that smoothing left without a partner, differ from the consensus by a median of 1 to 1.7 px (about 16 to 27 pm). This says nothing about spacings that smoothing kept. A kept candidate is not thereby real or precise: at the 1.5 px radius 2,777 of the 3,334 Zhang candidates the score keeps are spurious (83%), against 559 of 3,334 at 3 px (17%). The 80% bar is a share of spurious candidates cleared and hides this.

## Limits

Three departures from the protocol. It defines a cutoff loss by the smoothed maximum within 2 px, and the code uses a 5×5 pixel window around the rounded position, whose corners lie 2.8 px away. The sweep of cutoffs from 0.25 to 0.70 that led to 0.55 was not saved; only the 0.55 pilot is. And the parent's rule that 5 to 95% of candidates be real was not carried over: at 1.5 px only 563 of 19,245 Zhang candidates (2.9%) are real.

The 90th percentile of the length difference for real kept spacings is 2.01 px at 1.5 px and 3.06 px at 3 px on Zhang (1.68 and 2.84 px on the second series).

One field of view per series, perfect bulk crystal, lattice truth, thresholds from the same acquisition, starter finder only. The 0.55 cutoff is artificial. The sealed frames had been scored once at 0.25, and experiment B was designed after its likely answer was seen, which turned out wrong. No further experiment on this question follows.

## Reproduce

```
python -E -B verify.py
```

checks both locks and the output hashes and rebuilds `results.json` byte for byte from the saved rows. From the images, with `ZHANG118` and `VASUDEVAN118` set as in the parent:

```
python -E -B stress.py pilot
python -E -B stress.py run
python -E -B stress.py analyze
```
