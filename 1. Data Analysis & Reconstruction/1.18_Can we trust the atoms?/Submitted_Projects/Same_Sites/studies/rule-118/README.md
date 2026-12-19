# A label-free rule for lost spacings, and what the cutoff actually does

16 December 2026 · Same Sites b0355d0 · Exploratory

The [evidence study](../evidence-118/README.md) showed that the starter's two orders of operation differ only in where the 0.25 cutoff falls. This folder tested whether that gives a per-spacing decision that needs no labels and no fitted model. The [protocol](PROTOCOL.md) was [hashed](protocol.lock.json) before any count. Every cohort had been scored before, so nothing here is confirmatory.

## The rule does not hold up

A raw spacing that loses an endpoint in the starter's pipeline was called recovered when both endpoints reappear on filtering first. The protocol asked for recovered spacings to be reference spacings at least 90% of the time.

| Cohort | Candidates | Failures | Recovered | Recovered that are failures | Share |
|---|---:|---:|---:|---:|---:|
| Synthetic, 404 parents | 136,505 | 23,660 | 1,769 | 642 | 36% (30–43%) |
| Ten experimental frames | 53 | 32 | 18 | 15 | 83% |
| Wei, 94 images | 93,096 | 1,614 | 0 | 0 | none |

Neither cohort reaches 90%, so the recovered class is not described as reliable. At the 1 px link used here, the cutoff accounts for 642 of 23,660 synthetic failures, under 3%, and for 15 of 32 on the ten frames. The evidence study counts 19 of 32 with a 2 px match to the reference. The two sets of 32 are different spacings with 26 in common, and 4 of the 19 return within 2 px but not within 1 px. The three recovered pairs on the ten frames that are not reference spacings join two matched reference columns that are not nearest neighbours. The synthetic images lose spacings for a different reason than the experimental frames do, and a rule built on the cutoff does not transfer. The shipped trust tool stays the better warning on synthetic and Wei images.

Where coordinates are known, the 642 recovered synthetic failures read 0.478 px mean error with the filtered-first value and 0.623 px with the raw fallback. Kept spacings read 0.317 px smoothed and 0.469 px raw.

## The cutoff control holds

The starter does not clip after scaling, so filtering first is the starter's own pipeline at another cutoff. That cutoff can be computed from the image. Running the starter at it returned the filtered-first detections to within 10⁻⁹ px in 4,832 of 4,842 synthetic images, all 10 experimental frames and all 94 Wei images. Six synthetic images fall outside the 0 to 1 range the finder accepts. The ten synthetic mismatches were not investigated; the finder's fixed 10⁻⁸ prominence floor does not rescale with the image and is a likely cause. The protocol said exactly; sub-pixel refinement differs in the last bits, so a tolerance was used.

| Cohort | Equivalent cutoff, median | 5th to 95th percentile |
|---|---:|---:|
| Synthetic | 0.201 | 0.152–0.226 |
| Ten experimental frames | 0.222 | 0.216–0.232 |
| Wei | 0.298 | 0.249–0.413 |

So the same nominal 0.25 means a different operating point on each dataset, and in opposite directions: lower than 0.25 on the synthetic and experimental images, higher on Wei.

Sweeping the starter's own cutoff on the ten frames (514 reference spacings):

| Cutoff | Spacings measurable | Precision | Recall | Extra | Missing |
|---|---:|---:|---:|---:|---:|
| 0.10 | 98.4% | 0.927 | 0.990 | 55 | 7 |
| 0.15 | 97.1% | 0.927 | 0.980 | 54 | 14 |
| 0.20 | 95.1% | 0.930 | 0.966 | 51 | 24 |
| 0.25, as shipped | 88.5% | 0.927 | 0.927 | 51 | 51 |
| 0.30 | 80.0% | 0.929 | 0.870 | 47 | 91 |
| Filtered first at 0.25 | 92.2% | 0.929 | 0.949 | 51 | 36 |

On these frames precision barely moves between 0.10 and 0.30 while coverage moves by 18 points. Filtering first is one point on this curve and not the best one. This sweep used the reference labels and ten frames from one dataset, so it shows sensitivity and does not pick a cutoff. On the synthetic images the same sweep trades precision for recall smoothly (0.969 and 0.946 at 0.10, 0.991 and 0.907 at 0.30).

## Post hoc: raw and smoothed at matched cutoffs

Added after the tables above were read, so it carries less weight. [posthoc.py](posthoc.py) sweeps the raw arm over the same cutoffs and adds agreement with the references. On the ten frames:

| Cutoff | Raw: measurable | Raw: extra | Raw: agreement (px) | Smoothed: measurable | Smoothed: extra | Smoothed: agreement (px) |
|---|---:|---:|---:|---:|---:|---:|
| 0.10 | 98.4% | 59 | 0.388 | 98.4% | 55 | 0.234 |
| 0.15 | 97.5% | 59 | 0.384 | 97.1% | 54 | 0.231 |
| 0.20 | 95.9% | 58 | 0.381 | 95.1% | 51 | 0.231 |
| 0.25 | 93.8% | 56 | 0.379 | 88.5% | 51 | 0.225 |
| 0.30 | 89.1% | 54 | 0.372 | 80.0% | 47 | 0.218 |

Agreement is over each setting's own measurable spacings. On the 406 spacings measurable in all ten settings it is 0.360 px raw and 0.215 px smoothed.

The 5.3 point coverage loss in the archived comparison appears at 0.25 and above. At 0.20 the smoothed pipeline measures 95.1% of reference spacings with 51 extra detections, against 93.8% and 56 for raw at 0.25. At 0.10 both arms measure 98.4% and the smoothed arm has four fewer extra detections. So on these ten frames the loss of measurable spacings after smoothing depends on holding the cutoff at 0.25 while smoothing lowers the peaks. The archived counts stand for the starter as shipped. The statement that 13 spacings are lost in both orders also holds only at the nominal 0.25.

On the synthetic images the smoothed pipeline measures more reference spacings than raw at every cutoff (87.4% against 86.1% at 0.25) with far fewer extra detections (2,995 against 91,441), while 23,660 individual raw spacings are still lost. Both are true: smoothing loses some spacings and gains more.

This used reference labels, fitted references and ten frames from one dataset. It shows that a single-cutoff comparison mixes the enhancement with a change of operating point. It does not choose a cutoff.

## Run

```
python -E -B count.py     # the rule, from saved detections
python -E -B control.py   # equivalence check and cutoff sweep
python -E -B posthoc.py   # raw-arm sweep, agreement per cutoff, reconciliation
```

BiFeO₃ has no saved filtered-first detections and was left out. No archived file changed.
