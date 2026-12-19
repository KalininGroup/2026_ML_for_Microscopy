# Task 1.8 input and results audit, 17 December

## Organizer instructions

Score each supplied mask using information available when predicting. A higher score means a better mask. The proofread candidate is the intended top choice on the public FIB-SEM cases. For the 3D collections, rank all supplied variants within each region of interest. Export the filenames best first, with a single CSV column named `file`. Scores, maps and the expert review queue can be separate artifacts. No reference score for label-free prediction is published. Organizers allow the supplied reference labels for supervised training on all three sets. Reserve whole cases for validation and identify any previously exposed data. The FIB-SEM release forbids using its upstream source dataset to identify the proofread candidate. [3D output format](https://mic-hackathon.slack.com/archives/C0CT8A6G4BS/p1797366835537769) · [Training clarification](https://mic-hackathon.slack.com/archives/C0CT8A6G4BS/p1797497745534399) · [FIB-SEM release](https://zenodo.org/records/24786597)

The organizers allow individual use cases or a general approach, including a slice-wise method for volumes. The 3D variants include synthetic modifications and retrained model outputs. The organizers caution that reconstructing their common reference by voting across variants misses the intended application of choosing among actual predictions. [Organizer clarification](https://mic-hackathon.slack.com/archives/C0CT8A6G4BS/p1797366739039029)

## Live Karla inventory

- FIB-SEM. In `/home/fpitlovic/Documents/mic-hackathon-3/bio-seg/dl_lamella`, all 676 image paths and 676 mask paths in labels.csv exist, covering four slots per image across 169 images. The three CSVs match publisher MD5 values. The hash-named preview in the Karla public cache also matches the publisher MD5. The images are extracted. A copy of the original data.zip was not located under the Karla Documents tree by publisher byte length.
- Synaptic vesicles. The ZIP central directory contains 47 images, 376 candidate segmentations and 5 reference volumes. The organizer holds the other references. [Zenodo 24830753](https://zenodo.org/records/24830753)
- Placental tissue. The ZIP central directory contains 20 images, 200 candidate segmentations and 2 reference volumes. [Zenodo 24831145](https://zenodo.org/records/24831145)
- The two 3D ZIPs are in `/home/fpitlovic/Documents/mic3-runs/extra-20261217T0125Z/inputs/1.8` as `CryoET_Synaptic_Vesicle.zip` and `dataset.zip`. Current lengths match earlier verified publisher-MD5 receipts. This audit enumerated members without rehashing the large ZIPs.

## Work already done

The Apple M5 laptop ran the original 73/169 2D intensity baseline. Karla replayed 83/169 for ranking by clusters of differing pixels. The mini later reproduced 86/169 with a boundary-junction rule on the same exposed cases. Its three additional hits arose from seven gains and four losses against the 83-hit rule. The mini also built full four-way rankings and a local review viewer. With the 83-hit rule fixed, the risk queue surfaced 23 incorrect choices among its first 34 cases, against 17.30 expected with random selection. Actual expert corrections and time savings were unmeasured. [Replayed comparison](../../../archive/swarm/karla-reports/reviews/01.md). Mini round-four report: `~/Documents/mic3-runs/1.8/20261217T004530Z/RUN.md`.

Historical scopes included 20-evaluation grants, fixed two-box and 34-image comparisons, synthetic tenfold targets, and a later aggregate-only audit with six lead starts and 12 compute minutes. The saved scope and results are in the mini execution-20261217T1059Z directory under jobs/1.8.json and 1.8/result.json. Those limits describe individual runs. The aggregate audit reports zero scored volumes in both 3D sets. No verified per-volume rankings for the real 3D releases or organizer-held scores were located.

The subsequent Karla worker ranked all 1,252 masks. See the [current results](../RESULTS.md) for all three datasets, including the reserved placenta regression and unscored organizer-held tests.
