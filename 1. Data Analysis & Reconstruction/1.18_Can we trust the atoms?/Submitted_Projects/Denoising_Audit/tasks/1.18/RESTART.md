# 1.18 · Can we trust the atoms?

Approved worker brief. T3 launched the worker on Karla on 17 December 2026. Run on Karla through T3 with personal Codex, Astra 6.2, high reasoning, Fast. Use the Agent SDK setup used for prior Karla workers. Record the effective host, account profile, model, effort and service tier at launch.

## Question and baseline

Identify atomic columns that disappear, appear or move after enhancement, and predict where the resulting measurement is unreliable using only inputs available at inference. Apply the same column finder with identical parameters to raw and enhanced images. Begin with the organizer’s raw versus Gaussian comparison. A better denoiser or a separate raw-image detector is secondary. Report position error alongside misses and extras so improvements among surviving columns can be interpreted.

## Data on Karla

Fetch all eight files of the linked ParticleLocSeg Zenodo release plus the Wei HDF5. Reuse verified cache entries. Record source, version, byte count, checksum, role and eventual use for every file. For an unavailable file, keep recovery open and continue with the available inputs. Use only organizer-linked data and weights. Check the training provenance of weights before making transfer claims. Pin the organizer starter with the Wei correction (cd3a2869 or a documented successor). Use its converter and scorer. [Data guide](https://github.com/DL4EM/michack3-trustworthy-atoms/blob/cd3a2869/data/README.md) · [ParticleLocSeg inventory](https://zenodo.org/records/10887716) · [Wei record](https://doi.org/10.18126/E73H-3W6N)

- Replay the ten labeled ParticleLocSeg experimental images and the historical 30-scene synthetic subset. Label the ten real images and the previously scored synthetic test scenes as exposed.
- Prepare the entire 500-scene noise ladder (6,000 images). Preserve the organizer split, keep each scene’s variants together, and report grouped validation and test separately. The additional 10,000 synthetic training images are available for model development.
- Use the corrected Wei raw subset for experimental transfer after freezing the method. The audited version retains 94 of 104 experimental records. Track the exclusions, keep repeated views grouped and report by material. Use physical distances only where calibration is verified.
- Inventory the 968 supplementary TIFFs and four published weight files. Use the TIFFs for visual and repeated-view checks wherever reference coordinates cannot be verified. Report the scope of any quantitative claim.

## Evaluation and first private review

For each image, pair raw and enhanced detections through their common reference matches. Mark newly missed columns, recovered columns, unmatched extras and displacements of retained columns. Preserve ambiguous matches. Produce both local warning overlays and the image confidence required for the organizer CSV. Use the official two-pixel matching radius, full-coverage precision, recall and F1, missed and extra counts, matched-position error, and the organizer’s failure rate and reliable yield at 25%, 50%, 75% and 100% requested image coverage. Report actual coverage. A successful image has F1 of at least 0.8. [Evaluation protocol](https://github.com/DL4EM/michack3-trustworthy-atoms/blob/cd3a2869/docs/evaluation.md)

First show Fabijan a labeled real crop on identical axes, raw and Gaussian side by side, with reference positions, lost, extra and shifted columns, and the method’s own warnings. Give the image ID, crop coordinates, the reason for selecting it and counts across all ten images. Reconcile the historical 25 versus 51 misses and mean matched error of 0.4103 versus 0.2609 pixels. If every image passes the shared threshold, show whether confidence ranks column-level damage as a separate diagnostic. Send this as a progress review while work proceeds.

## Implementation and handoff

Load be-delusional and use Hillclimb to target the largest observed development failure. Compare candidates with the fixed finder and starter confidence on the same scenes. Use hillclimb verify with the organizer scorer, or document and run the equivalent replay if the wrapper is unavailable. Freeze choices before experimental transfer. Have a reviewer independently replay the selected method on untouched cases and disclose prior exposure. Retain null, mixed and adverse results. Historical start counts, compute allowances, separate-export requirements and tenfold targets are retired.

Deliver the runnable method and notebook, environment and replay command, inventory and split manifest, predicted coordinates and image confidence, full and selective score tables, annotated figure and a short interpretation of what the evidence supports. Report newly evaluated synthetic test scenes and corrected Wei transfer separately from the exposed replay. A mixed transfer result is a valid conclusion.
