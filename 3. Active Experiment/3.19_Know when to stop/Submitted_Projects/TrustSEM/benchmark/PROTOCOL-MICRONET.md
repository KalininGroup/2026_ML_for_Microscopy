# Written protocol (preregistration) MicroNet (16 Dec ~19:30, written BEFORE running)
> English translation (17 Dec 2026) of the Spanish original, which remains in the git history; numbers, rules and verdicts are unchanged.

**Hypothesis:** features learned on micrographs (MicroNet, frozen ResNet18) carry over from one specimen to another better than the
14 hand-made features of method B.

**One single configuration (M1):** view `bse_low`; `normalize` from the starter (percentiles 1-99); gray repeated in 3 channels and
normalized with the ImageNet mean/deviation (those used by the author of the weights); patches of 256 px with 32 px of margin;
features from the layers conv1 (relu), layer1, layer2 and layer3, interpolated to the size of the image; WITHOUT per-image rank.
Classifier: the same random forest as B (120 trees, depth 16, leaf 30, balanced, 8000 pixels per photo, cut 0.5,
seed 12345). Internal bench, no extra data, cost the same as B.

**Counts as an improvement** only if internal MAE <= 12.96 (B = 13.96) and no specimen worsens by more than 2 pp.
**Refuted** in any other case. No layers, patches or thresholds are tried until it comes out well.
If it complies: it is repeated with seeds 1, 2 and 3 and all must comply. Even so it is exploratory: the delivered method remains
B and the held-out evaluation is not run again. Cap: 3 hours (until ~22:30).

**Always reported:** error per specimen, IoU no (the bench does not give it), dispersion, correlation, risk (P2 and P5), time and
GPU memory.

## Result (16 Dec ~19:40): REFUTED
Internal MAE **19.66** (B 13.96) · AsCast 23.74 · 0h 28.16 · 9h 7.09 · dispersion 1.04 · correlation -0.22 · P5 p=0.317.
74 s, 0.08 GB of GPU. Diagnosis (`diagnostic_micronet.py`): within the same specimen IoU 0.635 (B 0.686), so the
features are wired correctly; on changing specimen it falls to 0.540 (B 0.586). No variants are tried.

Limit (consultation with Fable and MiMo): the features and the rank normalization change at the same time; the result holds for the
whole configuration, not for MicroNet in general. Consultations in ../notas/consultas/MICRONET-*.md.
