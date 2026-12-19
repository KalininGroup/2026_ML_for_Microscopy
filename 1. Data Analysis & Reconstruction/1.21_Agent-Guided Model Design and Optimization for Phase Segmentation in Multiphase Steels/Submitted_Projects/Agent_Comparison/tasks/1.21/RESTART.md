# 1.21 · Compare how the development method changes steel phase segmentation

Running on **Slavica · personal Codex · Astra 6.2 · High reasoning · Fast service**. Fabijan delegated the scope choices below during batch preparation. [Batch instructions](../../shared/FABIJAN_PREPARED_2026-12-17.md)

## Organizer question and inputs

The SKKU brief asks for reproducible phase maps and ferrite and martensite area fractions from SEM. Its prepared DP800 benchmark has 143 training, 20 validation and seven internal-test pairs. The public Zenodo ZIP has 164 training pairs and seven testing pairs. Its own list splits the 164 into 131 and 33. The task-channel history supplied no official prepared membership. A participant’s results link cannot establish that membership.

[Organizer problem pool](../../shared/brief/problems.md) · [Organizer source](https://zenodo.org/records/11224127) ([file inventory](https://zenodo.org/api/records/11224127)) · [Supporting release](https://github.com/KalininGroup/2026_ML_for_Microscopy/tree/main/1.%20Data%20Analysis%20%26%20Reconstruction/1.21_Agent-Guided%20Model%20Design%20and%20Optimization%20for%20Phase%20Segmentation%20in%20Multiphase%20Steels) · [Task Slack](https://mic-hackathon.slack.com/archives/C0CRYKBBR2T)

## Earlier work and team restrictions

Karla verified the public ZIP. On our 144/20 proxy split, smoothed Otsu reached 0.680 overlap and gradient boosting reached 0.760. Fraction error fell from 6.68 to 4.83 percentage points. The earlier U-Net’s 0.812 came from a different evaluation. Proxy-only intake and the 18-start, 100-compute-minute allocation belonged to the old run. [Prior evidence and code](RESULTS.md)

## Decisions for the worker

Prioritize the organizer’s development comparison. Recover and hash the exact split if available. Preserve the three distinct rosters. Use the exposed public proxy for named development results while exact membership is unresolved.

Build one common starting model B0. Compare genuine researcher-led development B1, a single-model agent B2, and task-dependent model selection B3 on the same roster, labels, information and compute conditions. Keep label 255 out of scoring. Record phase overlap, fraction error, time, human interventions, literature used, model identities and observed token usage. Where authentic B1 history or an authorized second model is unavailable, mark the arm pending. An Astra worker acting out different roles cannot supply those observations.

## First review and final deliverable

Show a representative and a difficult field with original image, mask and prediction, and a per-arm table including missing observations. Deliver replayable phase maps, area fractions, split manifests and the matched comparison with each result labeled official-split or proxy.

Load be-delusional and use Hillclimb on the organizer outcome. Compare to the fixed baseline and independently replay frozen outputs on untouched cases where available. If all cases have prior exposure, report it. The first review is a progress update. Continue through the agreed deliverable.
