# Task 1.8 · Rank segmentation quality without ground truth at prediction time

Approved worker brief. Fabijan selected Karla and Codex Astra 6.2 High Fast.

## Objective and coverage

Given an organizer image or volume and its candidate masks, score every mask and order the candidates best first within that case. Ranking is the primary output. Flag suspect regions in the selected mask and prioritize cases for expert review as secondary outputs.

Use only challenge data. Start with both 3D collections, then complete the 2D collection. Use the existing Karla inputs and their recorded provenance. [Input audit and paths](research/input-audit-2026-12-17.md)

| Dataset | Cases | Masks to rank | Released reference |
|---|---:|---:|---|
| Synaptic vesicle cryoET | 47 volumes | 376 | 5 reference volumes |
| Placenta CT | 20 volumes | 200 | 2 reference volumes |
| Lamella FIB-SEM | 169 images | 676 | Public proofread choice for each image |

## Method and evaluation

Compare a fixed baseline that uses no reference labels for training with a ranker that may learn from the released labels. Use image evidence to assess each candidate. Agreement between candidates can serve as a comparison. The organizer cautions that voting to reconstruct a common source mask rewards how the 3D variants were generated. Use the supplied challenge images and masks without identifying answers through filenames, the upstream SEM dataset or the answer key at prediction time. [Organizer guidance](https://mic-hackathon.slack.com/archives/C0CT8A6G4BS/p1797366739039029) · [Supervised training permission](https://mic-hackathon.slack.com/archives/C0CT8A6G4BS/p1797497745534399)

Keep all slices, crops and masks of each evaluation volume together and outside training and tuning. On SEM, group by acquisition batch where possible. Record splits and prior exposure. For each labeled 3D volume, compare predicted order with overlap against the reference, for example Dice. Show whether the first pick was best and how much overlap it lost to the best available candidate. Report the five and two reference cases individually and separately by dataset. Provide rankings and uncertainty for the other volumes. On SEM count proofread masks ranked first out of 169 and compare against the recorded 73, 83 and 86 correct choices on exposed data.

Worker and reviewer load be-delusional and use Hillclimb. Target the largest observed real ranking failure against a fixed baseline. Use hillclimb verify with the runnable local scorer. Independently replay frozen outputs on untouched cases where available and disclose reused cases. Confirm higher ranks consistently represent better predicted masks when candidate order changes. Historical run limits and synthetic targets do not govern this restart.

## First review

Show a coverage table for all three datasets and a sample 3D submission CSV. For each dataset show one convincing ranking and one misleading or ambiguous ranking. Include the source image or volume slices, competing masks, predicted error region, and the reference comparison where available. Explain why the quality metric preferred its first choice and which failures the expert queue would surface. Identify provisional results and pending cases.

## Deliverables

Export all 3D rankings best first within each ROI with the single CSV header `file`. Preserve candidate filenames and verify each appears exactly once in its case. Provide all four ranks per SEM image, with the selected proofread candidate recorded as a prediction. Keep numeric scores, uncertainty, error maps and review priorities in separate outputs. Deliver runnable code, replay commands and per-dataset coverage and evaluation results. The organizer-held tests remain unscored locally. [Organizer export instructions](https://mic-hackathon.slack.com/archives/C0CT8A6G4BS/p1797366835537769)
