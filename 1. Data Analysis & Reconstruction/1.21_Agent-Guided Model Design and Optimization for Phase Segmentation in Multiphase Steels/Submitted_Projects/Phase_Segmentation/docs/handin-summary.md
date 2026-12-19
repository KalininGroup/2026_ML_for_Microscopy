# Hand-in summary (DRAFT: fill every `___` after B2/B3 on the A100)

## What we built
An agent that improves a dual-phase-steel segmentation model by changing one training setting per try. It reads literature, proposes 2-3 cards, a critic picks one, the run is scored on the validation set, and an analyst looks at error maps to pick the next question. B2 uses one model for every role. B3 lets the main agent choose a model per sub-agent. Harness v3.0.0, see `docs/harness-v3.md`.

## Results (validation set, 3 seeds for B0, 1 run per agent track)
| track | platform | martensite IoU | mIoU | $ LLM | tries kept |
|---|---|---|---|---|---|
| B0 (no agent) | Colab A100 | 0.8080 ± 0.0043 | 0.8631 ± 0.0031 | 0 | n/a |
| B2 v3 | Colab A100 | ___ | ___ | ___ | ___ |
| B3 v3 | Colab A100 | ___ | ___ | ___ | ___ |
| earlier: B0 hub V100 / Colab L4 (v1.2) | | 0.8033 / 0.8004 (martensite IoU) | | | |

A100 B0 is a new reference. Its numbers are not comparable with the V100 and L4 rows, so each platform is compared with its own B0.
Speed table (A100 worker): ___

## What v1.2 taught us (`docs/analysis/v1.2-analysis.md`)
- 20 agent tries over 5 runs: 5 keeps, none by frac MAE; the keep threshold (+0.005) is about one L4 seed std.
- focal+dice and lr 0.001 hurt together (about -0.02 in 2 of 3 runs).
- U-Net++ halves the epochs in the fixed time budget.
- v3 changes made from this: ___ (fill from `docs/harness-v3.md`)

## Limitations
- Few seeds: single run per agent track, so differences inside the B0 seed range are not evidence.
- The validation set is a reconstruction of the official split (paper 131/33/7, official 143/20/7).
- Colab and hub platforms give different B0 means; results are only compared within one platform.
- Agent runs cost LLM money and depend on the literature search (rate limits fell back to keywords once).
- Analyst needs images; on the A100 setup they are produced inside Colab. ___ (confirm with Nichita)

## Where the files are
Weights: GitHub Release ___. Outputs: see `docs/harness-v3.md` §5.
