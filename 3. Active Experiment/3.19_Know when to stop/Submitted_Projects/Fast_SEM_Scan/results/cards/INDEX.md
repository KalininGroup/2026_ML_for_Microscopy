# Region cards

Made on 15 Dec with `python -m ours.measure` (`src/ours/measure.py`) and its fitted rule, which is now `--rule fitted` (since 16 Dec the tool's default is the agreement rule of E12, and it refuses `--seed`, `--arm` and `--level` without `--rule fitted`). From the cached outer maps (`--from-cache`), budget level B100, each region its own fold for the high-dwell cap (cap 1, never binds). Evaluation cards (`--evaluate`) show the label fraction and the actual error; the label was read only after the decision was logged. Video cards are label-free.

Command per evaluation card: `python -m ours.measure --roi <region> --rule fitted --seed <k> --from-cache --arm <arm> --level B100 --evaluate --out results/cards/<folder>/seed<k> --dpi 85 --overlay-px 256`. Video cards: the same without `--evaluate`, with `--dpi 100 --overlay-px 384 --name <file stem>`. `--dpi 85` (1360 x 850 px) and the downscaled overlays keep this folder under 25 MB; the tool's defaults are 1600 x 1000 px cards and overlays at the image's own 1024 px.

The cards show the predicted error as the risk model gives it, a point estimate of the error (not a bound), and give tiles only to the views of the card's arm (no `se_low` tile on BSE-only cards).

Folders: `bse_only/` the BSE-only arm `bse_low -> bse_high` (deviation D1, post hoc), all 12 regions x outer seeds 0-2; `preregistered/` the preregistered arm `bse_low -> se_low -> bse_high`, the regions for which it requested at least one extra view on any seed (AsCast_Detail_Nital, AsCast_Detail_Vilella, AsCast_Overview_Nital, Q980_9h_AC_Detail_Nital), all three seeds; `video/` three label-free cards of the BSE-only arm. Every card has an overlay `<name>_overlay.png` (final mask on bse_low, and the label on evaluation cards); each folder has the tool's `decision_log.csv` (one row per step).

## Checks

**Model equals cache.** The tool's model path (`ModelPredictor`: the code of `ours.predict`, run now on cuda) on the real images of all 12 regions, outer models seed 0, views bse_low, bse_high and se_low (36 maps, one at a time), against the cached float16 maps and meta.json entries: max |difference| of the map 0 (0 pixels differing in the worst map); max |difference| of a member fraction (`member_fraction_p50`) 0; of `fraction_p50` 0. Checkpoint sha256 equal to the cache's: yes, all three.

Through the command line (default path, model run now, against `--from-cache`): AsCast_Detail_Vilella seed 1: accept, identical; AsCast_Detail_Nital seed 1: accept, identical; Q980_9h_AC_Detail_Nital seed 1: abstain, identical; AsCast_Detail_Nital seed 0: accept, identical.

**Tool equals E4, BSE-only arm vs `results/e4_bse_low_bse_high`.** 36 region-seeds (12 regions x seeds 0-2) with `--from-cache`: 46 decision-log rows compared column by column with the `B100` rows of E4's `decision_log.csv` (state, estimate, mode, model, model inputs, the seven features, predicted error, decision, reason, both costs; as written text) and the final state, stage, estimate, predicted error and accepted flag compared with E4's `ours@B100` rows of `policy_results.csv`: 0 mismatches in 1192 values. Actual errors from the labels equal E4's `error_pp` exactly.

**Tool equals E4, preregistered arm vs `results/e4`.** 36 region-seeds (12 regions x seeds 0-2) with `--from-cache`: 49 decision-log rows compared column by column with the `B100` rows of E4's `decision_log.csv` (state, estimate, mode, model, model inputs, the seven features, predicted error, decision, reason, both costs; as written text) and the final state, stage, estimate, predicted error and accepted flag compared with E4's `ours@B100` rows of `policy_results.csv`: 0 mismatches in 1258 values. Actual errors from the labels equal E4's `error_pp` exactly.

Both tool-vs-E4 comparisons were run again after the cards were regenerated with the changed card (point-estimate wording, tiles for the arm's views only): again 0 mismatches in 1192 and 1258 values, and every outcome identical to the first run.

## Video cards (label-free, BSE-only arm, outer seed 1)

- `video/1_accept_AsCast_Detail_Vilella_seed1.png`: plain accept at stage 1. Chosen without labels: the first region in the dataset's order accepted at stage 1 at seed 1. Its evaluation card `bse_only/seed1/AsCast_Detail_Vilella.png` shows actual error 4.66 pp.
- `video/2_rescue_AsCast_Detail_Nital_seed1.png`: bse_low rejected, bse_high requested, fused estimate accepted. Chosen with the labels: the first region at seed 1 where the rule did this and the label confirms that the bse_low estimate was outside 5 pp (5.95 pp) and the final estimate within it (1.78 pp). Q980_9h_AC_Detail_Nital at seed 1, suggested beforehand, abstains in this arm (next card).
- `video/3_abstain_Q980_9h_AC_Detail_Nital_seed1.png`: abstention (the BSE-only arm abstains only here, on seeds 1 and 2). The bse_low estimate was 8.76 pp off and the fused bse_low+bse_high estimate is 0.05 pp from the label, but its predicted error 7.28 pp is above 5 pp, so the rule abstained: a cautious abstention that was not needed (evaluation card: `bse_only/seed1/Q980_9h_AC_Detail_Nital.png`).

Commands that make the video cards with the model run now (GPU if available; add `--from-cache` to use the cache, identical output):

```
python -m ours.measure --roi AsCast_Detail_Vilella --rule fitted --seed 1
python -m ours.measure --roi AsCast_Detail_Nital --rule fitted --seed 1
python -m ours.measure --roi Q980_9h_AC_Detail_Nital --rule fitted --seed 1
```

Image-file mode on the same region (prints REQUEST bse_high, then ACCEPT with the same numbers as `--roi AsCast_Detail_Nital --rule fitted --seed 1`):

```
python -m ours.measure data/processed/images/AsCast_Detail_Nital__bse_low.npy --fold outer_AsCast --rule fitted --seed 1
python -m ours.measure data/processed/images/AsCast_Detail_Nital__bse_low.npy --high data/processed/images/AsCast_Detail_Nital__bse_high.npy --fold outer_AsCast --rule fitted --seed 1
```

## Every card

Estimate and predicted error at the final state; actual error = |estimate - label fraction| (evaluation cards only); right = accepted within 5 pp or abstained outside 5 pp.

| Card | Arm | Seed | Region | Decision | Final state | Estimate (%) | Predicted error (pp) | Actual error (pp) | Decision right? |
|---|---|---|---|---|---|---|---|---|---|
| `bse_only/seed0/AsCast_Detail_Nital.png` | bse_low -> bse_high | 0 | AsCast_Detail_Nital | accept (stage 2) | bse_low+bse_high | 62.6 | 2.11 | 0.51 | right |
| `bse_only/seed0/AsCast_Detail_Vilella.png` | bse_low -> bse_high | 0 | AsCast_Detail_Vilella | accept (stage 1) | bse_low | 41.2 | 1.70 | 4.62 | right |
| `bse_only/seed0/AsCast_Overview_Nital.png` | bse_low -> bse_high | 0 | AsCast_Overview_Nital | accept (stage 2) | bse_low+bse_high | 39.8 | 3.03 | 1.36 | right |
| `bse_only/seed0/AsCast_Overview_Vilella.png` | bse_low -> bse_high | 0 | AsCast_Overview_Vilella | accept (stage 1) | bse_low | 35.3 | 3.21 | 2.72 | right |
| `bse_only/seed0/Q980_0h_WC_Detail_Nital.png` | bse_low -> bse_high | 0 | Q980_0h_WC_Detail_Nital | accept (stage 1) | bse_low | 42.6 | 3.01 | 0.93 | right |
| `bse_only/seed0/Q980_0h_WC_Detail_Vilella.png` | bse_low -> bse_high | 0 | Q980_0h_WC_Detail_Vilella | accept (stage 1) | bse_low | 40.2 | 2.85 | 0.17 | right |
| `bse_only/seed0/Q980_0h_WC_Overview_Nital.png` | bse_low -> bse_high | 0 | Q980_0h_WC_Overview_Nital | accept (stage 1) | bse_low | 23.6 | 4.40 | 1.77 | right |
| `bse_only/seed0/Q980_0h_WC_Overview_Vilella.png` | bse_low -> bse_high | 0 | Q980_0h_WC_Overview_Vilella | accept (stage 1) | bse_low | 27.9 | 3.66 | 1.37 | right |
| `bse_only/seed0/Q980_9h_AC_Detail_Nital.png` | bse_low -> bse_high | 0 | Q980_9h_AC_Detail_Nital | accept (stage 2) | bse_low+bse_high | 28.1 | 2.50 | 0.28 | right |
| `bse_only/seed0/Q980_9h_AC_Detail_Vilella.png` | bse_low -> bse_high | 0 | Q980_9h_AC_Detail_Vilella | accept (stage 1) | bse_low | 19.7 | 3.26 | 0.41 | right |
| `bse_only/seed0/Q980_9h_AC_Overview_Nital.png` | bse_low -> bse_high | 0 | Q980_9h_AC_Overview_Nital | accept (stage 1) | bse_low | 16.3 | 4.43 | 4.56 | right |
| `bse_only/seed0/Q980_9h_AC_Overview_Vilella.png` | bse_low -> bse_high | 0 | Q980_9h_AC_Overview_Vilella | accept (stage 1) | bse_low | 18.0 | 3.64 | 3.58 | right |
| `bse_only/seed1/AsCast_Detail_Nital.png` | bse_low -> bse_high | 1 | AsCast_Detail_Nital | accept (stage 2) | bse_low+bse_high | 63.8 | 2.18 | 1.78 | right |
| `bse_only/seed1/AsCast_Detail_Vilella.png` | bse_low -> bse_high | 1 | AsCast_Detail_Vilella | accept (stage 1) | bse_low | 41.2 | 2.05 | 4.66 | right |
| `bse_only/seed1/AsCast_Overview_Nital.png` | bse_low -> bse_high | 1 | AsCast_Overview_Nital | accept (stage 2) | bse_low+bse_high | 39.2 | 3.56 | 1.94 | right |
| `bse_only/seed1/AsCast_Overview_Vilella.png` | bse_low -> bse_high | 1 | AsCast_Overview_Vilella | accept (stage 1) | bse_low | 35.0 | 3.04 | 2.47 | right |
| `bse_only/seed1/Q980_0h_WC_Detail_Nital.png` | bse_low -> bse_high | 1 | Q980_0h_WC_Detail_Nital | accept (stage 1) | bse_low | 43.2 | 3.05 | 1.48 | right |
| `bse_only/seed1/Q980_0h_WC_Detail_Vilella.png` | bse_low -> bse_high | 1 | Q980_0h_WC_Detail_Vilella | accept (stage 1) | bse_low | 40.4 | 2.81 | 0.43 | right |
| `bse_only/seed1/Q980_0h_WC_Overview_Nital.png` | bse_low -> bse_high | 1 | Q980_0h_WC_Overview_Nital | accept (stage 1) | bse_low | 23.6 | 4.38 | 1.72 | right |
| `bse_only/seed1/Q980_0h_WC_Overview_Vilella.png` | bse_low -> bse_high | 1 | Q980_0h_WC_Overview_Vilella | accept (stage 1) | bse_low | 28.1 | 3.59 | 1.56 | right |
| `bse_only/seed1/Q980_9h_AC_Detail_Nital.png` | bse_low -> bse_high | 1 | Q980_9h_AC_Detail_Nital | abstain (stage 2) | bse_low+bse_high | 27.9 | 7.28 | 0.05 | WRONG (abstained although within 5 pp) |
| `bse_only/seed1/Q980_9h_AC_Detail_Vilella.png` | bse_low -> bse_high | 1 | Q980_9h_AC_Detail_Vilella | accept (stage 1) | bse_low | 19.7 | 3.15 | 0.43 | right |
| `bse_only/seed1/Q980_9h_AC_Overview_Nital.png` | bse_low -> bse_high | 1 | Q980_9h_AC_Overview_Nital | accept (stage 1) | bse_low | 16.2 | 4.34 | 4.70 | right |
| `bse_only/seed1/Q980_9h_AC_Overview_Vilella.png` | bse_low -> bse_high | 1 | Q980_9h_AC_Overview_Vilella | accept (stage 1) | bse_low | 17.3 | 3.93 | 4.33 | right |
| `bse_only/seed2/AsCast_Detail_Nital.png` | bse_low -> bse_high | 2 | AsCast_Detail_Nital | accept (stage 2) | bse_low+bse_high | 64.8 | 2.29 | 2.79 | right |
| `bse_only/seed2/AsCast_Detail_Vilella.png` | bse_low -> bse_high | 2 | AsCast_Detail_Vilella | accept (stage 2) | bse_low+bse_high | 47.4 | 1.82 | 1.63 | right |
| `bse_only/seed2/AsCast_Overview_Nital.png` | bse_low -> bse_high | 2 | AsCast_Overview_Nital | accept (stage 2) | bse_low+bse_high | 40.8 | 3.54 | 0.30 | right |
| `bse_only/seed2/AsCast_Overview_Vilella.png` | bse_low -> bse_high | 2 | AsCast_Overview_Vilella | accept (stage 1) | bse_low | 35.3 | 3.04 | 2.80 | right |
| `bse_only/seed2/Q980_0h_WC_Detail_Nital.png` | bse_low -> bse_high | 2 | Q980_0h_WC_Detail_Nital | accept (stage 1) | bse_low | 42.4 | 3.08 | 0.69 | right |
| `bse_only/seed2/Q980_0h_WC_Detail_Vilella.png` | bse_low -> bse_high | 2 | Q980_0h_WC_Detail_Vilella | accept (stage 1) | bse_low | 40.3 | 2.83 | 0.31 | right |
| `bse_only/seed2/Q980_0h_WC_Overview_Nital.png` | bse_low -> bse_high | 2 | Q980_0h_WC_Overview_Nital | accept (stage 1) | bse_low | 24.2 | 4.26 | 2.37 | right |
| `bse_only/seed2/Q980_0h_WC_Overview_Vilella.png` | bse_low -> bse_high | 2 | Q980_0h_WC_Overview_Vilella | accept (stage 1) | bse_low | 28.2 | 3.57 | 1.63 | right |
| `bse_only/seed2/Q980_9h_AC_Detail_Nital.png` | bse_low -> bse_high | 2 | Q980_9h_AC_Detail_Nital | abstain (stage 2) | bse_low+bse_high | 27.9 | 6.71 | 0.08 | WRONG (abstained although within 5 pp) |
| `bse_only/seed2/Q980_9h_AC_Detail_Vilella.png` | bse_low -> bse_high | 2 | Q980_9h_AC_Detail_Vilella | accept (stage 1) | bse_low | 19.8 | 3.15 | 0.43 | right |
| `bse_only/seed2/Q980_9h_AC_Overview_Nital.png` | bse_low -> bse_high | 2 | Q980_9h_AC_Overview_Nital | accept (stage 1) | bse_low | 16.0 | 4.43 | 4.82 | right |
| `bse_only/seed2/Q980_9h_AC_Overview_Vilella.png` | bse_low -> bse_high | 2 | Q980_9h_AC_Overview_Vilella | accept (stage 1) | bse_low | 17.5 | 3.78 | 4.10 | right |
| `preregistered/seed0/AsCast_Detail_Nital.png` | bse_low -> se_low -> bse_high | 0 | AsCast_Detail_Nital | accept (stage 2) | bse_low+se_low | 65.5 | 1.36 | 3.47 | right |
| `preregistered/seed0/AsCast_Detail_Vilella.png` | bse_low -> se_low -> bse_high | 0 | AsCast_Detail_Vilella | accept (stage 1) | bse_low | 41.2 | 1.70 | 4.62 | right |
| `preregistered/seed0/AsCast_Overview_Nital.png` | bse_low -> se_low -> bse_high | 0 | AsCast_Overview_Nital | accept (stage 2) | bse_low+se_low | 43.8 | 4.01 | 2.67 | right |
| `preregistered/seed0/Q980_9h_AC_Detail_Nital.png` | bse_low -> se_low -> bse_high | 0 | Q980_9h_AC_Detail_Nital | accept (stage 3) | bse_low+se_low+bse_high | 27.7 | 4.01 | 0.10 | right |
| `preregistered/seed1/AsCast_Detail_Nital.png` | bse_low -> se_low -> bse_high | 1 | AsCast_Detail_Nital | accept (stage 2) | bse_low+se_low | 68.2 | 1.10 | 6.16 | WRONG |
| `preregistered/seed1/AsCast_Detail_Vilella.png` | bse_low -> se_low -> bse_high | 1 | AsCast_Detail_Vilella | accept (stage 1) | bse_low | 41.2 | 2.05 | 4.66 | right |
| `preregistered/seed1/AsCast_Overview_Nital.png` | bse_low -> se_low -> bse_high | 1 | AsCast_Overview_Nital | accept (stage 2) | bse_low+se_low | 59.1 | 1.43 | 17.96 | WRONG |
| `preregistered/seed1/Q980_9h_AC_Detail_Nital.png` | bse_low -> se_low -> bse_high | 1 | Q980_9h_AC_Detail_Nital | accept (stage 3) | bse_low+se_low+bse_high | 27.5 | 4.19 | 0.34 | right |
| `preregistered/seed2/AsCast_Detail_Nital.png` | bse_low -> se_low -> bse_high | 2 | AsCast_Detail_Nital | accept (stage 2) | bse_low+se_low | 69.1 | 1.21 | 7.05 | WRONG |
| `preregistered/seed2/AsCast_Detail_Vilella.png` | bse_low -> se_low -> bse_high | 2 | AsCast_Detail_Vilella | accept (stage 2) | bse_low+se_low | 47.6 | 1.24 | 1.79 | right |
| `preregistered/seed2/AsCast_Overview_Nital.png` | bse_low -> se_low -> bse_high | 2 | AsCast_Overview_Nital | accept (stage 2) | bse_low+se_low | 60.7 | 1.37 | 19.61 | WRONG |
| `preregistered/seed2/Q980_9h_AC_Detail_Nital.png` | bse_low -> se_low -> bse_high | 2 | Q980_9h_AC_Detail_Nital | accept (stage 3) | bse_low+se_low+bse_high | 20.3 | 4.15 | 7.50 | WRONG |
| `video/1_accept_AsCast_Detail_Vilella_seed1.png` | bse_low -> bse_high | 1 | AsCast_Detail_Vilella | accept (stage 1) | bse_low | 41.2 | 2.05 | n/a (no label) | n/a |
| `video/2_rescue_AsCast_Detail_Nital_seed1.png` | bse_low -> bse_high | 1 | AsCast_Detail_Nital | accept (stage 2) | bse_low+bse_high | 63.8 | 2.18 | n/a (no label) | n/a |
| `video/3_abstain_Q980_9h_AC_Detail_Nital_seed1.png` | bse_low -> bse_high | 1 | Q980_9h_AC_Detail_Nital | abstain (stage 2) | bse_low+bse_high | 27.9 | 7.28 | n/a (no label) | n/a |

bse_only: 36 evaluation cards, 34 accepted, 2 abstained, 0 wrong accepts.

preregistered: 12 evaluation cards, 12 accepted, 0 abstained, 5 wrong accepts: AsCast_Detail_Nital seed 1 (6.16 pp); AsCast_Overview_Nital seed 1 (17.96 pp); AsCast_Detail_Nital seed 2 (7.05 pp); AsCast_Overview_Nital seed 2 (19.61 pp); Q980_9h_AC_Detail_Nital seed 2 (7.50 pp).

Written 2026-12-15T01:43:02-05:00. 102 PNG files before this index; folder size 23.6 MB.

## Added 16 Dec: cards of the agreement rule (`agreement/`)

Made with the tool's default rule (`--rule agreement`, limit 2.5 pp; E12): the three outer models of the field's fold, no seed to choose. One row per step in `agreement/agreement_log.csv` (readings of the three models, range, decision, reason, beam so far); the decisions match E12 (`results/e12_seed_agreement_rule/summary.md`).

- `1_accept_fast_AsCast_Detail_Vilella.png`: fast readings 41.2, 41.2 and 43.0 %, range 1.81 pp: accepted from the fast scan.
- `2_slow_scan_then_accept_AsCast_Detail_Nital.png`: fast range 4.32 pp, slow scan requested; fused range 2.27 pp: accepted (63.7 %).
- `3_request_AsCast_Detail_Nital_files.png`: the same field given as an image file without `--high`, models run: the answer is REQUEST bse_high.

Commands of this form (the files above also used `--name`):

```
python -m ours.measure --roi AsCast_Detail_Vilella --from-cache --out results/cards/agreement
python -m ours.measure --roi AsCast_Detail_Nital --from-cache --out results/cards/agreement
python -m ours.measure data/processed/images/AsCast_Detail_Nital__bse_low.npy --fold outer_AsCast --out results/cards/agreement
```
