# Figures and tables (worker 2)

Everything in this folder is made by a script in `scripts/plots_*.py`. Do not edit the
files by hand: change the script and rerun it. All numbers come from results folders:
the starter's (`scripts/run_baseline.py`) and ours (Alexander's `scripts/save_trust_results.py`,
recomputed with masks by `scripts/plots_trust_rule.py`, which uses his own functions,
imported and never changed, and checks every row against his file).

**Sized for the report.** Every figure is 6.5 inches wide (a Letter or A4 page with
1-inch margins), with 7-9.5 pt text. Charts are saved at 300 dpi, the photo figure at
200 dpi. Insert them at the full text width (Google Docs: Image options → Size → width
6.5 in) and the text stays readable. Colors are colorblind-checked; at most 3 methods per figure.
The pictures for the video are the exception, see [Pictures for the video](#pictures-for-the-video).

## Make everything again

From the repository root, with the virtual environment active.
First the results (the `results/` folder is not in git, so every computer makes its own):

```powershell
# starter baselines, about 2 minutes each
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain
# our method (Alexander's steps 8b and 9), about 2 minutes each
python scripts/trust_budget_curve.py
python scripts/save_trust_results.py
# the same rows plus IoU and per-region details; checks them against the two files above
python scripts/plots_trust_rule.py
```

Then the figures and tables (seconds each, the results table about a minute):

```powershell
python scripts/plots_tradeoff.py        # main figure: error vs cost
python scripts/plots_examples.py        # what the trust rule decided on 3 regions
python scripts/plots_regions.py         # all 12 regions, fast vs slow scan, ring = answer kept
python scripts/plots_warnings.py        # do the warning lights flag the bad first guesses?
python scripts/plots_results_table.py   # the results table for the report (.md and .csv)
python scripts/plots_random_seeds.py    # starter's random control for seeds 0-19
```

Last, the pictures for the video (seconds each). They read `figures/results_table.csv`,
`results/public_otsu` and `results/trust_rule_full`, so run them after everything above:

```powershell
python scripts/plots_video_scene1.py    # title: fast and slow photo of the same spot
python scripts/plots_video_scene2.py    # three samples, carbide outlined, the two numbers to beat
python scripts/plots_video_scene3.py    # how we measure: photo, blurred, dark = carbide
python scripts/plots_video_scene4.py    # one region: the starter's miss, our warning lights, the slow photo
python scripts/plots_video_scene5.py    # does it work: error against slow photos bought, ours against random
python scripts/plots_video_scene6.py    # our limits, the GitHub link, the credits
```

## What is here

| File | Made by | Shows |
|---|---|---|
| `tradeoff.png`, `tradeoff_table.md` | `plots_tradeoff.py` | **The main figure the challenge asks for.** Error vs cost. Ours: always fast scan, the worry order (Alexander's step 8b: the slow scan for the 1, 2 or 3 most worrying regions of each specimen, triangles on a line), the trust rule (step 6, one region at a time, star) and always slow scan. Each choice is compared with a random choice that buys the same number of slow scans per held-out specimen (hollow diamonds = exact average over all random picks; band or bar = from the lowest to the highest error of all possible random picks). The starter (Otsu + quality gate) is drawn the same way. Coverage is 100% everywhere except the starter's quality gate + abstain, which is off the chart and labeled. The table also has the best possible choice (uses the answers). |
| `examples.png` | `plots_examples.py` | What the trust rule decided on 3 held-out regions, fast scan on top, slow scan below: a warning light is on and the slow scan fixes the first guess (AsCast_Detail_Nital); both lights are calm and the fast answer is accepted (Q980_0h_WC_Overview_Vilella); the slow scan is bought but the answer is still 13 pp off (Q980_0h_WC_Overview_Nital; 87% of its wrongly added pixels are retained austenite, from the 7-class mask). Masks rebuilt and checked against `decisions.csv`. |
| `regions.png`, `region_table.md` | `plots_regions.py` | All 12 regions: error with the fast and with the slow scan. Ring = the answer our trust rule or the starter's quality gate kept. It also shows the false alarms on Q980_9h_AC (slow scan bought for 3 regions whose fast answer was already within 5 pp). The table adds each method's risk score (ours: the worry score). |
| `warnings.png`, `warnings_table.md` | `plots_warnings.py` | Alexander's two warning lights (nudge, step 5a; disagree, step 5c) against the real error of the first guess, and "accept the calmest regions first" for both lights and the worry score (max of both) vs best possible and random order. A diagnostic over all 12 regions. |
| `results_table.md`, `results_table.csv` | `plots_results_table.py` | **The results table.** Every method and policy: slow scans, cost, MAE (all and per specimen), coverage, wrong stops (both denominators), IoU, and for each of our choices the random control (exact average, seeds 0-19, the range of all possible random picks and how many of them beat the choice) and the best possible choice. The CSV is for pasting into the report. |
| `trust_rule_decisions.md` | `plots_trust_rule.py` | Per region: both warning lights, the worry score and its rank, what each of our policies chose, the errors, and the trust rule's limits N and D per held-out specimen. |
| `random_seeds_table.md` | `plots_random_seeds.py` | The starter's random control for seeds 0-19 and its exact average over all random picks, rebuilt from saved results. Checked: reproduces the benchmark's own seed exactly. |

Figure 1 = `tradeoff.png`, Figure 3 = `regions.png`, Figure 4 = `examples.png`, Table 1 =
`results_table.md` / `.csv`. There is no risk-coverage figure (abstaining): our method never
gives up (decision of Dec 16 in DECISIONS.md: no fair test is possible with 3
specimens). The starter's abstain result is in `tradeoff.png` and the table; the closest
diagnostic for us is the third panel of `warnings.png`.

## Pictures for the video

One picture per scene of `report/video_script_simple.md`.

These are **not** sized for the report. Each one is 1920 × 1080 pixels (16:9), with big text and
few words. The shared helpers are in `scripts/plots_video_common.py`. No number is typed in by
hand: the overall numbers are read from `results_table.csv`, the numbers of one region from the
results folders. A script that colours in carbide builds the map again with the starter's or
Alexander's function and stops if the map does not give the saved carbide %.

The same colours on every picture: **blue fill** = what the computer calls carbide,
**green outline** = the real carbide (answer mask), **orange** = wrongly counted as carbide.

| File | Made by | Shows |
|---|---|---|
| `video_scene1.png` | `plots_video_scene1.py` | The title picture: "Fast first, slow if unsure", our names, "Chalmers · Student team · Problem 3.19", and the fast (0.3 µs) and the slow (10 µs) BSE photo of the same spot (the middle of Q980_0h_WC_Overview_Nital). The two photos are not perfectly on top of each other, so the script measures the shift (it prints it: the slow photo sits 15 pixels lower and 4 further right) and cuts the slow photo at the matching place. The dwell times on the labels are read from `data/processed/index.json`. |
| `video_scene2.png` | `plots_video_scene2.py` | Why it is hard: the fast BSE photo (Detail, Vilella) of each of the three samples, on the same gray scale, real carbide outlined. Text: guess the average 14.3 points off, starter code 15.7 and 20.1 points off (its two methods, Otsu and the fixed cut-off, both on the fast scan). |
| `video_scene3.png` | `plots_video_scene3.py` | How we measure, on Q980_9h_AC_Detail_Vilella: fast photo → blurred → dark = carbide (Alexander's step 2). Text: fast photo, darkness, 10 points off; slow photo, darkness + smoothness, 4.5 points off. |
| `video_scene4.png` | `plots_video_scene4.py` | Knowing when to worry, on AsCast_Detail_Nital: the starter's answer on the fast photo (51 points off, its risk score 0), our two warning lights (nudge calm, disagree alarm), and our answer on the slow photo (48 → 2 points off). These are the numbers of one region, the same as in `region_table.md`. |
| `video_scene5.png` | `plots_video_scene5.py` | Does it work: `tradeoff.png` made simple for the video. Average error against the number of slow photos we buy (0, 3, 6, 9, 12 of 12). That is the same picture as error against beam time, because every slow photo adds the same beam time. Labels: always fast 10 points off, our picks (the most worrying spot of each sample, 3 of 12) 5.3, random picks with the same 3 slow photos 8.6 (the exact average over all random picks), always slow 4.5. Left out to keep it simple, and all in `tradeoff.png`: the trust rule, the starter, the random picks for 6 and 9 slow photos, and how much random picks spread. |
| `video_scene6.png` | `plots_video_scene6.py` | Limits and thanks: the slow photo of Q980_0h_WC_Overview_Nital (still 13 pp off) with the pixels we wrongly count as carbide in orange, three limits, the GitHub link, and the credits for the starter code and the HCCI dataset. |

## How to read the numbers

- **MAE**: |measured − correct| carbide area fraction in percentage points, over the regions that
  got an answer; averaged within each held-out specimen, then over the 3 specimens.
- **Cost**: dwell time × pixels for every scan taken, divided by the pixels: µs of beam time per
  pixel. The fast scan (0.3 or 0.5 µs) is always taken first, so a slow scan (10 µs) adds to it.
- **Random control**: buys exactly as many slow scans per held-out specimen as the policy it is
  compared with, for random regions. We show the exact average over all random picks (no dice),
  the range of all possible random picks, and the range over seeds 0-19 with the starter's own
  procedure (`budget_matched_random`, docs/evaluation.md point 10). The starter is shown the same
  way; its single benchmark seed (17) is in the tables. All are computed from the rows by
  `plots_random_seeds.py`.
  **The seeds range is narrower than the real range of random picks.** The starter's procedure uses
  the same seed in every fold, so the picks in the three specimens are tied together and the 20
  seeds give only 4 to 6 different outcomes. `results_table.md` therefore also covers ALL possible
  random picks (64 ways to give one slow scan per specimen): it gives their lowest and highest MAE,
  and how many of them have a lower MAE than the choice they are compared with.
  **The band and the thin bars in `tradeoff.png` show all possible random picks** (Alexander's
  decision on Dec 16): they reach from the luckiest to the unluckiest pick, the same numbers as the
  column "Random: all possible picks, min–max MAE" of `results_table.md`. So a worry-order point
  cannot be below the band, and a star cannot be below its bar: the lower end is the best possible
  choice with the same slow scans. Our worry-order line lies in the lower part of the band.
  Between the three worry-order points the band is only a straight line; a rule that buys different
  numbers of slow scans per specimen (the trust rule) has its own range, its bar. The seeds columns
  of `tradeoff_table.md` and `trust_rule_decisions.md` still show the seeds range.
- **Best possible**: the same number of slow scans per held-out specimen, given to the regions where
  the slow scan lowers the error most. It needs the answers, so it is a ceiling, not a method.
- **Worry order vs trust rule**: the worry order ranks the 4 regions of a specimen together
  (a batch); the trust rule decides each region alone, with limits N and D picked on the
  training specimens (at most half of their regions may get the slow scan).

## Results folder format (so these scripts work unchanged)

The same two files as the starter, in one folder per method:

- `roi_results.csv`, one row per (region, policy), with at least the columns
  `held_out_specimen, specimen, roi, policy, prediction_fraction, reference_fraction, error_pp, iou, accepted, cost_proxy, requested, low_risk_score_pp`.
  Policies `always_low` and `always_high` are needed for `plots_regions.py` and the random control.
- `summary.json` with `method`, `seed` and `policies` → `{name: {mae_pp, coverage, cost_proxy, iou, wrong_stop_fraction_of_all, wrong_stop_fraction_of_accepted, per_specimen}}`,
  exactly as `summarize()` in `src/reliable_sem/benchmark.py` builds it.

Alexander's `save_trust_results.py` writes `results/trust_rule/` in this format, with the policies
`always_low`, `always_high`, `trust_rule` and `worry_top1` to `worry_top3`; `low_risk_score_pp` holds
the worry score. Its IoU is empty. `plots_trust_rule.py` writes the same rows with IoU to
`results/trust_rule_full/`, plus `measurement_steps` in `summary.json` (each measurement on each
scan, no decisions) and `decisions.csv` (per region: warning lights, worry rank, choices, limits,
settings). The figure scripts read either folder, for example
`python scripts/plots_tradeoff.py --results results/trust_rule results/public`.

`plots_convert.py` still translates Alexander's `measure_*.py` folders (`bse_low.csv` +
`bse_high.csv`) into this format for a quick look, for example
`python scripts/plots_tradeoff.py --results results/dark_smooth results/darkness results/public_otsu`.
Those tables are rounded to 0.1, so an MAE can differ by a few hundredths of a pp.

## Still to do (worker 2)

Nothing open. If the method changes, rerun Alexander's two scripts, then `plots_trust_rule.py`
(it stops if its rows differ from his), then the plot scripts. `plots_examples.py` and the label
rules in `plots_tradeoff.py` were tuned to today's numbers: the examples script prints a warning if
a column no longer tells its story; look at the figures after every rerun.
Run the `plots_video_scene*.py` scripts last: they read the new numbers by themselves, but the
words and the layout were also made for today's numbers, so look at those pictures too.
