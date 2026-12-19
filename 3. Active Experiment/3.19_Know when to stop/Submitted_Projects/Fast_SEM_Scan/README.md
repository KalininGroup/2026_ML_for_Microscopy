# Know when to stop: is the fast SEM scan enough?

**A slow SEM scan uses 20 to 33 times the beam of a fast one. We measure the carbide fraction of cast iron from the fast scan, and a simple rule decides when that is enough. Three trained models read the same image. If they agree, accept. If not, scan slowly. If they still disagree, give no answer.**

1. **It saves beam.** On 12 fields from specimens the models never saw, it used 28 % of the beam of always scanning slowly, at 2.0 points mean error (always slow: 1.4). No answer was more than 5 points off.
2. **With fresh models the zero did not hold.** We trained nine new models and kept the rule and its limit. They gave 3 wrong answers: 1 of 9 answered on the 12 fields, 2 of 26 on three other microscopes. But over all 20 ways to pick three of the six models, the rule still refused 9 of 10 bad fast scans as they were. On the other microscopes it left 1.4 wrong answers on average, against 5.9 for always scanning slowly, at half the beam.
3. **It passed a small blind test on new specimens.** A team member labelled five public slow scans before any model read them. Each of our three model sets read each image. Of these 15 readings 11 were accepted, all within 1.6 points. The one bad reading, 21 points off, was refused. These fields hold little carbide, and no fast scans exist for them.
4. **We found one blind spot, and a likely cause.** Three models can agree and all be wrong. On one specimen they all missed a light shell around the carbides, something they had never been shown.

![Spread of the three models against the error of the fast reading, for 12 held-out fields and 35 fast scans from other microscopes, with beam cost](results/figures/headline_v2.png)

*The first models. With fresh models, two scans land in the red corner and one more ends wrong after the slow scan (section 4).*

| | (a) 12 fields, held-out specimens | (b) Same fields, 3 other microscopes | (c) Blind test: 5 new images × 3 model sets |
|---|---|---|---|
| Readings more than 5 points off | 2 of 12 | 10 of 35 | 1 of 15 |
| Of those, accepted as they were | 0 | 0 | 0 |
| Answered | 12 of 12 | 27 of 35 | 11 of 15 |
| Answers more than 5 points off | 0 | 0 | 0 |
| **The same with fresh models** | **1 of 9** | **2 of 26** | not run |
| Mean error of the answers (points) | 1.97 | 2.03 | 0.72 |
| Beam, × the fast scans (always slow) | 7.25 (26) | 7.21 (14) | slow scans only |

*Points* are percentage points of carbide area. *Beam* is dwell time × pixels, the challenge's cost measure, not time or electron dose. In (a) and (b) the first two rows are about the fast scan. A *model set* is the three models trained without one of the three specimens. In (c), 0.72 is over the 11 accepted readings ([source](results/e19_new_metal/score_readers.csv)); over all 15 it is 2.25.

**Try it:** [demo in the browser](https://neal4146.github.io/michack3-reliable-sem/demo/) · [run it in Colab](https://colab.research.google.com/github/neal4146/michack3-reliable-sem/blob/main/notebooks/02_try_our_method.ipynb) · or on your computer (setup in [`REPRODUCE.md`](REPRODUCE.md)):

```
python scripts/fetch_weights.py --fold outer_AsCast                            # download three trained models
python -m ours.measure bse_low.png [--high bse_high.png] --fold outer_AsCast   # your own images
```

It prints each step, the decision and the beam used. If it needs the slow scan and has none, it answers `REQUEST bse_high`.

## 1. The question

How much carbide a high-chromium cast iron holds, with its shape and the matrix around it, sets how well it resists wear. In a backscattered-electron (BSE) image the Cr-rich M7C3 carbide is darker than the iron matrix, because its mean atomic number is lower. The fast scan stays 0.3 or 0.5 µs on each pixel, the slow one 10 µs, 20 to 33 times longer. In the noisier fast image the models misread whole patches, mostly away from the carbide edges. **When is the fast scan enough, on metal the models never saw?**

What the microscope shows decides the answer:
- **Detector.** The secondary-electron image mostly shows relief and etch, with little composition contrast. In one as-cast field, 88 % of its false carbide lay on austenite. We use BSE only.
- **Dwell and etch.** All three fields that needed the slow scan were Nital-etched and scanned at 0.3 µs; no Vilella field (0.5 µs) did. These data cannot separate dwell from etch.

Data: the public HCCI dataset, three specimens (as cast; 980 °C for 0 h; 980 °C for 9 h), four fields each: an overview and a close-up, each after two etches (Nital, Vilella). We train on two specimens and test on the third, three times.

## 2. The rule

One U-Net is trained three times on the two training specimens, with different random seeds.
1. The three models read the fast BSE scan. If their fractions are within 2.5 points of each other, accept the mean.
2. Otherwise take the slow scan, combine it with the fast one, and ask again.
3. If they still disagree, give no answer.

The rule has no fitted parameters and reads no label when it runs. Its one number, 2.5 points, was our choice after seeing the errors (section 4). Three models triple the computing, not the beam. The idea came from papers found through Valency ([table](#papers-that-changed-what-we-did)).

## 3. Does it save beam?

Yes, on these 12 fields: 1.97 points of error at 7.25 fast scans of beam, against 1.44 points at 26 for always scanning slowly. Choosing the slow scans at random, at the same beam, gives 2.44 points on average (1.81 to 2.85 over all 24 ways) and 1.25 wrong answers on average. Three of the 24 ways, one of them the rule's own choice, do as well as the rule, so with 12 fields this is suggestive, not proof. Answering the training mean is 14.26 points off.

![Error against beam on the 12 held-out fields for the rule and the four controls, with coverage](results/figures/error_cost_coverage.png)

On three other microscopes (Helios G4 PFIB, Zeiss Gemini, VEGA3; no retraining), 10 of the 35 fast scans were more than 5 points off. The rule accepted none of them: 7 got no answer and 3 were within 5 points after the slow scan. Always scanning slowly still left 6 of 35 wrong.

## 4. Is it luck?

It could be. We named the 2.5-point limit after seeing the errors in (a) and (b). The closest accepted answers are 4.69 points off on the 12 fields and 4.94 on the other microscopes, just inside 5. So we ran two new tests with the rule and the limit frozen. One failed, one passed.

**Fresh models: the zero does not hold.** We trained nine new models (new random seeds, everything else the same) and applied the same rule and limit. What counts as "holds" or "fails" was pushed here before the first training. It fails: 1 wrong answer of 9 on the 12 fields (6.1 points off) and 2 of 26 on the other microscopes. We had predicted that wrong answers on the 12 fields would fall only on the shell fields of section 5. That was wrong too: they fell on two close-ups.

What is left after removing the luck is the mean over all 20 ways to choose three of the six models per set (computed afterwards, so descriptive; [table](results/e23_fresh_models/averages.md)):

| Wrong answers (more than 5 points off), mean of 20 | Always fast | **Our rule** | Always slow |
|---|---|---|---|
| 12 fields | 1.75 of 12 | **0.15** of 10.4 answered | 0.15 of 12 |
| Other microscopes | 8.6 of 35 | **1.4** of 25.9 answered | 5.9 of 35 |
| Beam, × fast scans (12 fields; others) | 1; 1 | **8.0; 7.0** | 26; 14 |

The rule did not accept 32 of 35 and 158 of 171 bad fast scans as they were (91 % and 92 %). It is no guarantee: some still ended wrong after the slow scan, and in 4 of the 20 cases it accepted one scan that all three models misread by 80 points. Full results: [summary](results/e23_fresh_models/summary.md).

![Spread of the three models against error on the 12 fields, for the first and the fresh models](results/e23_fresh_models/fig_e23_spread_vs_error.png)

**New specimens, blind labels.** Five public BSE images (Guitar and Nayak): three of a 26 % Cr iron like ours after other heat treatments, two of a 16 % Cr iron, all with an etch the models never saw. Chenxuan Zhang labelled them before any model had read them. The pass marks were written before any label was drawn; the labels, with checksums, were pushed here before the first model ran. All three marks were met: mean error over all 15 readings 2.25 points (limit 5), mean overlap with the labels (IoU) 0.62 (limit 0.6, so only just), no wrong answer accepted.

![The 15 readings of the blind test, and the one bad reading that was refused](results/figures/new_metal.png)

The limits of this test ([details](results/e19_new_metal/summary.md)):
- The fields hold little carbide (1.4 to 17.5 %), so 5 points is an easy mark. The mean relative error is 37 %.
- No fast scans exist for these specimens, so the beam saving was not tested, only "accept or refuse". Only one reading was bad.
- The marks apply to the mean of the three model sets, as fixed in advance. The set trained without the as-cast specimen would have missed two of them alone (5.35 points, IoU 0.32).
- Five images, one labeller, same laboratory as the training metal. We had chosen eight; three were not labelled in time.

## 5. When three models agree and are still wrong

On the two overview fields of the specimen held 9 h at 980 °C, the models agree within 0.26 and 0.75 points but read 4.69 and 4.00 points low. These carbides have a dark core and a lighter shell, and the labels count both. On the fast scan the models miss 81 % and 38 % of the light part, but only 4 % and 1 % of the core. The training specimens have no such shell.

![Top: the light shell the models miss. Bottom: the dark edge band in the as-cast specimen](results/figures/what_fools_the_models.png)

This fits M23C6 growing on M7C3, which Wiengmoon et al. (2004) saw as brighter shells in a 30 % Cr iron. Our alloy has about 26 % Cr, where they saw no clear effect, and we have no diffraction. A rim of M7C3 richer in iron, or etch relief, could also look lighter. So it fits; it is not shown.

**Can the models learn it?** We painted lighter shells into the training images and retrained (designed after seeing these errors). On one field the slow-scan error fell from −3.22 to −0.38 points. On the fast scan the new models still miss the shell (−4.18), and they agree, so the rule does not ask for the slow scan there. We think the shell is too faint after Nital at 0.3 µs, but we have not measured its contrast. The retrained models still accepted 2 wrong answers on the other microscopes, so we did not adopt them ([details](docs/DETAILS.md#25-e16-post-hoc-the-shared-under-call-has-a-likely-cause-and-painted-shells-fix-most-of-it)).

## 6. What counts as carbide can matter more than the model

In the as-cast close-ups a dark band 0.2 to 0.4 µm wide lines the carbides. Priyanshu Bhatia reads it as an etched groove, and suggested measuring with it and without it. That choice moves the fraction by up to 13.4 and 8.9 points (10.1 and 8.1 for the black core of the band alone), more than the models' fast-scan errors there (+6.3 and −4.0). Counting the light shell or not moves the 9 h overviews by 5.0 and 8.9 points. Which definition is right is open ([details](results/e21_count_both_ways/summary.md)).

## 7. What failed, and what to keep in mind

- **Our first rule failed.** The one we wrote down and hashed before training, a fitted error model, accepted 2 and 3 wrong answers of 12 in two of three runs. The rule shown here is the seventh we scored on the same 12 fields ([all seven](docs/DETAILS.md#3-how-we-got-to-e12)).
- **Better models were not safer.** Retraining with extra images, painted shells or both read the 12 fields better, but still accepted 2 or 3 wrong answers on other microscopes, no fewer than the fresh models of section 4.
- **More ideas that did not work out:** a simulation of shorter dwell and an error bar for how well one field stands for the bulk metal failed their own checks. A partial slow rescan missed its mark in the pilot; on the 12 fields it helped, at about three times the beam.
- **Small numbers.** Three specimens, and each close-up lies inside an overview, so the 12 fields are not 12 independent tests.
- **Other limits.** With limits set on the training specimens only, the rule accepts 7 of 12 and none wrong. When models trained on a single specimen read another training specimen, the rule accepts 2 wrong answers, both 9 h overviews (−5.26 and −5.36 points). Labels are approximate.

Every look at held-out results is logged with its time ([timeline](logs/held_out_looks_timeline.md)).

## 8. At the microscope

`python -m ours.loop` runs the rule as a closed loop. Field by field it asks for the fast scan, asks for the slow scan only when the models disagree, and logs the beam. Here the "microscope" replays saved images, each served only when asked, and the loop reproduces columns (a) and (b). For a real SEM, it can tell the operator which scan to save next (`--folder`), or be connected with two functions ([`src/ours/loop.py`](src/ours/loop.py)). It has not been tried on a real microscope.

<p><img src="results/loop/loop_still_1_accept.png" width="49%" alt="Loop accepts a field from the fast scan"> <img src="results/loop/loop_still_2_slow_scan.png" width="49%" alt="Loop asks for the slow scan, then accepts"></p>

## 9. Team, earlier work, licence

**Team.** Neal Mehta (models, rule, analysis); Chenxuan Zhang (blind labels; checked this repository from a fresh clone on another computer); Priyanshu Bhatia (SEM advice: why SE fails after Nital, the dark band).

**Before the event.** The U-Net script and the idea of a learned reliability check come from Neal's public project [nanowire-segmentation](https://github.com/neal4146/nanowire-segmentation) (no data or weights reused). We also used ImageNet weights, the unchanged starter code and the HCCI dataset. The 12 first models were trained on Monday 14 Dec, 16:50 to 19:08 EST, the evening before the official start.

**Licence.** Code and trained models: MIT ([`LICENSE`](LICENSE)). The HCCI dataset (Bachmann, Stiefel, Müller, Mücklich; doi:10.5281/zenodo.21931379) and the new-metal images (Guitar and Nayak; Zenodo 17952701, 17722651) are CC BY 4.0. Figures, cards, the demo and the pages in `tools/` contain cropped, resized, contrast-adjusted or annotated copies of some of them, under the same licence.

---

# For judges: where everything is

Full write-up with every table: [`docs/DETAILS.md`](docs/DETAILS.md). Every command: [`REPRODUCE.md`](REPRODUCE.md). Choices written before each run: `logs/*_choices_before_run.md`. Guide to the result folders and experiment codes: [`results/README.md`](results/README.md).

## What the challenge asked for

| Asked for | Where |
|---|---|
| A runnable method | `python -m ours.measure` (above); [`src/ours/measure.py`](src/ours/measure.py) |
| Output per region | The fraction; the spread of the three models as the reliability score; accept, `REQUEST bse_high` or no answer; a mask overlay and a card ([examples](results/cards/agreement/)) |
| Fraction error in points, per specimen | 1.97 overall; as cast 2.40, 0 h 1.20, 9 h 2.31 ([tables](results/report_tables/tables.md)) |
| Segmentation IoU | Mean of three models: fast BSE 0.83, slow BSE 0.89 ([tables](results/e16_shells/tables.md)); blind test 0.62. None for the rule's answer, which averages three fractions |
| Accepted coverage | 12 of 12 at the 2.5 limit, 9 to 12 over limits from 1 to 4; 27 of 35 on other microscopes; fresh models 9 of 12 and 26 of 35 ([summary](results/e12_seed_agreement_rule/summary.md)) |
| Wrong stops, both denominators | First models: 0 of 12 fields and 0 of 12 accepted; other microscopes 0 of 35 and 0 of 27. Fresh models: 1 of 12 and 1 of 9; 2 of 35 and 2 of 26 ([tables](results/report_tables/tables.md)). First models at other limits: none wrong on the 12 fields from 1 to 4; on other microscopes 2 at 3.5 and 3 at 4.0 |
| Error-cost-coverage plot, four controls | [Figure in section 3](results/figures/error_cost_coverage.png) ([numbers](results/figures/error_cost_coverage_numbers.csv)) |
| Random upgrades as a distribution | All 24 equal-beam choices: 1.81 to 2.85 points ([tables](results/report_tables/tables.md)) |
| Acquisition sequence and cumulative cost | `agreement_log.csv`, one row per step ([example](results/cards/agreement/agreement_log.csv)) |
| A helpful extra view | The slow scan on the three unstable Nital fields: +6.26, +1.97, −7.11 → +1.69, −1.20, +0.14 points |
| Confident errors | The shell fields, section 5; an earlier rule's wrong accepts ([cards](results/cards/INDEX.md)) |
| Hard cases recognised, not discarded | All 12 answered (fresh models: 9 answered, 1 of them wrong); the 3 fields where the models disagree get the slow scan. Three fields 4.0 to 4.7 points off, where they agree, are not recognised (section 5) |
| Tuning on training specimens only | Not met for the 2.5 limit; limits from training specimens only are [here](results/e14_training_thresholds/table.md) |

## Papers that changed what we did

Found through Valency; every search is in [`VALENCY_LOG.md`](VALENCY_LOG.md).

| Paper | What we changed | What happened |
|---|---|---|
| Zenk et al. 2024; Kirscher et al. 2026 | Used disagreement between models trained with different seeds as the warning sign | It became the rule. It is blind to errors the models share |
| Guitar et al. 2023 | Predicted that false carbide would sit on secondary carbides; kept the shell at "fits" | Not supported: 0.4 % and 0.0 % of false carbide there |
| Dahari et al. 2025 | Added an error bar for how far one field is from the bulk metal | Failed its check (19 of 23 tests covered, 20 needed); not used |

## References

- Bachmann, Stiefel, Müller, Mücklich. HCCI SEM dataset v1. Zenodo, doi:10.5281/zenodo.21931379.
- Guitar, Nayak. New-metal images. Zenodo, doi:10.5281/zenodo.17952701 and doi:10.5281/zenodo.17722651.
- Wiengmoon, Chairuangsri, Pearce (2004). ISIJ International 44(2), 396.
- Guitar, Nayak, Campo Schneider, Schmauch, Mücklich (2023). Sci Rep, doi:10.1038/s41598-023-36364-1.
- Zenk et al. (2024), arXiv:2406.03323; Kirscher et al. (2026), arXiv:2605.18329.
- Dahari et al. (2025). ImageRep, arXiv:2410.19568.
- Challenge starter code: `github.com/DL4EM/michack3-reliable-sem` (MIT). Original challenge README: [`CHALLENGE_README.md`](CHALLENGE_README.md).
