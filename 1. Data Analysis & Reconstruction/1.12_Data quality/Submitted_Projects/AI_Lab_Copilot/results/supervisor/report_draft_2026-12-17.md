# Report draft, 2026-12-17 (first assembly, for the two authors to edit)

Status: assembled by a supervisor subagent on 2026-12-16 late evening from the tracks' existing texts. No experiment was run for it.
Nothing here is approved. The report itself is the part between the two BODY marks plus title block, figures and the "Code and data"
block. The section "For the editors" at the end is not part of the report.

---

## Title block

**Scan co-pilot: an AFM scan that watches its own tip and image quality**

Tim Seifert and Niclas Tim Przibylla. Microscopy Hackathon 3, December 2026.

Submitted to challenge 3.10 "SPM Tip Degradation Detection" (Auburn University) and challenge 1.12 "Data quality" (Nanosurf).
One code base answers both. Tags in square brackets name the expected output of the challenge that a paragraph answers.

Scope: all results for challenge 3.10 and for the agent are from simulated scans. The quality score for challenge 1.12 is
tested on 40 real Nanosurf files; its use as a reward and for tip damage is shown in simulation.

<!-- BODY START -->

## 1 What it is

An atomic force microscope draws its image line by line; a damaged tip or poor settings are often noticed only after the scan. Scan co-pilot reads every line as it arrives. It raises an alarm when the tip changes, estimates the new tip shape, and
grades the image without a reference. An AI agent then acts on the operator's goal while the scan is still running.

## 2 Challenge 3.10: tip damage during the scan

**[3.10: detect degradation, flag onset, type]** The alarm compares the sharpness of each new line with earlier lines; a model
trained on simulated scans makes one alarm score of it. On the 50 official validation scans, with the level set the organisers' way
(no false alarm on the 10 undamaged scans), it finds 30 of 40 tip changes, their baseline 2. The delay after the onset is 51
lines in the median and 149 in the mean, against 358 and 409 (Figure 1). The kind of damage is named with a macro-F1 of 0.70,
against 0.10. With the single level of the blind command, fixed beforehand on simulated undamaged scans, the alarm finds 31 of 40
changes in time (median delay 22.5 lines, mean 136), with 2 alarms on the 10 undamaged scans.

**[3.10: tip geometry after onset]** A small transformer reads the last 128 lines of trace and retrace and draws the tip as a height
map. On the official validation scans its radius error is 7.8 nm (20 scans). The organisers' baseline has 12.1 nm, a constant tip
9.7 nm and Villarrubia's blind estimate 10.0 nm. Removing the estimated tip from the image leaves an image error of 2.7 nm, against
3.6 nm for the baseline (34 scans).

**[3.10: multi-tip]** A double tip copies an object only where the object is narrower than the distance between the apexes. By the organisers' own labels about one double tip in eight changes nothing in the image (5 of 40 in their training
and validation sets). Where a second apex is observable, the alarm finds 5 of 9 on the validation scans, and the baseline none. The
network then places the second apex within 5 nm in 43 % of 1,081 unseen simulated windows that show a separate copy, and in 81 % of
those at 5 nm pixels. It gives the height difference of the two apexes to 0.38 nm. A second version also answers "no second apex";
it reports one wrongly in 1 to 4 % of windows whose tip has none. The finding concerns training data: the network learned the
position only from windows in which the copy is really there.

## 3 Challenge 1.12: image quality without a reference

**[1.12: image-quality score]** Nanosurf gave us 40 unlabelled scans of rough silicon, each spot scanned two or three times. That
is our label: detail on the sample comes back in the next scan, random noise does not. From the forward and backward pass of one
scan we predict, with nothing fitted to the data, how well a repeat would agree at each detail size.

**[1.12: surface detail against noise and artifacts]** The prediction follows the measured agreement of 33 scan pairs, typically
0.01 apart, slightly too optimistic for the finest detail. Detail is repeatable here down to about 5 to 6 nm, depending on the group. Repeatable is not the same as true: slow feedback repeats its
own error (shown in simulation). The score therefore has two grades from 0 to 1. On the 40 scans noise gets 0.72 to 0.84
and feedback lag 0.60 to 0.70: lag costs more than noise in every scan.

Noise and lag are errors in height, detail is a width. We connect them by comparing error and structure at each width: slow feedback
follows wide bumps and flattens narrow ones, so its error grows as detail gets finer, and the smallest reliable detail is the width
at which noise and lag together reach 0.7 times the height of the structure (11 to 25 nm on these scans, depending on the group).

**[1.12: reward for optimisation]** The score works as a reward: the loop finds settings 1.4 to 2.8 times faster at equal error
(simulation). A simpler reward does as well from good start settings; from a bad start on silicon only the score avoids accepting a
worse image.

**[1.12: criterion for tip degradation]** The tip counts as degraded when its grade falls below the operator's goal. In simulation,
with the known tip, the median tip grade drops from 1.00 to between 0.51 and 0.78 for four kinds of damage (20 scans each). With an
estimated tip it is a demonstration: on a sample chosen to show the tip well, the grade falls below the goal in 48 of 48 simulated
scans after a break from 2 to 15 nm, and in none of 48 with a fresh tip. On the 40 real files the one-command page (Figure 2) says
"No sign of a blunt tip", radius at most 40 nm, judged from the sharpest bumps.

## 4 The agent

**[agent-driven instrument]** The operator states the goal in plain words. Claude Code does the rest through seven tools of our MCP
server. Before the scan it tunes speed and gains on a test patch. At the tip alarm it can ask for early lines to be scanned again
with the present tip: if the same objects come back doubled or wider, the tip is the cause. It decides whether to exchange the tip,
gives its reason, and writes a report that says which lines can be used. Without an answer from the agent the scan goes on by
itself.

The right action depends on the goal (Figure 3). We gave the agent three goals (widths, heights, count) with a blunt and a double
tip, in six simulated scenes each: 36 runs. It exchanged a blunt tip only for widths, and a double tip for
widths and counting. Compared with the true surface, 30 of 36 decisions are right if the ghosts of a double tip count as errors. In the other six the agent kept a double tip for heights and argued that the real objects keep their height. With this
reading, which we chose after the runs, all 36 are right. A fixed threshold on our quality score reaches 24 of 36 in the first
reading and 30 in the second, with the best threshold for each goal picked afterwards.

The adapter for a Nanosurf instrument is complete, untested on hardware. It is written to Nanosurf's documented scripting
interface; a hardware test is the next step.

## 5 Outlook

- Nearly empty samples show the tip less often; there the alarm finds about half of the changes (our own simulated scans).
- The network matches the copy of a second apex best within about 8 pixels. A view built for 1 nm images is in training.
- The 40 Nanosurf files have nearly the same settings; worse settings are shown in simulation.
- The agent was tested on one kind of sample with one language model.

<!-- BODY END -->

## Figures (placeholders)

**Figure 1.** File: `results/track_a/official_figure_slide.png` (alternative with the reconstruction row:
`results/track_a/official_figure.png`).
Caption: "Our alarm against the organisers' baseline on the 50 official validation scans (simulated). Alarm level set the
organisers' way, on the 10 undamaged scans. Black lines: 95 % range from resampling the scans."

**Figure 2.** File: `results/track_q/report_page_example.png`.
Caption (track Q's text, section B number 6): "Quality page of one scan, made from this scan alone. Cross-section, not to scale:
real surface (brown), recorded line (blue) with its noise band (plus and minus 0.07 nm), and the tip, which arrives late (feedback lag, orange). Heights are
typical values (rms) over the whole scan. 15 nm is the smallest reliable detail, the width from foot to foot of a bump at which
noise and lag together reach 0.7 of the structure's height. The tip is no blunter than 40 nm, judged from the sharpest bumps."
Add: "Scan from the data of challenge 1.12, Nanosurf."

**Figure 3.** File: `results/track_b/judgement_page.png`.
Caption (new, not from a track): "The same damage, another goal, another decision. Claude Code as the agent, six simulated scenes
per field. The agent sees the recorded lines and the estimates, never the truth."

Reserve, if two figures fit better than three or a 1.12 figure is to be swapped:
`results/track_q/repeat_still.png` (real scans: one spot scanned twice, prediction against repeat, median of 33 scan pairs) and
`results/track_q/tune_report.png` (simulation: the score as a reward; caption in track Q's text, section B number 5).

## Code and data

Repository: one public repository for both challenges (address to be filled in after the push), MIT licence.
Commands: `python -m copilot.detect.blind` (3.10, writes `predictions.csv` for the blind scans) and
`python -I copilot/quality/report_page.py scan.nhf` (1.12, one quality page for one Nanosurf file).
Credits: simulator, scans, scoring code and baseline by Mohtadin Hashemi, Auburn University (3.10); the 40 scans "Roughness
silicon" by Héctor Corte-León and Hans Gunstheimer, Nanosurf (1.12). Written together with Claude (Anthropic).

---

# For the editors (not part of the report)

Body length: 1,067 words between the two BODY marks without headings and tags (`wc -w`), so about 70 over the target. First candidates to
cut: the sentence on the single level of the blind command (38 words; it could move to the outlook), the 0.72 to 0.84 / 0.60 to
0.70 grades, or the third outlook line. Cut tonight for length: the tuning numbers of the recorded run (image error 0.133 to
0.093 nm, time per scan 176 to 107 s; `knowledge_base/plans/track-b-report-text.md` lines 9-10, may still change), the check of
the report's numbers against the session records, the tip-shape error (1.71 against 6.95 and 6.38 nm), the lag check from the
heights (correlation 0.94), "a simpler reward does as well from good start settings; from a bad start on silicon only the score
avoids accepting a worse image", and "with an estimated tip the grade is a demonstration" (see E6).

## A. Every number in the body and where it comes from

Paths relative to the repo root. "session" = `knowledge_base/sessions/2026-12-16-211500-pc-tim-supervisor-consolidation-evening.md`.

| Number in the body | Condition | Source |
|---|---|---|
| 30 of 40 found, baseline 2; no false alarm on 10 undamaged | official val, simulated, level set the organisers' way | `results/track_a/writeup_3_10_draft.md` lines 10-11; `results/track_a/official_table.json` (`trigger_outcomes_degraded`) |
| median delay 51 against 358 lines | same | writeup 3.10 line 11; JSON: 51.0 and 357.5 |
| mean delay 149 against 409 lines | same | ONLY in `official_table.json` (`latency_lines.mean` 149.225 and 408.75); in no track text. The challenge scores "mean and median", so I added it. Check how the organisers' mean treats missed scans (n is 40, so misses are counted somehow) |
| 31 of 40 in time, median 22.5, mean 136, 2 alarms on 10 undamaged | official val, our own single level (the level of the blind command) | `copilot/detect/README.md` line 80 ("FAR 0.20, missed 5, premature 4, valid 31 of 40, latency median 22.5 / mean 135.7"); session line 30; `publish/README_public.md` lines 55-56 |
| macro-F1 0.70 against 0.10 | official val, organisers' level | writeup 3.10 line 27; JSON 0.7013 and 0.1023 |
| last 128 lines of trace and retrace | - | `results/track_t/report_text_track_t.md` lines 9-10 |
| radius 7.8 nm, 20 scans; baseline 12.1 | official val | writeup 3.10 line 14; detect README line 92 (7.832, 20 scans); JSON 12.069 |
| constant tip 9.7, Villarrubia 10.0 | official val | track T text lines 12-13 (9.65, 9.96); the 9.65 agrees with the mean of `radius.constant` in `official_table.json` |
| image error 2.7 against 3.6 nm, 34 scans | official val | writeup 3.10 line 14; detect README lines 92-93; JSON 2.671 and 3.643 |
| "about one in eight", 5 of 40 | organisers' labels, train + val | track T text lines 22-23; session lines 41-42 (4 of 30 train, 1 of 10 val). Checked by me in the organisers' `data/release/*/manifest_*.json`: class 3 with `first_observable_line = -1`: 4 of 30 and 1 of 10 (val: `scan_val_026`) |
| alarm finds 5 of 9 observable double tips, baseline none | official val, organisers' level | **DERIVED by me**, see B |
| 43 % of 1,081 windows within 5 nm; 81 % at 5 nm pixels; 0.38 nm | simulated, t7, unseen separable windows from 279 scans | `knowledge_base/messages/t-to-supervisor.md`, entry 2026-12-16 15:20 (table and "real MAE 0.38 nm"); session lines 45-46 |
| 1 to 4 % | simulated, t9, windows with unchanged, blunted, fractured, debris tip | t-to-supervisor entry 18:15 (table row "false finds": 1 / 1 / 4 / 3 %) |
| 40 scans, 33 pairs, 0.01, 5 to 6 nm | real Nanosurf files | `results/track_q/writeup_1_12_draft.md` lines 12-16 |
| noise 0.72 to 0.84, lag 0.60 to 0.70 | real files, 40 scans | writeup 1.12 lines 19-21 |
| 0.7 times the height; 11 to 25 nm | real files, medians per group | writeup 1.12 lines 23-26; section C (Diana 11.0, Clara 14.5, Bob 22.8 and 25.0, Albert 22.9) |
| 1.4 / 2.8 / 2.3 times faster, 8 surfaces | simulation, seeds 901 to 908 | session lines 62-63 (1.40 / 2.78 / 2.29); `results/track_q/tune_report.txt` line 4 (silicon); writeup 1.12 line 28 gives only "1.4 to 2.8" |
| 1.00 to 0.51-0.78, four kinds, 20 scans each | simulation, known tip | writeup 1.12 lines 32-33 and 77-78 |
| 48 of 48, none in 48 | simulation, demo sample, tip 2 to 15 nm, alarm `model_v3` | writeup 1.12 lines 78-79; session lines 60-61 |
| 40 nm | real files, all 40 | writeup 1.12 lines 36, 106; session line 70 |
| seven tools | - | `copilot/mcp/README.md` lines 3-4; `knowledge_base/plans/track-b-report-text.md` line 8 |
| 36 runs; 30 of 36; 36 of 36; rule 24 and 30 | simulation, Claude Code | track-b-report-text lines 14-21; `results/track_b/judgement_36_runs.txt` lines 54-67 |
| adapter wording | - | session lines 77-79; `publish/README_public.md` lines 115-117 |
| "about half" on nearly empty samples | our own simulated sparse scans | writeup 3.10 line 22 |
| "about 8 pixels" | simulation, t7 | track T text line 30; t-to-supervisor entry 16:55, point 2 |

## B. Derived by me: observable double tips found by the alarm

The open sentence of the session handoff (point 4). Method: classes from the organisers' `data/release/val/manifest_val.json`
(class 3 = double tip, tip parameters `offset_nm`, `radius_nm`; class 4 is debris), outcome per scan from
`results/track_a/official_table.json`. Read only, nothing rerun.

- 10 double tips in val. One is labelled never observable (`scan_val_026`, largest change 0.29 nm); the alarm is silent on it.
- Of the 9 observable: **5 found at the organisers' level** (`scan_val_008`, `018`, `023`, `046`, `047`); not found: `011`, `031`,
  `036`, `048`. The baseline finds 0 of 10.
- At our own single level the count would be **6 of 9** (adds `scan_val_031`, alarm at line 721, onset 715). This comes from
  `results/track_a/d18_val_predictions.csv`; I assume that file was written at our own level (its alarm lines are earlier than those
  of the official table). Track A should confirm, its session is closed.
- So N of 9 is 5 or 6, depending on the level. The body uses 5 because it sits next to the "30 of 40" numbers.
- Per class at the organisers' level, for the editors only: blunting 7 of 10, fracture 9 of 10, double tip 5 of 10, debris 9 of 10.
  Double tips are the weakest class; the body does not say so.

## C. Places where sources disagree or a wording is unsafe

1. **"No second apex" sentence, direction of the error.** The brief and track T's text (line 26) say the network 'says "no second
   apex" wrongly in 1 to 4 % of windows'. The measured quantity (t9 table, row "false finds") is the opposite direction: it reports
   a second apex in 1 to 4 % of windows with an unchanged, blunted, fractured or debris tip, where "no second apex" would be right.
   The body is worded after the table. How often t9 says "no" on a real separable double tip is a different number (it finds and
   places 33 %, 69 % at 5 nm pixels) and is not in the body.
2. **"Real" windows.** Track T and the session call the t7 test set "real unseen windows". They mean double tips made by the
   organisers' simulator, as opposed to a second apex added by us. All of it is simulation. The body says "unseen simulated windows".
3. **Two different "baselines" for the radius.** 12.1 nm is the organisers' baseline detector (track A). 9.65 and 9.96 nm are a
   constant tip and Villarrubia's estimate (track T). The body gives all three. Track T writes "constant 18 nm tip"; I left the
   18 nm out because I could not confirm it elsewhere.
4. **Is the radius gain on the official scans clear?** Track A's limits (writeup 3.10 line 26): "The network beats a constant
   radius clearly on 102 new scans, not yet on the 20 official ones." Track T's text presents 7.83 against 9.65 nm without that
   reservation.
5. **Fresh scans: 102 or 240.** Track A: 102 new scans. Track T: 240 fresh scans (radius 7.79 against 10.27 and 11.99 nm; tip
   shape 3.44 against 7.32 and 4.27 nm). I used neither in the body. If one goes in, name the set.
6. **Found 30 or 31; F1 0.70 or 0.696.** Both are right, at different levels (organisers' level: 30 valid, 10 missed, F1 0.701;
   own level: 31 valid, 5 missed, 4 premature, F1 0.696). The body keeps the two levels in separate sentences. "Premature 4" is not
   in the body.
7. **Median delay of the baseline:** 358 in the texts, 357.5 in the JSON and on track T's page.
8. **Second tip found in the demo.** Track T's text line 28: classical finder "24 of 24 demo runs". Track B's text line 24: found
   before the decision in 10 of 12 scenes. `copilot/mcp/README.md` line 78 (older state, tracker alone): event in 1 of 24. Three
   different tests. No count is in the body.
9. **Reward.** The approved short form says "1.4 to 2.8 times faster"; the session gives 1.40 / 2.78 / 2.29 by sample. The body
   uses the three values. `tune_report.png` shows a "best possible" of about 3.0 for microstructure; the loop reaches 2.78.
10. **Command for 1.12.** The brief: `python -I copilot/quality/report_page.py scan.nhf`. `publish/README_public.md` line 67:
    `conda run -n microhack python -I copilot/quality/report_page.py scan.nhf page.png`. Decide whether the output name is needed.
11. **Figure 1 file.** Track A's caption belongs to `official_figure.png` (two rows). The slide version has a title, a footnote
    "On mostly empty samples about half of the damage stays unseen", and no mean delay. The caption above is shortened to fit it.
12. **t11 (1 nm view).** Message of 20:00: 23 to 24 % at step 15,000 against 6 % for t7. `results/track_t/t11_view1nm.json` already
    holds step 20,000: 25 % (2x view) and 26 % (4x view); demo scene: shift right in 1 of 12, fresh tip called double in 11 of 12.
    No t11 number is in the body.
13. **False-alarm rate at our own level.** Set for 5 in 100; 4.7 in 100 on 3,000 new simulated undamaged scans (writeup 3.10
    line 23); 2 of 10 on the official undamaged scans, both bacteria scenes. The body gives the 2 of 10 without the 4.7 and without the target of 5 in 100. Decide
    which goes in; the organisers will see this level in the blind run.

## D. Still missing

- Track T's final text: the clause on the map route (t10: a second lobe drawn in 56 % of separable windows, placed within 5 nm in
  2 %, so the separate shift output is the right design; supervisor's entry of 21:05 in `supervisor-to-t.md`, not yet confirmed by
  track T), and the result of the night run t11 (Thursday 06:30).
- Track T's check whether its GPU evaluations are touched by the PyTorch fast-path difference (session lines 57-58). The 43 %, 81 %
  and 1 to 4 % may be GPU numbers.
- Track A's confirmation of "5 or 6 of 9" (section B).
- The users' limits sentence on double tips (Q23, postponed).
- The repository address for the "Code and data" block.
- A sentence on the perpendicular scan offered by the 3.10 emulator: we do not use it; our rescan of early lines is the related
  idea, in the agent section. Say so or leave it.
- Whether the second-apex panel is on in the recording (track B's gate); the body does not mention a live panel.
- The -3 dB sentence of the scale paragraph ("For the feedback alone this is its -3 dB bandwidth, turned into a length by the scan
  speed") was cut to keep the paragraph at two sentences. The other sentences are in the accepted wording, joined by "and".
- Left out for space: the guard against smoothed images (all 40 files pass, all 40 fail after our one-pixel smoothing), the lost
  contact rule (2 % against 17 % missed), the two tiers of the four groups, tip removal by kind of damage (0.71 / 0.69 / 0.99 nm).

## E. Sentences that may claim too much

1. "On the official validation scans its radius error is 7.8 nm ... a constant tip 9.7 nm": true as means over 20 scans, but track
   A says the gain over a constant radius is not yet clear on these 20 scans (C4).
2. "The finding is about training data: the network learned the position only from windows in which the copy is really there":
   rests on one passing run (t7) against three earlier ones, with a 95 % range of 37 to 48 % around the 43 %; the test windows
   were chosen with the truth, and at 1 nm pixels the placement is 6 %.
3. "it finds settings that scan 1.4 ... 2.8 ... 2.3 times faster than the default at equal true error": the default settings are
   cautious, a search takes 33 to 38 scans, and it pays off only after 22 to 98 further scans (writeup 1.12, limits (f), (g)).
4. "Without an answer from the agent the scan goes on by itself": true for the default `continue` after the hold time
   (`copilot/mcp/README.md` lines 20-22); the scan does wait up to 120 s first.
5. "Where a second apex is observable, the alarm finds 5 of 9": derived tonight, not rerun, and double tips are the alarm's weakest
   class (B).
6. "With the known tip the median tip grade drops ...": with an estimated tip the grade is often too good (26 of 49 damaged
   scans, writeup 1.12 lines 81-83). The approved short form says "with an estimated tip it is a demonstration"; the body and the
   outlook no longer say it. I would put it back if space allows.
7. "On the demo sample a broken tip raises the alarm in 48 of 48": the demo sample was chosen because it shows the tip well.

## Track Q's corrections, 2026-12-16 night

Made by `Nick-Quality_Continue4` with the supervisor's word. Where sections A, C9 and E3, E6, E7 quote the 1.12 text, they describe the version before.
Body length, same count before and after: 1067 and 1120 words.

- Scope sentence: reward and tip damage are named as simulation; before, only the 40 real files were named.
- "typically within 0.01" is now "typically 0.01 apart, slightly too optimistic for the finest detail": 0.01 is the median, 90 % are below 0.056.
- "5 to 6 nm": "depending on the group" added.
- Scale paragraph: "the height error" is now "noise and lag together". The 5 to 6 nm count noise only, the 11 to 25 nm (group medians) count both.
- Reward: back to the wording the users approved, with the sentence on the simpler reward. **Decided by the user on PC Nick, 2026-12-16 21:34: keep "1.4 to 2.8".** For reference, the single values are 1.40 (rough silicon),
  2.78 (microstructure) and 2.29 (spikes), medians over 8 unused simulated surfaces each, against our own cautious default settings.
- Tip criterion: the criterion itself is now stated (grade below the operator's goal); the challenge asks for it.
- Demo sample: now says that the tip is estimated, that the sample was chosen to show the tip well, and that the tip breaks from 2 to 15 nm. "Raises the alarm" is
  now "the grade falls below the goal", because this is not the alarm of section 2. Goal 0.75, grades 0.35 to 0.41 (`results/track_b/demo_seeds_500_547_model_v3.txt`).
- "With an estimated tip it is a demonstration" is back (E6). On mixed samples the grade from the estimated tip is more than 0.1 too good in 26 of 49 damaged scans.
- "No sign of a blunt tip" stands directly beside its bound: it excludes a radius above 40 nm and does not show a sharp tip (data sheet: 10 nm).
- Figure 2 caption: "plus and minus 0.07 nm" added, because the arrow in the figure spans the whole band.
- Recomputed on the 40 files on PC Nick, unchanged: both grades, lag larger in 40 of 40, 11 to 25 nm, 40 nm in 40 of 40.
