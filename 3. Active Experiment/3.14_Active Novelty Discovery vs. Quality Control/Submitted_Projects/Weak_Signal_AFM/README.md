# When a weak signal follows the tip in conductive AFM

**A weak tip can make an entire neighborhood look like a discovery. How can an automated microscope tell?**

[Watch the 2:07 video](https://youtu.be/5uEEfLgv1oU) · [Two-page summary](docs/summary-draft.pdf) · [Interactive demo](https://tip-or-sample.amineaitelamiri.dev/) · [Poster](docs/Challenge-3.14-poster.pdf) · [Five-recording validation](experiments/validation/README.md) · [Notebook](notebooks/novelty_3_14.ipynb)

En-Shuo Zhang and Amine Ait Elamiri · University of Cincinnati · Hack the Microscope 2026 · [Challenge 3.14](https://github.com/KalininGroup/2026_ML_for_Microscopy/blob/main/3.%20Active%20Experiment/3.14_Active%20Novelty%20Discovery%20vs.%20Quality%20Control/3.14_README.md)

**Try it in 30 seconds.** Open [Tip or sample?](https://tip-or-sample.amineaitelamiri.dev/) and choose **Try the experiment**. Check the neighbors, then revisit the references. Make your call before the simulator reveals the cause. For offline use, download [the single HTML file](demo/index.html) and open it in a browser.

## Same curve, different next move

We gave an automated conductive atomic force microscope the **same 128-point curve** in three simulations. In one, the sample contained a small insulating patch. In another, only one measurement went wrong. In the third, the tip lost sensitivity. Even the preceding ten readings were identical. The next measurement matters.

![Three replays of the same low curve. Neighbors, a repeat and visits to known sites lead to three different actions.](results/three-causes.gif)

*An example from the first random start. All three scans read 2.46 pA. The neighbors separate the one-time error. An earlier site separates the insulating patch from a failing tip.* [Static figure](experiments/same_reading.png)

The local checks treated the first weak reading as a possible discovery in **169 of 200** severe tip failures. Returning to known sites stopped all 200 scans and removed every one of those false labels from the final result. Both policies still flagged the same 169 of 200 planted patches. This is a controlled comparison on a single recording, with a 50-call limit. [See every run and the harder test](experiments/README.md).

**The limit matters.** A global sample change looks just like a weak tip. When we tested a possible correction for a 30% drop, it improved 52 of 100 maps if the tip changed. If the entire sample changed, the very same correction made 98 of 100 maps worse. [Why we keep the warning](docs/gain-review.md).

## What the other experiments show

- **One odd reading:** in 400 simulated scans, our four checks caught 990 of the 1,076 artifacts we added (92%) and threw away 3 of
  18,924 normal curves. Our version of the closest earlier rule we found caught 20% to 21% on the same scans. The shape of the curve
  gives most artifacts away; measuring the neighbours and the point itself again protects real readings and confirms what is new.
  We wrote the shape check for these four kinds of artifact. Others are much harder: 38% caught of five other kinds, and 17% of bad
  readings with a normal shape.
- **A tip that stays weak:** then the neighbours are low too, and the four checks are fooled. Going back to two earlier points
  noticed a 90% loss in 80 of 80 scans and stopped them. A 30% loss only gives a warning, and the map does not get better.
- **An AI agent instead of fixed rules:** in 24 new scans an agent (Claude Sonnet 5.5) operated the simulated microscope itself. It caught 41
  of 42 artifacts of the five other kinds, our rules 18 of 35, and it threw away no real reading. The map is not clearly better.

**Where the idea came from.** A [Valency MCP search](docs/valency-log.md) led us to Jiang et al.’s observation that a tip can stay weak. That prompted the reference check. The data come from [mexpsimu](https://pypi.org/project/mexpsimu/0.1.1/), which replays recorded measurements. All injected faults are simulated.

**Jump to:** [Run it](#run-it) · [The four checks: results and limits](#challenge-314-novelty-or-artifact) ·
[A tip that stays weak](#a-tip-that-stays-weak-notebook-sections-6-and-8) · [The AI agent](#an-ai-agent-at-the-microscope) ·
[Other data sets](#pto-data-sets-notebook-section-7) · [What Valency MCP changed](#how-valency-mcp-bond-changed-our-project) ·
[What we made before and during the event](#prepared-before-the-event)

![True map, map with the four checks only, and map with visits to two earlier points](results/summary-maps.png)

*One simulated scan in which the tip loses 90% of its signal at measurement 15. Left: the true map, with the regions we look for.
Middle: with the four checks only, the weak readings stay in and the map is wrong. Right: the visits stop the scan after 20
measurements. The weak readings are left out, but 20 measurements are too few to show the regions.*

## Run it

**Poster.** [Print the PDF](docs/Challenge-3.14-poster.pdf) or [view the PNG](docs/Challenge-3.14-poster.png). To rebuild both files from the saved demo and matched scans, install uv and Poppler, then run `uv run scripts/build_poster.py` from the repository root.

**Interactive replay.** Open `demo/index.html` locally. In *Compare scans*, try the delayed case or the missed reading. In *Claude replay*, step through scan 29 and compare the fourth reading with the fifteenth. In *Results*, open *What if the whole sample changes?* to score the same observations under two different explanations. [Demo and reproduction instructions](experiments/README.md#reproduce).

**In Colab:** open [`notebooks/novelty_3_14.ipynb`](https://colab.research.google.com/github/en-shuo-zhang/mic-hackathon-3/blob/main/notebooks/novelty_3_14.ipynb)
and run the cells from top to bottom. The notebook installs the simulator and runs on a CPU; there is no data to download.

In section 9, change the seed or loss size to replay the three causes. Section 4 runs six scans per strategy. For the numbers in the table below, change `SEEDS = range(6)` at the top of section 4 to
`SEEDS = range(100, 200)`; that takes roughly half an hour.

**On your own computer** (Python 3.12 or 3.13):

```bash
pip install -r requirements.txt
python -m pytest
python scripts/threshold_sweep.py     # the scans of the table below, at five thresholds (3 is ours); about two minutes
python scripts/report_threshold.py    # the tables and the figure
```

On Windows, set `PYTHONUTF8=1` first: some of the newer files are read as UTF-8. A few tests in `tests/test_paired_review.py` and
`tests/test_quarantine.py` replay saved scans and compare the numbers digit for digit. They pass on the computer that recorded them. On our
Windows computer three of them fail: the numbers differ in the last digits, and in one scan the stop comes one measurement later (36, not 35).

Each page in `docs/` about an experiment ends with its own commands.

## Challenge 3.14: novelty or artifact?

`src/novelty.py` adds four checks to the loop: the shape of the curve (costs nothing), surprise against the model's
prediction, one or two neighbour measurements for odd points, and, when no neighbour agrees, measuring the odd point
again. Artifacts stay out of the model; confirmed novelty gets four follow-up measurements around it; a point that
repeats is kept as a one-pixel feature. To score this, `ArtifactTwin` adds labelled artifacts (spike, flat top, lost
contact, noise burst) to 5% of the measurements, and `plant_regions` hides two extra regions in the replayed data.
Data set `artificial_defect_cAFM`, 100 runs per strategy (400 in all), 50 measurements each, extra measurements
included. We built the checks while looking at seeds 0-19, so the table uses new runs: seeds 100-199 (set
`SEEDS = range(100, 200)` in the notebook; numbers from a laptop, Colab can differ in the third decimal).

**Earlier work.** Asking the neighbours is not a new idea. [Ahmed et al.](https://arxiv.org/abs/2112.00600) (first posted in 2021) also measure a point close to a
surprising one and throw the surprising reading away when the second point looks normal. We found their paper on Dec 16, after building
our checks. What we add: the shape of the curve, measuring the odd point again before throwing it away, two earlier points that watch the
tip, and a count of the artifacts caught and the real readings lost. [docs/robustness.md](docs/robustness.md) compares the two step by step.

A map error of 1.0 is what you get by predicting the true average everywhere, so after 50 of 2,500 curves these maps are still rough.

| Strategy | Map error, no artifacts | with artifacts | with artifacts and the checks | Change by the checks, paired by run (± SE) | Runs improved | Given spot confirmed as novelty | Regions reached without → with the checks (given / conducting / insulating) |
|---|---|---|---|---|---|---|---|
| random | 0.828 | 0.937 | 0.847 | -0.090 ± 0.014 | 77 of 100 | 60 of 100 | 80/55/61 → 81/57/53 |
| spread | 0.859 | 0.952 | 0.816 | -0.136 ± 0.012 | 91 of 100 | 68 of 100 | 94/67/80 → 93/62/66 |
| uncertainty | 0.866 | 0.965 | 0.892 | -0.073 ± 0.019 | 68 of 100 | 1 of 100 | 22/22/37 → 23/22/39 |
| ucb | 1.298 | 1.307 | 1.253 | -0.053 ± 0.025 | 62 of 100 | 13 of 100 | 36/26/23 → 37/27/26 |

- The map got better with every strategy on average: clearly with random, spread and uncertainty, less surely with ucb
  (the change is about twice its standard error).
- 990 of the 1,076 artifacts were caught (92%). Lost contact is the hardest kind: 217 of 276 caught (79%), against 773
  of 800 (97%) for the other three. Of the 86 that got through, 33 were called novelty, 25 were kept as unconfirmed,
  20 as one pixel, and 8 spikes were not noticed.
- 3 of 18,924 normal curves were thrown away, all at the same pixel: the one recorded curve that the shape check flags.
- "Measure again" is a trade. Without it, 180 normal curves (on 29 pixels) were thrown away instead of 3: a lone odd
  point that repeats is now kept as one pixel (158 times, on 23 pixels; 131 of the times a curve that shoots up after
  1.1 V). In return fewer artifacts are caught (990 instead of 1,041) and the map error is a little higher (same runs,
  paired: random +0.012 ± 0.005, spread +0.009 ± 0.005, uncertainty +0.018 ± 0.007, ucb +0.030 ± 0.016).
- The checks cost measurements: about 4 of every 50 went to asking neighbours and 1 to measuring again. With random and
  spread the insulating region was reached less often (61 → 53 and 80 → 66 of 100 runs).
- How often is a novelty call right? Of 422 calls, 262 were in one of the three regions, 141 elsewhere (we cannot say what those are) and 19 were
  started by an artifact. When a scan reached a region, it confirmed it in 142 of 234 cases (given spot), 46 of 168 (conducting) and
  28 of 184 (insulating).
- Against the rule of Ahmed et al. on the same 400 runs: it caught 20-21% of the artifacts and threw away 173 to 394 normal curves, with a map
  error 0.032 to 0.037 higher than ours. Most of the difference is our shape check, which was written for these artifacts.
- **An artifact that does not change the shape gets through.** We added a fifth kind, one reading with only 5% to 30% of the current. Our checks
  caught 175 of 1,060 (17%) and called 74 novelty; the rule of Ahmed et al. caught 27% to 41% but threw away more real readings (138 to 385
  against 10). [Details](docs/robustness.md).
- **Other kinds of artifact are harder too.** We wrote the shape check for four kinds. Of five other kinds (contact lost midway, a gain step,
  telegraph noise, hum and a leakage current) it caught 443 of 1,160 (38%), still with 3 real readings thrown away. The rule of Ahmed et al. caught
  23% to 27%. A model with Student-t weights found 65% but also gave little weight to 1,759 real readings ([details](docs/regions-and-new-kinds.md)).
- The surprise threshold is 3 standard deviations. A lower one confirms more regions but calls more points elsewhere
  novelty ([thresholds from 2 to 4](docs/threshold.md)).
- Against a standard outlier detector (an isolation forest on the same 400 runs): given our own shape numbers it caught
  more artifacts (98%) but threw away 359 normal curves instead of 3, with about the same map error. On the raw curves
  it caught 55% and threw away most of the readings in the three regions ([details](docs/isolation-forest.md)).
- Are all four checks needed? The shape check alone catches more artifacts (99%) and costs no measurement, but it throws away 111
  normal curves instead of 3 and cannot confirm a region; its map error is 0.969 against 0.952 (difference 0.017 ± 0.009).
- **For the map alone, the checks are not needed.** Without any check, a model that gives little weight to odd readings (Student-t
  weights) has a map error of 0.932, 0.020 ± 0.011 lower than ours. But it gives little weight to half of the real readings in the three
  regions, and it cannot say what is new. Our checks are for telling something new from an artifact
  ([details](docs/simpler-methods.md)).
- **Inside the three regions the order is the other way round.** There the map error is 2.84 with the Student-t weights, 2.63 without checks
  and 2.29 with our checks, and 400 scans with unused seeds give the same order. All three are still large
  ([details](docs/regions-and-new-kinds.md)).
- We map the mean current from 1.0 to 1.25 V, where 85 of the recorded curves shoot up. With 0.8 to 1.05 V, below the jump, the checks
  do the same: 994 artifacts caught (92%), no normal curve thrown away, and a map error 0.068 ± 0.012 lower than without checks.

Limits: the artifacts are our own simulation, not the organisers'. The shape-check thresholds were set on the same
2,500 recorded curves (1 of them is flagged). The two extra regions were confirmed in only 46 and 28 of 400 runs: fewer
than half of the runs reached them (168 and 184), and most of their points were not surprising enough; the ones
measured still went into the model as normal measurements.
The simulator replays recorded curves, so a recorded curve always repeats exactly: measuring again can only catch the
artifacts we add, not one already in the recording, and it cannot tell whether the curves that shoot up after 1.1 V are
real. When we let every reading vary by about 20%, measuring again still saved most lone real points: 9 of 164 were thrown away
([details](docs/robustness.md)). It also assumes that the first voltage sweep does not change the sample, which we could not test.
On a real microscope, measuring again is the real test, except when the tip is worn. In conductive AFM a tip
can drop to a weaker state and stay there: in [Jiang et al. (2019)](https://doi.org/10.3390/ma12030459) one tip gave
22 more curves in that state, then lost all current. Our simulated "lost contact" lasts one measurement only. With a
tip that stays bad, the neighbours, measured right after with the same tip, would likely agree with the odd point: it
would be called novelty, and the follow-up measurements would map a region that is not there. Measuring again would
not catch it either. Sections 6 and 8 of the notebook test this; see the next part.

### A tip that stays weak (notebook sections 6 and 8)

The four checks look at one point at a time, so a tip that stays weak gets past them: every reading after the change
is low, the neighbours agree, and the loop maps a low-current region that is not there. `src/transfer.py` adds a check
of the instrument itself. Now and then the loop goes back to one of the two highest-current points among the first ten
measurements. If both currents drop, a local patch alone is unlikely to explain the change. Each visit costs one measurement
and is not used for the map. We tried two schedules:

- **Every 8 measurements** (`ReferenceGuard`): if both points have lost more than half their current, the scan stops
  and the measurements since the last good visit are left out of the map.
- **Adaptive** (`DriftGuard`): a visit comes sooner when recent readings are lower than the model expected, otherwise
  after 18 measurements. Both points below 82% of their first current gives a warning and the scan goes on; both
  below 50% stops it, as above.

To test this, the simulator multiplies every current after a chosen measurement by one factor (0.7 for a 30% drop) and
adds about 5% random variation to every reading. 80 runs per row; the drop starts at a random measurement between 11
and 36; 50 measurements per run, visits included ([details](docs/step.md)):

| Tip in the simulation | Map error, four checks only | + visits every 8 | + adaptive visits | Drop noticed, every 8 → adaptive |
|---|---|---|---|---|
| stays healthy | 0.769 | 0.795 | 0.780 | no false alarm in either |
| loses 30% and stays weak | 0.818 | 0.831 | 0.835 | 0 → 80 of 80 runs (a warning, a median of 10 measurements after the drop) |
| loses 90% and stays weak | 2.090 | 0.953 | 0.966 | 80 → 80 of 80 runs (the scan stopped, a median of 5 → 4 measurements after the drop) |

- A 90% drop that starts at measurement 11 to 36 was caught in all 80 runs. A later drop leaves fewer visits to notice it. The map error falls from
  2.090 to 0.966, which is still close to a flat guess (1.0): the gain is that we stop and do not trust a wrong map, not that the map is good.
- A 30% drop is noticed only by the adaptive visits, and only noticed: a warning does not remove or correct anything,
  so the weak readings (about 22 per run) stay in the map, which is slightly worse. On an artificial uniform sample, where every novelty
  is false, they caused 174 false novelties in 80 runs, against 6 with a healthy tip ([details](docs/step.md)).
- When the tip weakens slowly (30% over 20 measurements), the adaptive visits warned in 79 of 80 runs, 44 of them
  before the drop was complete; visits every 8 never noticed it ([details](docs/drift.md)).
- Cost with a healthy tip: about 4 of every 50 measurements go to visits every 8, about 2 to adaptive visits. In 240
  healthy runs (some with our added artifacts or more random variation) neither gave a false alarm.
- With a drop of random size (10% to 90%) at a random time, plus the added artifacts, visits every 8 lowered the
  average map error from 1.020 to 0.915 over 80 runs (lower in 41 of them) and caught 31 of the 37 drops larger than
  50% ([details](docs/transfer.md)).

**What if the curve shifts sideways?** [Jiang et al.](https://www.mdpi.com/1996-1944/12/3/459) observed an abrupt increase in the voltage needed to reach a given current. We tested illustrative shifts on our own recording, adding noise to every curve. Without changing the monitor, we saw warnings in 0 of 100 unshifted controls, 45 of 100 scans at 50 mV and all 100 at 100 mV. The paper used a different voltage range. [All five settings](docs/voltage-shift.md) · [Try the shift under Results](demo/index.html)

**What happens after a warning?** A warning keeps the readings. Only a stop removes a batch. [Rolling back past earlier warnings](docs/rollback.md) removes more weak readings but can cost real data. Our optional [gain correction study](docs/gain-review.md) also shows why we keep the original values. A global change in the sample can look identical to a weak tip.

Reference sites are the two highest-current retained starting points. We assume they are stable and the first ten readings use a healthy tip. The measurements come from one recording with synthetic changes. Real repeats may vary more or alter the specimen.

### An AI agent at the microscope

Fixed rules only know the artifacts we planned for. So we let an AI agent run whole scans on the simulator: it chooses each point, sees the whole
curve, decides what to measure again and what to throw away, and says from which reading on the tip was weak. 24 new scans, each with a new agent
(Claude Sonnet 5.5 in Claude Code) and 50 measurements; 10% of the readings have an artifact of one of nine kinds, and in half of the scans the tip
loses 90% of its signal. Our fixed rules (four checks and adaptive visits) ran on the same scans:

| | AI agent | Our fixed rules |
|---|---|---|
| Artifacts caught, the four kinds our shape check was written for | 42 of 42 | 34 of 35 |
| Artifacts caught, five other kinds | **41 of 42** | 18 of 35 |
| Real readings thrown away | **0 of 808** | 73 of 780 |
| Weak tip noticed / false alarms | 12 of 12 / 0 of 12 | 12 of 12 / 0 of 12 |
| Map error, healthy tip / weak tip | 0.841 / 1.011 | 0.869 / 1.037 |

- Our shape check called 22 of these 42 artifacts of the other kinds "ok"; the agent still threw away 21 of them. Our rules lost the 73 real readings
  because they drop the whole batch before a weak-tip alarm; the agent goes back to old points and finds the first weak reading (right in 11 of 12
  scans, off by one in the other).
- The difference in map error is not clear, and the agent also called more points outside our regions novelty (36 against 11).
- In 12 earlier scans the agents caught 21 of 32 of the other kinds (our rules 11 of 27). Some of them had not looked at the whole curve, so we
  added one line to the instructions and tested it on the 24 new scans.
- Limits: one sample, a simulator, one AI model, and no single bad readings with a normal shape. [Details, instructions and all scans](docs/agent.md)

**What if both saw the same curves?** The agent and rules visit different sites, so their full-scan denominators differ. Among the identical first ten readings in each scan, they excluded 19/19 and 16/19 injected artifacts respectively. Both kept all 221 other readings. This is a retrospective subset, and later evidence differed. [Matched audit](experiments/README.md#did-the-agent-and-the-rules-see-the-same-artifacts)

**Which discoveries deserve another measurement?** We tested the [idea from our first 24 scans](experiments/review/README.md) on 168 fresh simulations across five recordings. Among the readings the controller called possible discoveries, a blind Claude review flagged **14/18** injected faults on the original conductive AFM recording and **9/11** on an independent one. It also flagged 7/191 and 3/64 candidates without an added fault. Ranking curves by their largest downward step found 13 and 7 faults at the same budgets. The small advantage came from two scans with simulated leaks and did not repeat in a [targeted follow-up](experiments/validation/challenge/README.md). Map improvement remains uncertain. We would keep the original measurements for review. [Full results and controls](experiments/validation/README.md)

### PTO data sets (notebook section 7)

The PTO curves go up and down in loops, but our shape check expects current that rises with voltage, so it threw away
many normal curves: 624 in 3,000 measurements (three PTO scans, 20 runs of 50 each). `cyclic_check` compares the same
point of each loop instead. It threw away 36 normal curves and caught more of our added artifacts (89 of 141 instead
of 48). The map does not get better: on 100 new seeds per scan its error is 0.606, against 0.588 with no checks at all. There is almost
nothing to gain here: a perfect check that catches every added artifact gives 0.589, because an artifact changes the number we
map much less than in conductive AFM ([details](docs/transfer.md#why-the-pto-map-does-not-get-better)).

## How Valency MCP (Bond) changed our project

We searched for papers with Valency's MCP server, Bond, from inside Claude Code: on Dec 15 for questions about our checks and the
data, on Dec 16 to find out which of our ideas were already known. The [log](docs/valency-log.md) has 13 entries, each with the
question, the paper and what we changed. These three changed the project most:

| We asked | Bond found | We changed | What came out |
| --- | --- | --- | --- |
| Are our simulated artifacts realistic for conductive AFM? | [Jiang et al.](https://doi.org/10.3390/ma12030459): a worn tip can become weaker and stay weak | We simulated such a tip and added [visits to two earlier points](#a-tip-that-stays-weak-notebook-sections-6-and-8) | A 90% loss was noticed, and the scan stopped, in 80 of 80 scans. With the four checks only, the weak readings stay in the map |
| Has anyone already checked an odd reading by measuring next to it? | [Ahmed et al.](https://arxiv.org/abs/2112.00600): yes, and it is the closest earlier rule we know | We say that asking the neighbours is not a new idea, and we ran our version of their rule [on the same 400 scans](docs/robustness.md) | It caught 20% to 21% of the added artifacts, our four checks 92%. On bad readings with a normal shape their rule did better |
| Has anyone handled "novel or just noisy?" in an automated scan? | [Bulanadi et al.](https://arxiv.org/abs/2508.20254): they compared novelty scores; the isolation forest is one they kept | We [compared our checks with an isolation forest](docs/isolation-forest.md) | With our own shape numbers it caught more artifacts (98%), but it threw away 359 real readings where our checks threw away 3 |

Other searches found the missing source of the STEM data, showed a limit we had not written down (a repeated voltage sweep can change
some samples), or supported a choice we had already made. Several changed nothing, and the log says so.

## What is in here

| Path | What it does |
|---|---|
| `src/novelty.py` | The loop with the four checks that tell something new from an artifact, the added artifacts and the scoring |
| `src/transfer.py` | The check for a tip that stays weak (visits to two earlier points) and the shape check for the PTO loops |
| `src/sampling.py` | The strategies that choose the next point, the model and the fair comparison |
| `src/twin.py` | One interface for the simulated microscopes, your own data, and a synthetic sample |
| `src/plots.py`, `src/dkl.py` | Figures and tables; optional deep kernel learning (gpax) |
| `notebooks/novelty_3_14.ipynb` | Challenge 3.14 from start to end. Built from `src/`: run `python scripts/build_notebook.py` after a change |
| `notebooks/starter.ipynb` | The STEM starter project from before the event (see the appendix). Also built from `src/` |
| `scripts/` | One script per experiment, and the scripts that build the notebooks, the summary and the films |
| `scripts/agent_microscope.py` | The simulated microscope as one command, for an AI agent ([instructions](docs/agent-instructions.md)) |
| `results/` | The raw results (CSV), the saved scans of the AI agent, the figures and the silent films for the video |
| `docs/` | The two-page summary, one page per experiment, the paper-search log, and the text and plan of the video |

## Prepared before the event

This repository was made on Dec 17 and holds only the final version. The full history of our commits is in a private
repository, which we can show to the organizers.

The starter project in the appendix was written before the hackathon started, by 2026-12-13, with the help of Claude Code:
`src/sampling.py`, `src/dkl.py`, `src/plots.py`, `src/twin.py` (without `MexpsimuTwin`), `notebooks/starter.ipynb`,
`scripts/benchmark.py`, `scripts/build_notebook.py` and their tests.
The challenges were released on Dec 14. That day we connected the code to the simulator of challenge 3.14
(`MexpsimuTwin` in `src/twin.py` and `notebooks/novelty_3_14.ipynb`).
The first version of the checks (shape, surprise and neighbours) was written that night and committed on Dec 15 at
01:48 EST: after the challenge was released, but about seven hours before the kickoff at 09:00. It is in `src/novelty.py` and section 5 of
`notebooks/novelty_3_14.ipynb`, made by En-Shuo Zhang with Claude Code.

**Added during the hackathon (after the kickoff on Dec 15, 09:00 EST):**

- Dec 15 (En-Shuo Zhang): measuring a lone odd point again before calling it an artifact (`judge_repeat` and the fourth check in
  `run_checked`), with Claude Code.
- Dec 15 (En-Shuo Zhang): the sweep of the surprise threshold from 2 to 4 on 400 new runs per threshold
  ([docs/threshold.md](docs/threshold.md)), and the 3.14 results table above on the same seeds, with Claude Code.
- Dec 15 (En-Shuo Zhang): the comparison with an isolation forest ([docs/isolation-forest.md](docs/isolation-forest.md)), with Claude Code.
- Dec 15 (En-Shuo Zhang): the comparison with simpler methods and with another voltage range
  ([docs/simpler-methods.md](docs/simpler-methods.md)), and this README's new order, with Claude Code.
- Dec 15 (En-Shuo Zhang): paper searches through Valency MCP (Bond), run by Claude Code
  ([docs/valency-log.md](docs/valency-log.md) says what each one changed).
- Dec 15 (En-Shuo Zhang): the pictures of the video (`results/video/`, made by `scripts/video_scenes.py` and
  `scripts/video_scene2.py`; the plan is in [docs/video-script.md](docs/video-script.md)), with Claude Code.
- Dec 15 (Amine Ait Elamiri): PTO cycle checks, simulated persistent gain loss, reference checks, tests and reporting with Codex.
- Dec 15 (Amine Ait Elamiri): gradual-loss simulator, adaptive reference checks and paired drift evaluation with Codex.
- Dec 15 (Amine Ait Elamiri): the test of a sudden 30% loss ([docs/step.md](docs/step.md)).
- Dec 15 (Amine Ait Elamiri): the two-page summary ([PDF](docs/summary-draft.pdf), [how to rebuild it](docs/rebuild-summary.md))
  and the voice-over for the video ([text](docs/voiceover-draft.md)).
- Dec 16 (En-Shuo Zhang): a search for earlier work ([docs/valency-log.md](docs/valency-log.md)), and the comparison with the closest earlier
  method, a fifth kind of artifact and repeats that vary ([docs/robustness.md](docs/robustness.md)), with Claude Code.
- Dec 16 (En-Shuo Zhang): the test that shows why the PTO map does not get better (`scripts/pto_ceiling.py`,
  [docs/transfer.md](docs/transfer.md#why-the-pto-map-does-not-get-better)), with Claude Code.
- Dec 16 (En-Shuo Zhang): the map error inside the three regions, five kinds of artifact we had not planned for, and our checks together with the
  robust model ([docs/regions-and-new-kinds.md](docs/regions-and-new-kinds.md)), with Claude Code.
- Dec 17 (En-Shuo Zhang): an AI agent operates the simulated microscope, against our fixed rules ([docs/agent.md](docs/agent.md)), with Claude Code.
  The agents are Claude Sonnet 5.5.
- Dec 17 (En-Shuo Zhang): one more film for the video, the AI agent (`results/video/agent.mp4`), with Claude Code.
- Dec 17 (Amine Ait Elamiri): the [video](https://youtu.be/5uEEfLgv1oU): the voice track and the editing.
- Dec 17 (Amine Ait Elamiri, with Codex): [three matched causes and stress tests](experiments/README.md), [gain correction study](docs/gain-review.md), [voltage shifts](docs/voltage-shift.md), [optional rollback](docs/rollback.md), comparison on shared agent readings, [interactive replay](demo/index.html) and updated summary. Narration generated with ElevenLabs (Martin). The replay uses stored decisions and simulator readings.
- Dec 17 (Amine Ait Elamiri, with Codex): [blinded review of identical scans](experiments/review/README.md) and [validation on five recordings](experiments/validation/README.md), including the Ræder dataset and healthy controls. Claude Sonnet 5.5 supplied the judgments.

## Appendix: the STEM starter project

*Where should the microscope measure next?* We wrote this before the event; challenge 3.14 uses its strategies and model.

Taking a spectrum at every pixel is slow and can damage the sample. This code connects to a simulated
microscope (the [DTMicroscope](https://github.com/pycroscopy/DTMicroscope) STEM digital twin), lets different
strategies decide where to take the next EELS spectrum, and compares them under equal conditions.

![Measured points, true map, predicted map and error](results/maps.png)

To run it in Colab, open `notebooks/starter.ipynb` and run the cells from top to bottom. No GPU is needed. It takes about four minutes
(checked in Colab on 2026-12-12). The second cell group downloads `test_stem.h5` (55 MB). On your own computer,
`python scripts/benchmark.py path/to/test_stem.h5` makes the numbers and figures below.

### First results

Property: EELS signal summed from 0.35 to 0.55 eV. Each run starts from 10 random pixels, and all
strategies share the same ones. Error 1.0 means no better than always guessing the average. Mean of 10 runs.

| Strategy | How it picks the next pixel | Error after 30 spectra | Error after 70 spectra | Found the strongest pixel |
|---|---|---|---|---|
| random | any pixel | 0.322 | 0.245 | 1 of 10 runs |
| spread | an even grid | 0.309 | 0.234 | 1 of 10 runs |
| uncertainty | where the model is least sure | **0.278** | **0.233** | 2 of 10 runs |
| ucb | where the signal may be strongest | 0.354 | 0.327 | **10 of 10 runs** |

![Map error against number of spectra](results/map-error.png)

- For mapping, choosing by uncertainty helps most early on. After 70 spectra it is no better than an even grid.
- For finding the strongest signal, `ucb` is clearly best, but its map is the worst.
- It does not always help. For the 0.80-1.00 eV band, uncertainty was not better than random
  (0.871 against 0.834 after 40 spectra). All three bands are in [results/benchmark.md](results/benchmark.md).

### Limits of the starter project

- The numbers were made with scikit-learn 1.6.1 (the Colab version). With 1.10.0 one row changed, by at most 0.01.
- One sample and one data set. The "microscope" replays recorded data: no drift, no beam damage, no new noise.
- The model settings were chosen while looking at the error on this same data set, so the numbers may be slightly optimistic.
- The deep kernel learning option was not tuned. In five single runs with 40 spectra its error was 0.50 to 0.75, against about 0.25 for the
  default model. The same seed gave 0.50, 0.67 and 0.75 in three environments, so repeat it before drawing a conclusion.

## License

The code in this repository is under the [MIT License](LICENSE). The microscope data is not included; it belongs to its authors.

## Credits

- DTMicroscope by Rama Vasudevan, Boris Slautin, Utkarsh Pratiush and Gerd Duscher (MIT licence).
- The task follows its tutorial notebook `2_active_learning_dkl_COLAB-Hackathon.ipynb`. The code here was written separately.
- Data: `test_stem.h5` from the DTMicroscope repository. Its conversion notebook names the raw file
  `Plasmonic_EELS_FITO0_edgehole_01.npy` but no paper. The [NeuroBayes data notice](https://github.com/ziatdinovmax/NeuroBayes/blob/main/benchmarks/data/NOTICE)
  uses the same raw file and asks users to cite: K. M. Roccapriore, S. V. Kalinin, M. Ziatdinov, "Physics Discovery in
  Nanoplasmonic Systems via Autonomous Experiments in Scanning Transmission Electron Microscopy", *Advanced Science* 9(36),
  2203422 (2022), [doi:10.1002/advs.202203422](https://doi.org/10.1002/advs.202203422), [arXiv:2108.03290](https://arxiv.org/abs/2108.03290).
- Challenge 3.14 simulator and data: [mexpsimu](https://pypi.org/project/mexpsimu/) 0.1.1 by Yongtao Liu (MIT licence).
- The second conductive AFM recording in `experiments/validation`: [trygvrad/RNN-on-C-AFM-data, version 1.0](https://doi.org/10.5281/zenodo.3349731)
  on Zenodo, which lists its licence as "Other (Open)". The check downloads the recording when you run it; this repository holds only our results, not the recording.
- `src/dkl.py` downloads one helper file from [NumPyro](https://github.com/pyro-ppl/numpyro) 0.20.0 (Apache 2.0) when it runs.
- The offline demo embeds [Inter](https://rsms.me/inter/) under the [SIL Open Font License 1.1](scripts/assets/Inter-OFL.txt).
