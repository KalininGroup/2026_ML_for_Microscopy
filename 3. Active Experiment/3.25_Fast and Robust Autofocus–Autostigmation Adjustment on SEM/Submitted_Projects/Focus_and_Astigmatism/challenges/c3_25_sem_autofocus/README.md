# 3.25 Finding focus and astigmatism on an SEM with few images

> **In one sentence:** can a program find the focus and stigmator setting an expert chose, with as few images as possible? On fields of view never seen, if one step of error is accepted, all three methods we ran reach about 90 % (ours about 91 %, a simple line search that needs no training 89.9 %, the authors' trained agent 88.4 %); **our gain is fewer images: 14.9 against 28.4 and 23.4**. On the exact setting, as the organisers' rule asks, ours succeeds in 90.7 % of the attempts, the line search in 78.6 %, the agent in 76.2 %.

| | |
|---|---|
| Status | partly solved: good on most fields, unreliable on about six of 40; the published methods MAPFoSt and DeepFocus were not run |
| Data | real: 25 346 images, 40 fields of view, 10 specimens, one Hitachi SU7000 (SEM-FASTGym). The images just outside each recorded range are synthetic |
| Checked by a microscopist of the team | field 17: our usual wrong stop (second figure, middle) appears well focused and stigmated. In our reading, field 17 is then about 97 % right by eye, not 75 %. The 90.7 % does not change: it follows the organisers' rule |
| Checked by a microscopist of the team | field 21, by eye: our usual wrong stop (second figure, middle) is focused, and the expert's setting of the dataset (left) does not pass as focused. In our reading, our loss there is measured (0.53 to 0.58 of the expert's fine detail) but not seen by eye, and the label of field 21 itself is in doubt. The 90.7 % does not change |

## The problem
Focus and the two stigmators (which make the beam round) must be set again after each change of sample, place or magnification. Each test image costs time and dose.

The dataset holds each field imaged at every combination of the three settings, on a grid of 7, 9 or 11 steps per axis. A controller starts anywhere on the grid, asks for images one by one (50 at most) and must stop on the expert's setting. One step away counts as wrong. Going more than two steps outside the recorded range ends the attempt.

## What we did
1. **Reduce each image to its power spectrum**, in rings (fine to coarse detail) and directions. Blur removes fine detail, astigmatism removes it in one direction. A sideways drift of the sample changes almost nothing.
2. **Look only at changes** between images of the same field, in two coarse rings and six directions. The specimen's own spectrum is never shown, so the network cannot easily recognise training specimens.
3. **Update a probability map.** A small neural network reads all images taken so far and gives each setting a probability of being the best (`belief2.py`).
4. **Move to the most probable setting. Before stopping, look at its six direct neighbours** (`controller.py`).

The usual route estimates the correction from two images and jumps (MAPFoSt, DeepFocus). We search, because the task asks for the exact grid point.

## Results
Within one step of the expert's setting all three reach about 90 %; our gain is fewer images (14.9 against 23.4 and 28.4). On the exact setting ours leads with 90.7 %. Official evaluation function of the kit, all 25 346 starts. Each field is tested with a network that did not train on it (the kit's five groups).

| Controller | Exactly right (high is good) | Images used (low is good) | Wrong stop | Left the range |
|---|---|---|---|---|
| **Ours** | **90.7 %** | **14.9** | 3.5 % | 5.8 % |
| Ours, without synthetic images around the range | 93.6 % | 16.7 | 6.3 % | cannot leave |
| Authors' agent (reinforcement learning), their script, one training | 76.2 % | 23.4 | 12.7 % | 0.7 % (10.4 % ran out of images) |
| **Simple, not trained: the kit's line search** (on each axis two probes, then a jump to the top of a parabola) | 78.6 % | 28.4 (20.1 different) | 17.4 % | 2.3 % (1.7 % ran out of images) |
| Simple: climb towards the sharper image, one axis at a time | 52 % | 19.0 | 48 % | told where the range ends |
| The same, diagonals included | 75 % | 34.2 | 25 % | told where the range ends |

**How sure is the lead?** The starts of one field are not independent, so we drew the 40 fields again 10 000 times (`results/intervals.json`). Ours: 83 to 96 %. Line search: 67 to 88 %. Authors' agent: 67 to 85 %. Our lead is 12 points over the line search (5 to 19) and 14 over the agent (8 to 22). Between these two no difference is shown (-5 to +10). Ours is not better everywhere: it is higher than the line search on 19 fields and lower on 20, by little, except on fields 10 and 17. The gain comes from the hard fields. The line search's settings were chosen on the training fields only.

**Much of our lead is the last step.** If one step of error is accepted, the line search reaches 89.9 % and the authors' agent 88.4 %; ours stays at about 91 %. Then our gain is mainly half the images. (The 89.9 and 88.4 % count every attempt that ended within one step, also those that ran out of images; without them the agent has 84.6 %, `results/authors_agent_output.txt`. Ours with one step accepted was computed only with our faster evaluation, 0.909 with and without, `results/neighbours_job_log.txt`.)

![Success per field of view](result.png)

*Each column is one field. Blue: ours. Orange: the authors' agent. Grey diamonds: the line search. Green: ours when the whole acquisition day was kept out of training. Look at the low points: 14 and 21 fail for everybody; 12, 13, 16 and 17 drop when their day is new. The authors' agent is clearly better on 8, 9 and 12, the line search on 10, 16 and 17. Numbers: `by_field.csv`, `results/line_search_by_field.csv`.*

**Where do the failed attempts end?** We ran the controller again from every start of four fields and saved the last setting (`where_it_stops.py`, `results/stops.csv`). **The four were chosen because they are our worst**: 14, 21, 17 and 13. They are not typical of the 40. Of their 818 wrong stops, 799 fall on only four settings. The success rates are those of the full run.

| Field | Attempts | Exactly right | Wrong stop | Left the range | Where the wrong stops are |
|---|---|---|---|---|---|
| 14 | 1331 | 29 % | 27 % | **44 %** | 351 of 357 on one setting, two focus steps away |
| 21 | 729 | 51 % | 42 % | 8 % | 196 of 303 at focus -2, stigmators -3 +1; 94 at -1, -4 +1 |
| 17 | 729 | 75 % | 22 % | 3 % | all 158 on one setting, one step away on both stigmators |
| 13 | 343 | 78 % | 0 % | 22 % | none |

![Expert's image, usual wrong stop and a bad end for three fields](stops.png)

*Middle of the recorded images, 360 of 388 pixels, each with its own grey scale. Left: the expert's setting. Middle: where our controller wrongly stops most often. Right: bad ends (field 14: a stop on a completely blurred image; fields 21 and 17: the first start in the list that leaves the range). **The view moves when the settings change:** in fields 14 and 21 left and middle do not show the same part of the specimen, so compare how fine the detail is, not the objects. Only field 17 can be compared point by point.*

- **Most wrong stops are not blurred images, but not all are as good as the expert's.** The measured power in the fine detail, relative to the expert's setting, is 0.99 in field 17 (to a microscopist of the team it appears well focused and stigmated; counting these 158 stops as right, field 17 is 97 % right by eye), 0.90 in field 14, and **only 0.53 to 0.58 in field 21**: there the image looks focused to us, but it has lost fine detail. A microscopist of the team finds our stop focused and the expert's setting of field 21 not focused: in our reading the loss is measured but not seen by eye, and the label of that field is in doubt. All of them count as wrong in the 90.7 %.
- **The real failures.** In field 14 nearly half of the attempts (591) leave the allowed range, half of them within 5 images, and 5 stop on a blurred image or outside the recorded range. In field 13 every failure (74) leaves the range. Most of these starts lie near the edge of the range, where the images are blurred. Without the limit of the range (second line of the result table) field 13 reaches 98 %, field 14 stays at 25 %.

**Why it stops there.** The usual wrong stops are local maxima of the sharpness (`maxima.py`): field 17, one step away on *both* stigmators; field 14, two focus steps away; field 21, a few steps away (checked for two of its three stops). Field 16 has one too, one step away on all three axes, at 0.97, and field 12 at 0.5-0.7; these two were not run again.

Six direct neighbours cannot reveal a maximum on the diagonal. With 18 neighbours, success on fields 16-17 (their day kept out) rises from 58 % to 86-88 %, for 31 images instead of 17 (our faster evaluation, not the kit's function: `results/days_job_log.txt`; all fields: `results/neighbours_job_log.txt`). The expert's setting can be found there: the line search, with another sharpness measure, stops on it in 95 and 100 % of the attempts on fields 16 and 17. So our method is part of the problem.

## Why we believe it
- **New fields:** 90.7 % by group: 95.5, 89.7, 97.6, 94.3, 77.5 %.
- **A whole day kept out** (7 days, two trainings, our own faster evaluation): 87.5 and 88.5 %, 16.6 images. This is the closest we have to a new material.
- **No help from the synthetic images.** The kit warns that a program may learn to recognise them. Ours does better without.
- **The direction of the blur matters.** With one sharpness number in place of the spectrum: 82-85 %, with 3-4 more images.
- **The neighbour check matters.** Without it 60 %, with it 91 %, for 7 more images.
- **The target is physical.** In all 40 fields the expert's setting has the most power between 0.044 and 0.128 cycles per pixel. We chose that band after seeing all fields; most neighbouring bands agree in 38-39.

## Limits and open doubts
- **We cannot call it the best.** The published autofocus methods MAPFoSt and DeepFocus are in the kit, and we did not run them; they may need fewer images. Of the kit's other search rules we ran two, the line search and a climb (70.5 % with 38.1 images).
- **The average hides bad days.** With the day kept out, four days give 91-99 %, three give 58-73 %. The program cannot tell in advance that it will fail.
- **Fields are not specimens.** In the 90.7 % test, other fields of the same specimen are usually in training.
- **Some choices saw the results.** The design was changed after seeing earlier results on all groups; only the stopping threshold was chosen on the other groups. One training for the main result.
- **The move rule knows the size of the test range:** it avoids jumps of more than 5 steps from the likely optimum. A real microscope has no such border.
- **One microscope, replayed.** No charging, contamination or real drift during the search, no test on an instrument. DeepFocus needed retraining on a second microscope; we expect the same.

## How to run it
From the repository root, on Linux. PyTorch must already be in the system's Python.

| Command | What it does | Time |
|---|---|---|
| `bash challenges/c3_25_sem_autofocus/scripts/tables.sh` | installs the kit, downloads the data (Zenodo), computes the spectra | not measured |
| `.../scripts/train.sh` | first version; needed only by the `old` comparison in `train2.sh` | about 25 min, large GPU |
| `.../scripts/train2.sh` | trains the networks | 36 min, large GPU |
| `.../scripts/official.sh` | the result table (`PICK` in `controller.py` holds the thresholds) | 16 min, 32 processes |
| `.../scripts/days.sh` | one day kept out | 28 min, large GPU |
| `.../scripts/line_search.sh` | the kit's line search and climb, and the intervals | about 20 min, 4 processes |

Results go to `outputs/3.25/`. After `tables.sh`, inside this folder with `venv325` active: `climb.py`, `sharpest.py`, `maxima.py` (seconds each); `figure.py` and `line_search.py intervals` need only the two files by field. `python where_it_stops.py 2 14 21 17 13` runs the stored networks from every start of these fields (about 6 minutes on 2 processes; it needs `weights/` copied as below), then `python stops_table.py` and `python stops_figure.py`. Output of `climb.py`: `results/climb_output.txt`. `authors_agent_check.py KIT/outputs/runs/cv5_plain47_64_64_32/seed0` summarises the authors' agent from the kit's files.

**Run again for this page:** `climb.py`, `sharpest.py`, `maxima.py`, `figure.py`, with the same numbers; the line search, twice (the sharpness tables were made again for 18 of the 40 fields); the official test on fields 1, 2, 9, 16 and on the four worst, with the stored networks: same values as the full run. **Not run again:** the five scripts. The five networks the controller uses (`belief2_lite_f0..f4.pt`, one per fold) are in `weights/`: copy them to `outputs/3.25/` to run `controller.py` without training. In our run of `train2.sh` the trainings finished but its last summary step stopped with an error (missing `old` results); we made the summary from the saved files. The authors' agent: `run_cv5.py --seeds 0` in the kit, after its three table scripts.

## Use of AI
The code, the analyses and the write-ups were written with an AI coding assistant (Claude Opus 5.5, Anthropic), directed by the team; the team set the goals, reviewed the results and approved the write-ups.

## Sources
- Kit and authors' agent: Zhang et al. 2026, [SEM-FASTGym](https://github.com/zzy-kevin/SEM-FASTGym), MIT. Data: [10.5281/zenodo.25042491](https://doi.org/10.5281/zenodo.25042491), CC BY 4.0.
- Schubert, Saxena, Kornfeld 2024, DeepFocus, [10.1038/s41467-024-45042-3](https://doi.org/10.1038/s41467-024-45042-3).
- Binding, Mikula, Denk 2013, MAPFoSt, [10.1017/S1431927612013852](https://doi.org/10.1017/S1431927612013852) (abstract read only).

## Licence and public version
Our code: MIT. Data and images of others keep the licence of their owners: see [NOTICE.md](../../NOTICE.md).
