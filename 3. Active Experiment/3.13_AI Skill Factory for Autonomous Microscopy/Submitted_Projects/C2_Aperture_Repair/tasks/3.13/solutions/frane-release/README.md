# Five microscope skills and the AI factory that made them (challenge 3.13)

A language model (Claude Opus 5.5) writes small Python programs, called skills, that operate a simulated electron microscope. The factory runs each draft on the simulator, shows the model what happened and lets it try again. A finished skill runs without any language model.

## Result (simulator only, the organisers' scorer)

**The submitted skills score 0.942: 25 of 25 runs passed on seeds 701-705.** The counting skill alone passed **14 of 14 on seeds 701-714** (five kinds of specimen). Seeds are random start situations that were never used for development. Score per skill = share of runs passed / (1 + mean seconds / 300), averaged over the five skills; pass and fail come from the organisers' own prepare and check functions. **Simulator only: nothing was tried on a real microscope.**

**Not everything is the factory's work.** Three of the five skills come from the factory alone. An AI coding agent *outside* the factory later changed `find_particles` and rewrote `raster_count`. A colleague's working recipe was in one work order (`eucentric_height`). Three label lines were added by hand because the scorer needs them. <!-- RERUN: this paragraph and the table below are what a factory-only rerun of the two hard skills could change -->

## Who made what

| skill | made by the factory | changed later by an agent | work order | AI calls; tokens in / out | passed: factory version, seeds 201-210 | passed: submitted, seeds 701-705 |
|---|---|---|---|---|---|---|
| tem_autofocus (focus) | yes, improved an older AI skill of our team | no | focus to within 50 nm; method hinted | 1; 5,337 / 5,916 | 10/10 | 5/5 |
| eucentric_height (stage height) | yes, from nothing | label and name only | height to within 0.5 um; **a colleague's working recipe was in the text** | 3; 20,290 / 12,740 | 10/10 | 5/5 |
| center_c2_aperture (centre an aperture) | yes, replaced a teammate's skill that failed here | no | centre it; method hinted | 2; 19,559 / 8,412 | 10/10 | 5/5 |
| find_particles (find particles of a given size and shape) | first version, from nothing | **yes, about 60 lines** | factory: F1 of at least 0.6. Agent: make 40-120 nm particles work | factory 14; 333,907 / 214,844. Agent: see below | 9/10 | 5/5 |
| raster_count (count particles in a region) | first version, from nothing | **yes, rewritten** | factory: count within 15 %. Agent: make it work beyond 8 nm gold, then measure the camera axes | factory 14; 269,867 / 112,288. Agent: see below | 9/10 | 14/14 (seeds 701-714) |

- Factory total: 34 AI calls, 648,960 tokens in, 354,200 out, 61 minutes of AI time and 85 minutes of simulator time. Simulator minutes per skill, in table order: 2, 3, 5, 43, 33. Work orders: `factory/tasks.md`; prompt: `factory/factory.py`; every call and test: `factory/logs/`.
- **The agent work is only partly counted.** A first agent drafted the find_particles change: not counted. The second agent's session log shows 73 calls up to the last freeze, about 15.8 million tokens in (mostly the same conversation read again) and 78,000 out. That covers both skills plus a comparison with a teammate's skills, so it cannot be split per skill.
- On its development seeds (301-324) the agent could see the true particle positions; the factory saw only counts and scores.

## Limits

- **Lacey carbon: `find_particles` fails, 0 of 6** (strands as dark as the cubes). The counting skill was not tested there.
- **No tiling and stitching.** `raster_count` counts from one or two wide images; the task text describes tiling a region. It misses some gold below about 5.5 nm.
- **Fitted factors:** two size factors in `find_particles` and one contrast limit in `raster_count` were fitted on development seeds 301-324.
- The factory's own two hard skills were weaker: seeds 201-210 gave 9/10 for each, and on seeds 401-428 the factory's `raster_count` passed 19 of 36 and `find_particles` 12 of 20 (older versions, see below).
- Only the last change, measuring the camera axes, was frozen and tested on its own; its cost is time (raster_count 29 s against 23 s per run).

## Which version was measured where
The last change made `raster_count` measure how the camera image is turned and mirrored. Before that it used stored values. **Quote only the first two rows as results of the submitted skills.**

| test | version | result |
|---|---|---|
| seeds 701-705, all five skills | **submitted** | **25/25, score 0.942** (older version 0.945) |
| seeds 701-714, raster_count | **submitted** | **14/14** (older version 14/14) |
| seeds 601-605, organisers' own harness | *older*, stored camera axes | 25/25, score 0.946 |
| seeds 401-428, raster_count and find_particles | *older*, stored camera axes | raster_count 36/36 (factory version 19/36); find_particles powder 20/20 (factory version 12/20), lacey carbon 0/6 (both) |

The older stored-axes numbers are kept in `results/` for the record; they are not results of the submitted version.

## About the teammate's skills (Lovro)
Lovro's skills are kept in `../lovro/` and credited. (The factory's aperture skill started from an earlier skill of a teammate that used the textbook method and failed 0 of 4 here; the notes do not say whose it was, so no name is given.) On seeds 501-510 their `center_c2_aperture` passed 0 of 10 only after the beam setting of the scorer's start state had changed after they calibrated, and 10 of 10 on the same seeds when the earlier start state was restored (`results/teammate_c2_walk_restored.txt`). Their `find_particles` is listed by them as unsolved and passed 0 of 10 there; `raster_count` passed 7 of 10 alone. The factory version scored 0.87 and theirs about 0.47 (0.64 with the old aperture start state) on those seeds, on a quieter and a busy computer, so the times are approximate. The changed skills were not run on these seeds.

Details: `REPORT.md` (all tests and mistakes), `HISTORY.md` (origin of each skill), `PLAN_FACTORY_RERUN.md` (idea written on 17 Dec; <!-- RERUN: status line of the plan -->not part of the numbers above).

## How to run
**Check without a simulator** (Python 3 only, from this folder):
```sh
shasum -a 256 -c SHA256SUMS
python3 -m unittest discover -s tests        # 17 tests: checksums, numbers, run-time rules, licences, privacy
python3 runner/judge.py results/acceptance_701_714.jsonl
```
In that output and in `runner/RULE.md`, "e/new" or A is the older version (`earlier_versions/fixed_axes`) and "h/new" or B is the submitted one (`skills`).

**With the simulator.** A fresh copy was tested with short runs on development seeds (the factory with a stand-in for the AI, so without a real model call). Tested with Python 3.12 on macOS, MLM3_Challenges commit 0a7f657 and EDMORE commit 2a342b2. An image needs about 2 GB of memory with the low-memory start.
```sh
git clone https://github.com/christophys/MLM3_Challenges
git clone https://github.com/ben-mengz/EDMORE
export MLM3_DIR=$PWD/MLM3_Challenges EDMORE=$PWD/EDMORE PKG=/path/to/this/folder
python3.12 -m venv venv && . venv/bin/activate
pip install -r $MLM3_DIR/requirements.txt $EDMORE/vendor/talos-twin/wheels/*.whl
playwright install chromium

# window 1: simulator
python "$PKG/runner/twin_two.py" --headless --no-browser --port 7524
# window 2 (same exports and venv): organisers' scorer on the submitted skills
cd $MLM3_DIR && python -m mlm3.skills "$PKG/skills" --seeds 3 --first-seed 1 --port 7524
# compare versions on one seed; the arguments are output file, then task:specimen:first seed:last seed
SETS=A,B python "$PKG/runner/live.py" out.jsonl raster_count:std:301:301
# the factory itself; needs the signed-in `claude` command and uses your AI quota
python "$PKG/factory/factory.py" center_c2_aperture --start "$PKG/factory/start/center_c2_aperture.py" --out my_run
```

## Folders
`skills/` the submission. `factory/` loop, prompts, start skills, logs of the first factory run. `earlier_versions/` older skills for comparison. `results/` raw data. `runner/` test tools. `tests/` checks that need no simulator. `third_party/` licence texts. `first_factory_version_16dec/` **the older first factory version** as first committed on 16 Dec (its `find_particles` and `raster_count` are the factory's own, before the agent work; scores 0.905 on seeds 1-3 and 0.934 on 201-210 belong to it, not to the submitted skills). The public export keeps only its skills, logs and README; its loop code, work orders and start skills are the same as `factory/`, which holds them in portable form.

## Disclosure and credits
- **Before the official start (15 Dec 2026, 16:30 Zagreb time):** the organisers' example skills were run on 14 Dec (score 0.193, only `tem_autofocus` present). The factory's start skills, an older AI-written autofocus and a teammate's aperture skill (`factory/start/`), are older than the factory run; their dates are not recorded. The factory run, the five skills, the agent work and all tests are from 16-17 Dec.
- **Credits:** the challenge, the TEM digital twin and the scorer are the organisers' (Christoph T. Koch, Manish Kumar, Meng Zhao, Humboldt-Universitaet zu Berlin; MLM3_Challenges, commit 0a7f657) and are not copied here. EDMORE (Apache License 2.0, commit 2a342b2) is changed in one runner file, see Licences. A colleague's working recipe is in the work order of `eucentric_height`. Lovro's skills are kept in the team's working repository and are not part of this folder. Python, NumPy, SciPy and scikit-image; no pretrained weights.
- **AI tools:** Claude Opus 5.5 inside the factory (34 calls, called through the `claude` command, no tools). A Claude coding agent outside the factory changed `find_particles` and rewrote `raster_count`; AI test agents and an independent AI review proposed changes and checked numbers (`HISTORY.md`). Claude Code built the tests and this package description.

## Team and links
Team and names: to be filled in by the team before submission. Paper: `paper.pdf` in this repository (two pages). Video: none.

## Licences
- **Our own code has no licence yet. The team still has to choose one; until then nobody has permission to reuse it.**
- `runner/twin_lowmem.py` contains changed code from EDMORE (Apache License 2.0). Licence text and notices: `third_party/EDMORE/` (`LICENSE`, `NOTICE`); the file carries its own change note.
- `factory/start/center_c2_aperture.py` was written by a teammate, whose agreement is needed for any licence.
- The simulator, the scorer and the vendor's AutoScript client are not included here and keep their own licences.
