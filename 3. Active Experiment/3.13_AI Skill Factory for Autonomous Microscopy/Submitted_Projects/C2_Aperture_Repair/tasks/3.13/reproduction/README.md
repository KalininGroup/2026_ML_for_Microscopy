# 3.13 · Reusable microscopy skills · reproduction package

<!-- release-reference -->
[Matched implementation on this revision](../solutions/frane-release/) · [Original source](https://github.com/pitfa19/mic-hackathon-3/tree/8884e4ff550541702a32f940514c6fdf3c54ba35/tasks/3.13-frane/solutions/frane) · [Offline evidence check](replay.py)

**What this reproduces.** Recorded outcomes of Frane's skill factory on the organisers' simulated TEM, recomputed from saved per-run rows. **Simulator only. Saved rows only: nothing here starts the simulator or runs a new seed.** There is **no single aggregate**. Each block below is its own version and seed set and is never pooled with another.

| Block | Version | Seeds | Recomputed from rows |
|---|---|---|---|
| A | factory version of 16 Dec (logged skills) | 201–210 | 48/50, 0.934219 at logged times; post hoc raster threshold 0.3 instead of 0.2: 49/50, 0.953124 (not a logged result) |
| B | **submitted skills** | 701–705 | 25/25; per-skill scores 0.968, 0.980, 0.991, 0.856, 0.918; five-skill mean 0.9424 (this test only) |
| B | submitted skills, counting skill | 701–714 | 14/14 (five specimen kinds) |
| baseline | organisers' example skills | 1–3 | 0.1933; only `tem_autofocus` exists, the other four score 0. Different seeds, so only a rough anchor |
| limits | older versions | 401–428 | `find_particles` on lacey carbon 0/6 (both versions); `raster_count` factory version 19/36, later stored-axes version 36/36; neither is the submitted file |

Also kept apart: the older stored-axes version scored 0.9450 on 701–705 (acceptance rule: the submitted version must be no more than 0.01 lower).

## Run offline (seconds)

Python 3.10 or later, standard library only, from any directory:

```sh
python3 -I -B -O replay.py
```

(Use the full path to `replay.py` if you are not in this folder.) It verifies the SHA-256 of all 14 shipped files (`sources/`, `evidence/`, `SOLVER_PIN.json`, `verify_solver.py`), rejects any extra, missing or altered file, rebuilds `evidence/*.csv` from the original sources, recomputes the numbers above and ends with `PASS task 3.13: 14 shipped files verified ...`. Any mismatch prints `FAIL ...` and exits 1, also with `-O`. It writes nothing.

## What is shipped

- `sources/` original, unmodified files at the paths and commits named: `frane-8884e4f/` from branch `frane` of the public repository (`tasks/3.13-frane`), `main-4c8fc35/` from `main` (`tasks/3.13`, the 17 Dec replay input and `research/replay_1217.py`). Digests are in `replay.py` (`MANIFEST`).
- `evidence/` compact tables rebuilt from those sources: `accepted_701_714.csv` (68 runs, two versions), `older_401_428.csv` (124 runs), `heldout_201_210.csv` (50 runs plus raster counts at both thresholds).
- Pass rules: `tem_autofocus` |defocus| < 50 nm; `eucentric_height` |end| < 0.5 µm; `center_c2_aperture` end < 0.01; `find_particles` F1 ≥ 0.6; `raster_count` within 15 % of the true count. Score per skill = pass share / (1 + mean seconds / 300).

## Deeper: the pinned clean solver

```sh
git clone https://github.com/pitfa19/mic-hackathon-3 && cd mic-hackathon-3
git checkout 8884e4ff550541702a32f940514c6fdf3c54ba35
mkdir -p ../solver && git archive HEAD tasks/3.13-frane/solutions/frane | tar -x -C ../solver
python3 verify_solver.py ../solver/tasks/3.13-frane/solutions/frane     # this package's verify_solver.py, 72 files
cd ../solver/tasks/3.13-frane/solutions/frane
shasum -a 256 -c SHA256SUMS && python3 -m unittest discover -s tests && python3 runner/judge.py results/acceptance_701_714.jsonl
```

`judge.py` should print `part 2, score 701-705: A 0.9450  B 0.9424` and `VERDICT: B (h/new)`.

To rerun the simulator (not done here; needs Linux or macOS, Python 3.12, about 2 GB of memory per image): clone the organisers' `christophys/MLM3_Challenges` at commit `0a7f657` and `ben-mengz/EDMORE` at `2a342b2`, then follow "How to run" in the solver's `README.md`. Seeds 701–714 were run once under the rule in `runner/RULE.md`; a new run is a new test, not a replay. The factory itself needs a signed-in `claude` command and spends AI quota.

## Limitations (as recorded)

- Three of five skills come from the factory alone; an AI coding agent outside the factory later changed `find_particles` and rewrote `raster_count` (README of the solver, "Who made what"). Development seeds 301–324 were visible to that agent.
- A: the 0.3 raster threshold is retrospective (post hoc), not a logged result. With it seed 201 clears the 15 % tolerance by only 0.58 percentage points (recomputed by `replay.py`: 246 against 215). Seed 203 `find_particles` still fails.
- Few seeds: 5 runs per skill, 14 for the counting skill. Times come from a shared computer, and the simulator builds up a hidden stage offset in long sessions.
- No tiling and stitching in `raster_count`; no gold below about 5.5 nm; lacey carbon fails.
- Nothing was tried on a real microscope. Blind or official scores are unknown.
