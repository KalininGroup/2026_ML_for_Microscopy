# The factory

**LLM.** Claude Opus 5.5 (`claude-opus-5-5`, Anthropic API) running as an agent in Claude Code (desktop app), with a
shell, file editing and image reading. No local model.

**Loop.** The agent runs the loop itself, one task at a time:

1. **Draft** a skill file from the task table and what earlier probes showed (`skills/<task>.py`).
2. **Run** it on the twin on development seeds: `python dev_run.py <task> <seeds>` = bench `prepare` (seeded start),
   the skill's `run`, bench `check` (ground truth), timing; one JSON line per seed, appended to `logs/<task>.log`.
3. **Read** the result: pass/fail, the truth numbers (defocus, Z error, aperture metric, count, F1), the skill's own
   output, and when it fails, **probes** that may use the twin's truth (factory side only, never in a skill):
   saved frames with truth overlays, scans of a metric against a hidden quantity, the twin's source code.
4. **Repair** the skill (or recalibrate a constant from truth) and go back to 2.
5. **Stop** when the development seeds pass, then score on unseen seeds with the official bench (locally or on
   Kaggle, `kaggle/push.py`).

**Prompts.** The user's instruction for the session ("do the tasks from #3 ... this is for a hackathon and we need
to win") and the challenge README (`ext/MLM3_Challenges/skill_factory/README.md`, the task table and the rules:
AutoScript only, no LLM or `twin.*` in skills). Everything after that is the agent's own planning; there is no
fixed prompt template.

**Factory-side tools** (may use truth; the skills never import them):

| file | use |
|---|---|
| `tw.py` | connect, `metrics()` (hidden truth), FluCam helpers; `TWIN_PORT` picks the twin |
| `dev_run.py` | the run-and-check step of the loop |
| `probe_euc.py` | eucentric: tilt walk against Z error, magnification and defocus |
| `cal_c2.py`, `c2lib.py` | C2: centre the aperture by truth trilateration, measure the column walk b and the Jacobian |
| `grab_rc.py`, `grab_rc2.py`, `rc_tune.py` | raster_count: frames with the truth particle list, detector tuning, image rotation fit |
| `grab_fp.py`, `fp_tune.py`, `probe_rot.py` | find_particles: frames + truth, segmentation and size factors, rotation per magnification |
| `profile_skill.py` | time per step of a skill |
| `factory_log.py` | the summary table of `logs/` |

**What the loop learned from truth and froze into skills** (each is a calibration constant, documented in the skill):
the C2 column walk model b = b0 + J·v (6 truth-centred calibrations), raster_count's count bias (÷1.036, 4 frames), the
find_particles size factors per shape.

**Not instrumented.** LLM calls and tokens were not counted per task (the agent ran as one long session). Iterations
per task are counted from the skill versions; twin time per task is in `logs/SUMMARY.md`.

| task | skill versions | what each repair fixed |
|---|---|---|
| tem_autofocus | 2 | coarse-to-fine with a re-search when the minimum is at the edge |
| eucentric_height | 4 | registration locked on the illumination patch (flat-field, spread beam); a −30 µm defocus cancels +30 µm of Z (measure at ±30 µm) |
| center_c2_aperture | 7 | concentric expansion converges ~60 µm off (column walk b); crossover search lost the beam (tracking); clipped beams bias centroids (small beams); beam left off-screen (reset + spiral search); b varies per column (predicted from the measured J); acquisition scan halved (55 → 27 s) |
| raster_count | 6 | no particle contrast in focus (−3 µm); flat contrast curve at 21.5 kx (focus at 200 kx); holes counted (mask); camera returns 512 px for 256 (4 tiles → 1); +3.6 % bias; after another task the height/focus is tens of µm off and the 200 kx contrast search finds false minima (eucentric height + eucentric focus instead: 5/5 after a randomized column, Z −55…+46 µm) |
| find_particles | 3 | rotation depends on magnification (measured by stage moves); sign of the mapping; focus; parked on the view offset |
