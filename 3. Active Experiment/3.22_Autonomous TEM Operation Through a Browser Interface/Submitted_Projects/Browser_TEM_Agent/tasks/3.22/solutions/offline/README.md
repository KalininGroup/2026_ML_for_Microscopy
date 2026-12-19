# 3.22 · Screenshot control of the virtual TEM

The updated guard checks the entire clock, its unit and the report heading at confirmation. It retained 9/10 recorded passes. On the exposed 29-case review set it improved from 17 to 23 passes and from four false completions to zero. See review.json. The development tables below and saved results describe the original build. The supplied recordings are external. No live controls are used.

**Recorded UCF scenario 03-au-hrtem.** Nine complete histories reproduced, four reversed turns recovered. One failed setup remains in the denominator of ten.

**Derived screen tests.** The guarded policy passed 64 of 64 local cases. These are development tests built from the same pixels. They provide no estimate of success on new sessions.

[Action transcript](results/guard.json) · [Case results](results/guard4.json)

## Replay on the mini

The permitted input is the local archive from 16 December, immutable under its original SHA-256 manifest. The program checks the manifest and each consumed file. It requires Python 3.10+ and Pillow, tested with Python 3.12 and Pillow 13. It never opens a browser. Keep the recordings on the mini.

```sh
python3 -B replay.py /absolute/path/to/recordings
```

This one command prints the E04 demonstration, runs the recorded and simulated tests serially and checks every proposed action. Each replay costs two starts under this project's budget. Use a fresh authorized allowance. The implementation allocation is spent. The default guarded replay exits nonzero on any unexpected case failure. Add `--out /absolute/new/folder` for JSON predictions and case metrics. Use `--mode fixed` or `--mode located` to replay the controls. Control failures are listed without a nonzero exit. The local evaluator is [check.py](check.py). Hillclimb reads JSON transcripts as data. It does not rerun inference. The original job ledger and screenshots remain on the host.

## Use the agent with saved screenshots

Copy [agent.py](agent.py) and [bank.json](bank.json) together for offline use. From the package directory, pass an ordered PNG sequence to `python3 -B agent.py` or call `Agent().step(png_bytes)` on the same instance for each successive observation. Start a new instance for each episode. The policy receives no filenames, labels, URL, browser data or identity of the case. Its output lists proposed controls only. It has no facility to dispatch them.

* F12 opens the visible report. F8 opens the camera panel. A click is proposed at the located disclosure arrow. The initial monitor and pedestal checks use the calibrated layout.
* A turn closes F12, clears selection, selects F for focus or I for intensity, requests a single W or S increment, then reopens F12. The next screenshot determines the next turn. A reversed increment is flagged. One focus increment is 5 nm. Intensity is stored in hundredths per metre.
* Focus must reach −60 nm and the focus check must appear before intensity adjustment. Two checked marks, the 2/2 total, a visible Lab complete banner, −60 nm and 20.70 /m must agree twice. A confirmation requests a report refresh. The displayed clock must advance. Success is `done`. A refusal is `stop` with no controls. The limits are five holds and 52 observations per episode.
* Example E04 frames 005 to 007 show −15, −10 and −15 nm. The recorded runner substituted W for the proposed S. The next S restored the prior setting. At frame 022 the report already shows two checks at 21.00 /m. The agent continues to 20.70 /m and confirms at 37 and 40 seconds.

## Evidence and failure modes

| Method | Recorded | Simulated | Simulated false completions | Simulated recoveries |
|---|---:|---:|---:|---:|
| [Fixed crops](results/fixed3.json) | 9/10 | 16/64 | 7 | 6/16 |
| [Located panels without clock ordering](results/located1.json) | 9/10 | 60/64 | 4 | 16/16 |
| [Located panels with clock ordering](results/guard4.json) | 9/10 | 64/64 | 0 | 16/16 |

The fixed control ports the revised archived crop reader and two-observation rule. All arms use the same inputs, calibration access and cap. The guarded version also requires an unambiguous title for each visible panel, exact recognized glyphs, the panel identifier and readout labels. Checking clock order removed four false completions on frozen or backward clocks. With zero observed stress errors, no finite reduction factor is estimated.

* [Recorded cases](replay.py) cover 278 observations. E04 through E12 use every recorded frame. On E03 the old runner toggled F8 instead of expanding. Replay stops after three observations at the unsupported branch and always charges a failure. The five subsequent toggles provide no outcome for expansion. Preset actions override policy proposals before control starts. The historical action log supplies expected observations and applied keys. This is replay consistency on familiar data, with no causal evidence about unobserved branches.
* [Stress tests](fixtures.py) use 24 fixed or translated panel sequences with both directions of focus and intensity, including 16 reversed turns. Forty additional cases cover corrupt, ambiguous, stale and interrupted displays, sticky checks and bounded waiting. Each simulated trajectory advances only on a matching proposal. An unsupported action fails the case immediately. Only 26 cases call for completion. Correct refusal and correction also count. No microscope physics is simulated.
* Predicted key counts include proposals superseded by presets. Stress costs differ because errors terminate trajectories. The fixed, located and guarded policies consumed 153, 305 and 305 simulated observations. The recorded proposals were identical in cost. The guarded pair of panels took 6.78 seconds including verification, with a reported peak replay memory of 117,194,752 bytes.
* [Calibration](calibrate.py) uses archived glyphs, two visible title states and setup landmarks. Six E04 frames contributed setup or clock patches. The first prototypes lost camera titles on window focus changes, then rejected the same clock digit in a different column. The final bank includes both renderings. The generated screens reuse calibration and E04 crops. Separated scorers do not make those pixels independent.
* Only native-scale, opaque PNGs with known text are supported. Independent translations are tested after the initial setup. Zoom, altered fonts, new scenarios, rerendered digits and a changed simulator version can defeat the reader. A replayed sequence with internally consistent advancing times can fool it. The intensity reference is empirical. Neither physical coherence nor image quality is measured. No official numerical scorer exists in the starter. No live access or instrument test was performed.
