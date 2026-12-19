# Session: PC Tim, track A: information weight and three probes, handoff before clearing

- Checkpoint: 2026-12-15T18:36:45+01:00
- Tool: Claude Code (Opus 5.5), PC Tim
- Task / plan: [track A](../plans/track-a-tip.md) (section "State", bullets from "Graded information weight probed"),
  [milestone plan](../plans/2026-12-15-milestone-plan.md)
- Continues: [session 2026-12-15-180221](2026-12-15-180221-pc-tim-track-a-handoff-before-clear.md)

## Outcome

- Detector unchanged (`copilot/detect/tip_event.py`, `model_v1.npz` as in commit `5869b00`). Only probes ran,
  all offline; scripts in `results/track_a/`, caches and logs in `../HackathonNSF_ext/copilot_data/`.
- Graded information weight (agreed work package): probed, **not built**. No weight lowers the two clean SimuScan
  bacteria val scans while damaged scans stay found; sharpness weights mute exactly the evidence (a worn tip
  removes sharp structure). Shrinking toward a low default is a monotone rescale and changes nothing.
- Per-scan clean reference (user's idea: lines before 103 are always clean): worse everywhere.
- Three probes by subagents, launched at the user's request: candidate 2 "damage is irreversible" (refit with 32
  new features), candidate 1 "follow one object across the change", user's idea "predict the next line, score the
  surprise". Verdicts: candidate 2 and 1 not worth building as they stand; next-line "vanish" is worth building as a
  separate catastrophic-event detector OR-ed with the trees. Numbers in the track page.

## Decisions and findings

- The absolute alarm level is cosmetic: only the order of clean against damaged scores matters (rescaling moved
  tau 0.88 -> 0.08 with identical results). Explained to the user, who had found a 0.98 threshold unintuitive.
- Our own clean scans also score high: final p_deg median 0.5-0.75 per scene kind except grating. The bacteria
  case is ambiguity of the present measurements, not an unseen scene.
- Removing the gate is a plain gain at tau from our clean scans: val missed 9 -> 7, `tune` 62 -> 57, clean alarms
  unchanged (2 of 10).
- User's rationale for the next-line idea (keep): on blob scenes a flat line after a blob is expected; on scenes
  whose structure was continuous, everything vanishing at once is unlikely without a tip change. User links it to
  variable scan speed and to a separate catastrophic-event detector. Probe confirmed the blob part (clean bacteria
  0.34 / 0.51 of tau) and the grating debris case (fires on the onset line).
- **Proposal awaiting the user's answer** (not decided): (1) remove the gate; (2) add the "vanish*struct"
  catastrophic detector, OR-ed, after checking on the full tune lists what it adds beyond (1); (3) alarm level from
  our clean scans, about 0.88, accepting the two clean bacteria val alarms; (4) candidate 2 left out unless a second
  refit per arm shows its gain beats refit noise (about 10 min); (5) then Villarrubia in `finalize`, contracts
  adapter, A4 tracker.

## Evidence and validation

- Run this session on PC Tim, interpreter `F:\Anaconda\envs\microhack\python.exe`:
  `results/track_a/a2_info_weight_probe.py` (log `probe_info_weight.log`), `a2_baseline_probe.py`
  (`probe_baseline.log`); subagents: `c1_follow_{probe,eval,figure}.py` + `c1_follow_cases.png`,
  `c2_irrev_probe.py` (log `c2_irrev_probe.log`), `c3_nextline_{signals,eval,cases}.py` + `c3_nextline_cases.png`.
  Both figures looked at by the coordinating session; they match the reports.
- Not run: detector self-check and official scoring (detector code unchanged since the last snapshot).
- Gaps: subagent subsets small (c1, c3: 160-200 scans per list); one fit per arm in c2; zero false alarms of the
  catastrophic detector rest on 390 clean scans; val has no damaged sparse scans.

## Working state at checkpoint

- `main`; this snapshot, the track page and the probe scripts go into one commit via `/git-sync` (user request).
  Remote had three newer track T commits at checkpoint time (to be merged by the sync).
- `../HackathonNSF_ext/copilot_data/`: new `probe_info_weight.npz` (tree scores of the stored model for held-back
  clean, tune, tune_sparse, val; delete after a refit), `c1_*`, `c2_*` (`c2_rows.npz` 1.4 GB, deletable;
  `c2_model_base.npz`, `c2_model_irrev.npz`), `c3_nextline_signals.npz`.
- `conda env update -n microhack -f environment.yml --prune` was started by the user at session start; result not
  checked.
- No background job running.

## Handoff

Next concrete action: get the user's answer on the proposal above (steps 1-3). If agreed: remove the gate in
`accumulate` and `TipEventDetector.step`; measure the catastrophic detector beyond the no-gate version on the full
`tune` / `tune_sparse` lists (code basis `results/track_a/c3_nextline_signals.py`, must become causal per line inside
the detector, no simulator import); rerun `python -m copilot.detect.tip_event` and official val with the audit;
propose tau; report the numbers to `Hack_Supervisor` (pending since the last snapshot).
