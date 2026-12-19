# Session: PC Nick, track Q: write-up material done, score fixes, handoff before clearing

- Checkpoint: 2026-12-16T10:36:05+01:00
- Tool: Claude Code (session `Nick-Q-Quality_Continue`)
- Task / plan: [track Q](../plans/track-q-quality.md), [morning regroup](../plans/2026-12-16-morning-regroup.md)

## Outcome (all details and numbers on the track page)
- Simulated repeat scans: the one-scan prediction holds on silicon, fails on structured samples with slow feedback and
  fast scanning; two scans then repeat the same wrong image.
- Lag grade checked against the heights alone: 0.94 over the 40 files; it supports two tiers, not single files.
- Write-up for 1.12 in short and long form, with figures.
- Corrected: the predicted detail size is tested by 16 files, not 39; the other 24 sit at the limit of the method.
- `metrics.py` reduced to the numbers the score uses, the rest in `candidates.py`; numbers identical.
- Damage table on its own scan list, baseline with `model_v1`.
- Fixed: a lag that cannot be measured no longer gives a perfect grade. The 40 files are not affected.

## Not done
- Damage table with track A's final alarm (the alarm does not exist yet).
- `copilot.control.bench` not run to the end after the last fix (too long, path not touched).

## Failed or misleading approaches
- Correlation 1.00 between the two lag grades after removing the scanner offset is no independent proof.
- Equal averages on the silicon grid do not show that repeating means being right.
- The repeat check does not work on atomic-scale images (detail sizes 200 to 4.2 nm, alignment above 30 nm).

## Next action
Track page, "Handoff: start here", point 1.
