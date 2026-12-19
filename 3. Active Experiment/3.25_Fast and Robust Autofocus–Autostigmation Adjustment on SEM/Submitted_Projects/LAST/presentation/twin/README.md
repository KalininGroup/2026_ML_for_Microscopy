# LAST workstation (verified replay)

A static, dependency-free page that replays recorded LAST episodes side by side. It shows the actual
micrographs, requested and acquired settings, paid scans, zero-cost events (cached score reads,
return requests, STOP), the steer_lmin score of each acquired frame and the path in two setting
planes. Both panes advance by cumulative paid scans; a pane that finishes holds its terminal state,
and the expert setting and verdict appear only when both controllers have finished.

Build and preview (paths relative; works at any subpath such as `/last/`):

```powershell
python presentation/twin/build.py site/last
python -m http.server 8000 --directory site
# open http://localhost:8000/last/
```

The data comes from `presentation/assets`, produced by `presentation/export_cases.py`, which renders
each frame with the pinned simulator and keeps it only if its SHA-256 matches the frozen vol_20
trace. Episodes: vol_20, cap 25, three starts (LAST recovers a start that early stopping misses; a
start both learned controllers miss; a start the classical search wins).

Not included: manual navigation of the full lattice and in-browser policy inference. Replays are
of saved trajectories, not new simulator runs.
