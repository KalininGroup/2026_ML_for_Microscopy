# LAST Digital Twin

A static, dependency-free Digital Twin of the SEM for the vol_20 lattice. It runs live at [henrylatt.com/projects/last/twin](https://henrylatt.com/projects/last/twin/). The controllers run in the browser:

- **Manual:** you set focus and the two stigmators, pay for each scan and decide when to STOP.
- **Auto:** one controller runs from any recorded start.
- **Compare:** two controllers, or your own run against one, advance side by side by paid scans.

The expert setting and the verdict appear only when every episode on screen has ended.

`engine.js` ports the simulator's scan accounting and the five public controllers from `src/last`:
- Classical: quadratic line search on Tenengrad with cached scores.
- Classical + Reserve.
- Learned.
- Learned + Reserve.
- LAST.

The learned policy is the frozen `model-plain.pkl`, exported tree by tree.

`parity.mjs` replays every frozen vol_20 trace for these controllers at caps 25 and 50 and requires an exact match of outcomes, charges, distances, final settings and every logged event, including frame hashes. All 7,290 episodes match. Perturbing the model normalization or the sharpness values makes the check fail.

Build (replay environment for the export, Node for parity):

```powershell
$env:PYTHONPATH = "src"
python -B presentation/workstation/export_workstation.py PREPARED_DATA_DIR EXPORT_DIR
node presentation/workstation/parity.mjs EXPORT_DIR src/last/assets/vol_20-traces.jsonl.gz
python presentation/workstation/build.py EXPORT_DIR SITE_DIR/last
python -m http.server 8000 --directory SITE_DIR   # open http://localhost:8000/last/
```

The export renders all 2,197 settings (recorded grid plus the two-step rendered margin). It keeps a frame only when its SHA-256 matches the packaged feature table. The export is about 14 MB, of which the frames are about 11.5 MB and load only when acquired. The data is not committed, because generating it needs the SEM-FASTGym v1.0 dataset.

Manual mode follows the same accounting as the controllers:
- Every scan costs one, including a repeat at the current setting.
- Moving beyond the margin ends the episode without a frame.
- Scanning at the cap ends it as truncated.
