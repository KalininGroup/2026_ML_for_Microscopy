# Check the pretrained RL policy with the official simulator

**Diagnostic failure case.** With margin two, clipping and stopping on a fully blocked action lost 183 previously correct stops (555/640 to 372/640). The adapter also removes access to synthetic exterior images. This experiment cannot isolate those two effects. Do not use this stopping rule as an operational recommendation.

The original guard source is preserved in `guard_original.py.txt` under its original lock. The verifier checks the entire archived file and compares the movement code with the current module. The later invalid-score check applies to scalar search only. The RL adapter calls Bounds.

This diagnostic uses the bundled [SEM-FASTGym source](../benchmark/screen/evidence/upstream/README.md) at the project's recorded revision and the all-40 ONNX deployment bundle. [Data and attribution](https://doi.org/10.5281/zenodo.25042491). The actor has seen all 40 volumes. A difference between policies on these starts cannot establish transfer to new materials.

| Setting | Standard-protocol diagnostic | Equal-tuning study |
|---|---|---|
| Simulator | Upstream evaluate_controller, simulator mode | Recorded 4 × 4 × 4 windows |
| Cap | 50 including reset | 25 including reset |
| Starts | 16 seeded starts from each of 40 regions | All 64 local starts × 64 target placements per region |
| Boundary | Margin 2, margin 0 and clamp, kept separate | Known, fixed and enforced by each policy |
| Policies | Deployment actor, actor with clipping and a unit-step gradient comparator | Date-trained ExtraTrees correction, search and controls |
| Weighting | Equal starts per volume, then equal volumes | Equal volumes within each date, then equal dates |
| Meaning of a hit | STOP at the expert setting | Explicit stop at the expert setting, including a budget guard |

The upstream simulator counts reset as acquisition one. An explicit stop costs no acquisition. A move past the budget truncates. Margin 2 permits synthetic exterior frames until a request leaves the expanded cube. Margin 0 ends an episode on the first unsupported move. Clamp mode accepts the request and limits the position to the recorded box, even when the new setting equals the previous one.

The optional guard intercepts a proposed move **before** the simulator. It clips to the recorded box and stops if the move is completely blocked. When the actor attempts a move outside the budget, the simulator may instead truncate the run. The guard has access to relative limits that expose geometry. This adapter does not retrain the actor. A blocked stop can prevent an exit and still be wrong. The gradient arm is a fixed classical baseline, not the tuned search from the 25-request experiment.

## Replay the existing actions

From the repository root, run `python -I -B bridge/check_bridge.py`. The checker reads the saved action IDs, limits, initial positions and movement records. It rebuilds the seeded sample, per-trajectory accounting and paired outcomes. No model or raw dataset is needed.

## Regenerate a separate run

Install `research-requirements.txt` in a dedicated Python 3.12 environment. Set SEM_DATA to the unpacked V1.0 folder. Use a new destination. Keep the saved diagnostic intact.

```sh
python -I -B bridge/run_bridge.py bridge_repeat
python -I -B bridge/check_bridge.py bridge_repeat --write
```

The [plan](Protocol.md) was saved before the run. The lock records its hash along with source and model hashes. Compressed records are grouped by volume, with each start, decision trace, proposed action, executed action, measured deltas, intervention flags and final outcome. The actuator coordinates are integer simulation indices. No microscope was operated.
