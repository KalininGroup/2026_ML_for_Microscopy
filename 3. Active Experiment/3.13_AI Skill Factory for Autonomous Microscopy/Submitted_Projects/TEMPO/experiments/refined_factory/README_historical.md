# PARALLAX × MICRA

Use the five Python files in `skills/` for evaluation. The files are frozen and have no model dependency. Use only the EDMORE simulator. The corresponding source hashes are in `experiments/full-01/refined.json`. Read WRITEUP.md and trials.csv for measurements. The P2 and P3 archives in handoff are optional team transfer files.

## Local run on macOS

Use Python 3.13 and Git. From the extracted directory, run the following commands.

```bash
bash setup.sh
bash run.sh --first-seed 1 --seeds 3
python3.13 -m unittest test_full test_adaptive
```

The setup fetches the pinned challenge and EDMORE repos. The runner starts the local Python twin, copies the skills to a fresh experiment directory, runs the official grader and stops the twin. Results are in skills/result.json under the printed experiment directory. The unit tests replay the recorded function checks without contacting Claude. The development tests use seeds 1–60. Keep validation and final evaluation separate.

## Reproduce the factory

The project starts from team acquisition procedures. The adapter builders replace the numerical decisions. The model has no access to the simulator, files or key through the generated functions. The AST checker limits syntax and rejects imports and side effects. It is not a security sandbox. Run experiments in isolation and review the generated files.

- `python3.13 factory_full.py` runs the pre-registration development snapshot on the twin with no API calls.
- `python3.13 factory_full.py --generate --repair` starts fresh paid generation and runs a development comparison. Configure ANTHROPIC_API_KEY in a local .env file only. Keep the key and ledger outside handoffs. A new extraction starts a new local USD 30 ledger. Account limits are independent. The Claude model ID and request settings are in claude_model.py.
- The focus loop compares against the 17-frame team reference, stops after four proposals and requires a passing, faster planner. Four other numerical functions are checked against known cases with up to four drafts each. A failed task can receive two bounded parameter repairs. The repair parser fails closed if a fresh adapter uses an unfamiliar literal. The recorded human-guided registration step is separate.
- `python3.13 build_full.py` replays saved drafts. Then `python3.13 register_candidate.py` reconstructs the aligned version from the first recorded repair and alignment.txt. This rebuilds the reference. To reproduce the refined skills, run python3.13 -c "from refine import build,Path; build(Path('replayed'))" and compare replayed to skills. The recorded calibration uses development seeds 20, 4, 22 and 6. A fresh model run may differ.
- The exact prompts, responses, rejections, tokens and result JSON files are under experiments/adaptive-01 and experiments/full-01. The first autofocus draft exhausted its token allowance. Only aggregate numeric task feedback and model-written functions were used for the new repair messages. Validation results were excluded from model prompts. The first validation motivated an additional development sweep. Logs include checks that failed.

The historical repair history marks the second parameter attempt accepted because faster control tasks broke a tie in total passes. Particle detection still failed, so it was excluded from the frozen export. The current selection rule requires more passes on at least one task with no loss elsewhere. The release uses the separate registered version.
