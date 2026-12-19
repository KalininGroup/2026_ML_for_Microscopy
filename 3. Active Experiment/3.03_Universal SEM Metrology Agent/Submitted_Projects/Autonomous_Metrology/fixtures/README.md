# Fixtures

Owner: Chloe Kirk (fixtures + ground truth, offline: no API key needed)

## Chloe's task
Locate and measure can only be benchmarked on recorded data if we know where the target is and what the true
value is. Ground truth is the job here:
1. `uv run python scripts/fetch_fixtures.py` (or start with `fixtures/mini/`)
2. For each specimen + challenge: `uv run python scripts/label.py fixtures/<specimen>/<seed> <challenge-id>`,
   then click the target (see `challenges.py` for what each target is). That writes `labels.json`.
3. Add a true value where you can measure it carefully: `--value <SI>` plus `--note` saying how you measured it.
   Get a second person to label the same target and compare.
4. Check the simulated microscope against the recordings (do the synthetic scenes look like real ones?) and
   write down the differences for Brendan.
Metric: number of labelled (specimen, seed, challenge) cases and agreement between two labellers.
Papers/notes:


Recorded sandbox sessions for offline work. Format: `src/microscopy/instrument/fixtures.py` docstring.

| Where | What | In git? |
|---|---|---|
| `fixtures/<specimen>/<seed>/` | full recordings, ~60 MB per seed (46 frames + 2 stitched layers) | no: GitHub release `fixtures` |
| `fixtures/mini/<specimen>/1/` | layers binned 4x, no frames (tests + CI) | yes |

```bash
uv run python scripts/fetch_fixtures.py                    # download the team's recordings (needs `gh auth login`)
uv run python scripts/record.py --specimens asic --seeds 2 # record more (uses YOUR sandbox, ~2 min per seed)
uv run python scripts/pack_fixtures.py --upload            # share: zip + upload to the release, rebuild mini/
uv run python scripts/label.py fixtures/asic/2 um-asic-pad # click the target: writes labels.json (locate truth)
```

Seeds with `seed % 5 == 0` are holdout seeds: record them, but don't tune on them.

```python
from microscopy.instrument.fake import FakeInstrument
inst = FakeInstrument.from_fixture("fixtures/asic/1")   # recorded tiles, recorded truth, exact frame replay
inst = FakeInstrument.for_challenge("um-asic-pad", seed=3)  # synthetic scene, exact locate/measure truth
```
