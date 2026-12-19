# SEM-FASTGym checks for Challenge 3.25

16 December 2026. Private working notes. These checks use fixed actions on vol_01. They do not measure controller accuracy.

## A fair comparison

Run the head-to-head comparison in one raw-image environment. Start the budget at one for the initial frame. Count a new request for every accepted movement or repeat. Count an exit attempt as a request but never treat its returned image as new evidence. STOP does not spend a request. At the cap a controller can still choose STOP. An extra move ends the trial at the last acquired position. Keep the four outcomes separate. Only a deliberate stop exactly at the expert setting counts as success.

For manuscript reproduction retain the original training evaluator and its native outputs. Report it separately. The two environments can agree on success and disagree on cost or final distance.

| Fixed sequence | Raw simulator | Training environment |
|---|---|---|
| One focus step, then one stigmator step, then STOP | 3 requests including reset | 3 actions including STOP |
| Same net change as one joint move | 2 requests, identical endpoint pixels on this fixture | No joint action in the 13-action interface |
| Start at the edge, move two steps outward, then one more | 3 requests. The exit returns the previous frame | 2 actions. Same exit |
| Attempt another move after the last allowed acquisition | Timeout at the last observed position | Timeout after applying the last action. The final position differs by one step on this fixture |

The training environment used a constant exterior feature table for the counter test only. The raw simulator used its own exterior synthesis. The test says nothing about agreement of exterior features. The official raw image and training interfaces use different coordinate units. Use per-volume step sizes to convert lattice indices into DAC offsets.

## Replay the checks

Set KG_UP to a clean upstream checkout at 95d5048c8623050ba747a8a16940952c23c87350. Set SEM_DATA to the extracted folder containing volumes.csv. Use Python with the benchmark dependencies. Run these commands from this folder.

    python -I -B preflight.py
    python -I -B verify_starts.py

The first command checks the official splits and input inventory, verifies the transition fixtures at caps 25 and 50 and writes starts.csv and preflight.json. It refuses to overwrite different results. The second checks each lattice point against the training evaluator and the filename selected by the upstream loader. Neither command trains or scores a controller.

Keep starts.csv on the evaluator side. Never expose its columns to the controller, including the hashed case ID. The same applies to the Gym reward and metadata. Policy inputs must come from requested images, prior relative actions and the remaining budget. Use a fresh policy state for each start. The earlier experiments already used these volumes, so the resulting comparison is a reanalysis.

