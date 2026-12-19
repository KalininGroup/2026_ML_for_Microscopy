# FROZEN before lockbox evaluation

Frozen at 2026-12-14T22:02:33 (workspace clock, UTC)

*Note added 2026-12-16: the workspace clock was set to Arizona time (UTC−7), so the label above is wrong. The freeze time is 2026-12-14T22:02:33 Arizona time, which is 2026-12-15T05:02:33 UTC. Nothing else in this file was changed.*

Lockbox = all Helios G4 PFIB CXe BSE acquisitions (33 units). Not read or computed on before this point.
Lockbox units of specimen s are scored with the model fitted on development units of the other two specimens.

## Code fingerprints (sha256)
- `multi.py`: c71fa7d67e035f676c44a0f1b1daef310aed75745dc5284b6793c239dc744ccb
- `final_policy.py`: 85bc5886efc7a8a9192bf8b5e7beeb7af5978419ef4a750d7044fc13759e78c5
- `policy_v.py`: aa15a678ccf6fb5ce1ff082f3684b513267b85e5cf45b2583e20bf9ff6e546d7
- `policy_v2.py`: ce88509701a8f9a5ac42abcd8305e5ec40f8495e035ce29593e40f4b62f8652a

## Fitted models per held-out specimen (from development data)
```
{
 "AsCast": {
  "kl": "G1.0",
  "kd": "ds_0.6_1.0",
  "tau_up": 16.3604736328125,
  "tau_ab": 0.39028658143344674,
  "prior_mae": {
   "5000": 16.571712493896484,
   "10000": 4.423119805075905,
   "20000": 2.132238041270863
  }
 },
 "Q980_0h_WC": {
  "kl": "G0.45",
  "kd": "ds_0.6_1.0",
  "tau_up": 32.09257125854492,
  "tau_ab": 0.37311288924523817,
  "prior_mae": {
   "5000": 16.607374350229897,
   "10000": 5.596922744404186,
   "20000": 4.330216032085997
  }
 },
 "Q980_9h_AC": {
  "kl": "G0.45",
  "kd": "ds_0.6_1.0",
  "tau_up": 8.542442321777344,
  "tau_ab": 0.38587432648236636,
  "prior_mae": {
   "5000": 21.88849449157715,
   "10000": 7.238614559173584,
   "20000": 3.264532667217833
  }
 }
}
```

## Policies scored on the lockbox (all at once, no changes afterwards)
1. always low dwell (cheap image)
2. always high dwell (dark-and-smooth)
3. dwell-only policy (upgrade by bracket width, abstain by spread)
4. prior + evidence policy (adds re-acquisition at 20 kV)
5. always re-acquire at 20 kV