# PLAN (written 17 Dec 2026, before any estimator error was computed on the new twin)

Everything is simulation. Old programmes A, B, C1, C2 and seeds 7, 81/82, 21001-21010 are development data.

## Question
Can four temperature sensors (and a few re-visits of a reference feature) predict tip-sample drift during a
TRUE temperature hold, when the estimator does not know the instrument's parameters?

## Test worlds ("instruments")
Each world is the twin with every parameter redrawn: heat capacities, conductances and leaks (log-normal, sd 0.3),
effective lengths (x N(1,0.3) + N(0,0.3 mm)), cantilever bending, sensor positions, noise (0.01-0.04 K), constant sensor
offsets (sd 0.1 K), gain errors (sd 1%), room temperature swing (0-0.3 K, not given to the estimator), and in half
of the worlds an extra slow part that no estimator knows about.
Calibration on that instrument: drift tracked every 20 s with 0.5/0.5/0.3 nm noise. Then the sample is RE-MOUNTED:
contact conductances, lengths (5%) and sensor offsets change. Tests run only after that change.
Estimators get sensor readings, calibration data, and re-visits where stated. Never the true parameters or states.
The one exception to "unknown": the NOMINAL twin (default parameters) may be used as prior knowledge.

## Calibration sets (equal length per run)
P1 one power run (the old recipe) / P3 three power runs / V3 one power + two temperature runs.

## Test programmes per world: 4 temperature-controlled, 4 power-controlled; half are two-step (hold, change, hold).
Scans (512 s): early hold (starts when the plateau starts; PRIMARY), late hold (15 min later), heating, cooling.

## Arms
Sensors only: none / instant linear map / old two-lag (0.5-16 s pair grid, ridge .01, P1) / two-lag on V3 /
slow-lag bank (sensor values + slow lags of the mean reading) / Kalman filter on the nominal twin, with nominal
or with re-fitted drift weights.
With re-visits (start of scan + every 64 s, same noise as calibration): constant rate measured just before the scan
(common practice) / constant rate from first and last re-visit / interpolation of re-visits without sensors /
sensors + re-visits fused, live (causal) or after the scan.
Choice between bank and Kalman variants and all settings: on development worlds only.

## Metrics
Primary: 3D drift error, sqrt(mean(ex^2+ey^2+ez^2)) over scan pixels, relative to scan start, nm. Also X, Y, Z
separately and the height error of an ideal re-scan. Unit of analysis = world (programmes averaged first);
95% intervals by bootstrap over worlds; count improved / worsened over world x programme.

## Hypotheses and pass/fail (final test, temperature programmes, early-hold scans unless stated)
D1 (diagnosis, old simulator): the two-lag map fails on C1/C2 because it was fitted on one power run. Supported if
   adding one temperature run to training brings its C1 and C2 scan error below the instant map. Otherwise other causes.
H1 The chosen sensors-only estimator beats each of: none, instant (V3), old two-lag (P1), constant rate before the scan.
   Pass: interval of every paired difference excludes 0 in its favour and it improves >= 80% of cases against each.
H2 Varied training matters: chosen estimator on V3 beats the same on P3 (same amount of data). Pass: interval excludes 0.
H3 On power holds the chosen estimator is better than the old two-lag. Pass: interval excludes 0.
H4 Fusing sensors with re-visits beats interpolating re-visits alone, (a) live, (b) after the scan. Pass: each interval excludes 0.
H5 With the extra hidden slow part H1 still holds against "none"; the loss caused by the part is reported.
"Temperature holds solved, sensors only" may be claimed only if H1 passes AND the median remaining error is <= 10% of
the uncorrected error AND at most 5% of cases get worse than no correction. Otherwise: "reduced, not solved".

## Freeze
twin.py, worlds.py, estimators.py, final.py are hashed in FREEZE.txt. The final seed is taken from that hash, so final
worlds and programmes do not exist before the freeze. 40 worlds x 8 programmes, run once. No change after that.
Optional afterwards, labelled exploratory: 1-4 sensors and their positions.

### Amendment 1 (development stage, before the freeze; first development table already seen)
New arm "tracked before + bank": a reference feature is tracked every 64 s from switch-on until the scan starts, the
scan itself is not interrupted. The readings update the sensor map. Test H6: beats the sensors-only bank on
temperature early holds. Pass: interval excludes 0. Reason: after re-mounting, the old weights are a few % wrong.

### Amendment 2 (before the freeze)
Chosen on development worlds 1000/0-9, checked on 2000/0-13: main estimator = "bank V3" (the Kalman variants were worse),
settings in estimators.CFG. Development showed V3 and P3 nearly equal for the bank, so H2 is expected to fail; it is kept.
Live estimates read the sensor curve by linear interpolation between 1 s readings (up to 1 s of look-ahead, same for all arms).
