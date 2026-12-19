## PPO through our adapter vs the repository's own evaluation (64-start sample, seed 0)

- runs: 2560; adapter success 80.2%; repository's rule on the same starts 78.6%
- runs the repository ends with a STOP action: 2291, of which identical outcome and image count in the adapter: 2291
- runs the repository truncates at its step cap: 248, of which the adapter counts as success: 43
- runs that leave the lattice: 21; same outcome in the adapter: 21; adapter image count minus the repository's raw step count: [1] (the +1 is already added by pdafas.exhaustive)
- every start point, all seeds: runs truncated at the repository's cap of 50 moves (counted as 50 images): 8.9%
- every start point, repository's rule: 77.1%; counting runs truncated on the optimum as well: 78.8%

## Images per run on failed runs (64-start sample)

- ours: 16.1 (544 runs); retrained PPO (adapter): 32.8 (506 runs)

## Mean images by starting distance

- every start, one step away (240 runs): ours 13.45, retrained PPO 19.71 (mean of seeds [0, 1, 2])
- every start, ten or more steps away (2872 runs): ours 16.64, retrained PPO 28.92 (mean of seeds [0, 1, 2])
- 64-start sample, authors' bundle, one step away: 15.0 images (21 runs, minimum 5)

## Runs that end within one lattice step of the label (runs that leave the lattice excluded)

- 64-start sample: ours 86.2%, retrained PPO (adapter) 89.3%
- every start: ours 84.0%, retrained PPO (repository's evaluation, mean of seeds [0, 1, 2]) 88.1%

## Success by whether both focus probes are recorded images (64-start sample)

- ours: both probes recorded 79.3% (1270 starts); one probe synthesized 78.2% (1290 starts)
- mid-band hill climb (uses no probes): both probes recorded 71.0% (1270 starts); one probe synthesized 60.5% (1290 starts)
- retrained PPO (uses no probes): both probes recorded 80.9% (1270 starts); one probe synthesized 79.6% (1290 starts)

## Every start: by probe type, and where both methods succeed (PPO = mean of seeds [0, 1, 2])

- both probes recorded (13730 starts): ours 77.4% in 15.8 images; retrained PPO 77.5% in 22.1 images
- one probe synthesized (11616 starts): ours 76.3% in 15.9 images; retrained PPO 74.5% in 24.1 images
- mid-band hill climb (uses no probes): both probes recorded 69.3%; one probe synthesized 59.2%
- runs where both succeed (mean over seeds: 16264 runs): ours 15.6 images, PPO 19.5 (-20%)
- images on failed runs: ours 16.6, PPO 32.6

## Per volume, every start (PPO = mean of seeds [0, 1, 2])

- below 60%: ours 9 (vol_10, vol_12, vol_13, vol_14, vol_16, vol_21, vol_22, vol_25, vol_35); PPO 9 (vol_07, vol_10, vol_13, vol_14, vol_21, vol_24, vol_28, vol_35, vol_37); shared 5 (vol_10, vol_13, vol_14, vol_21, vol_35)
- PPO on the volumes named in the README: vol_10 0.0%, vol_12 92.4%, vol_13 47.1%, vol_25 98.7%, vol_35 42.2%
- ours on the same volumes: vol_10 0.0%, vol_12 20.1%, vol_13 10.2%, vol_25 0.0%, vol_35 0.0%

## Label vs the maximum of the band selected for the volume's fold (held-out volumes)

- label is the maximum in 36 of 40 volumes; not in: vol_10 (bands [3,6), maximum at (0, 0, 1), +0.0044); vol_12 (bands [4,6), maximum at (-1, 2, 1), +0.0219); vol_25 (bands [4,6), maximum at (0, 0, -1), +0.0263); vol_35 (bands [3,6), maximum at (0, -1, 0), +0.0176)
- bands 3-5, label minus the best other setting (natural-log units): negative in 2 volumes (-0.0176, -0.0044); among the other 38: smallest 0.0002, below 0.03 in 4, median 0.194

## Response of each radial band to the settings of one volume (max minus min of mean log power; median over volumes)

- bands 0 to 7: 1.33, 2.06, 3.00, 3.40, 3.03, 2.20, 1.33, 0.62

## Lattice step over the step of the authors' magnification law (larger of focus and stigmator)

- vol_13 6.96, vol_12 6.96, vol_11 2.32, vol_09 2.05 ... (33 volumes with a recorded magnification)

## Jump classifiers on held-out volumes (every recorded setting with both probes available)

- fold 0 (4288 settings): exact focus/stigX/stigY 72.8% / 40.5% / 43.9%; focus within one step 96.9%; all three exact 14.2%
- fold 1 (5060 settings): exact focus/stigX/stigY 76.8% / 40.3% / 40.2%; focus within one step 97.2%; all three exact 12.9%
- fold 2 (5060 settings): exact focus/stigX/stigY 69.3% / 44.4% / 46.6%; focus within one step 92.5%; all three exact 14.6%
- fold 3 (5662 settings): exact focus/stigX/stigY 66.5% / 38.1% / 35.9%; focus within one step 93.7%; all three exact 12.2%
- fold 4 (5276 settings): exact focus/stigX/stigY 66.5% / 43.1% / 43.1%; focus within one step 89.1%; all three exact 18.9%
- ranges over folds: focus within one step 89.1-97.2%; stigX exact 38.1-44.4%; stigY exact 35.9-46.6%; all three exact 12.2-18.9%

Pooled over folds, exact focus / stigX / stigY:

- settings with both probes recorded (13730): 68.4% / 42.5% / 42.5%; with one probe synthesized (11616): 72.3% / 39.8% / 40.9%
- all features: 70.2% / 41.3% / 41.7%
- direction-dependence removed from the two probe ratios: 46.4% / 28.5% / 30.2%
- direction-dependence removed from the current spectrum's shape: 66.6% / 34.6% / 33.7%
- removed from both: 45.4% / 14.4% / 15.0%
- always guessing the most frequent class: 11.5% / 11.5% / 11.5%

## Jump, then the authors' PPO bundle (fold 0)

- jump then PPO: 93.8% in 20.5 images; PPO alone: 94.1% in 20.7 images; 256 runs, [32] starts per volume

