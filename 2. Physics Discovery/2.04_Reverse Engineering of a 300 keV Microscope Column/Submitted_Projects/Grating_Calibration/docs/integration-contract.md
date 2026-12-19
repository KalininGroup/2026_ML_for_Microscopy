# Frozen integration contract

Exact legacy sources are unchanged in baseline/. Fitting additions are isolated in source/joint_fit_candidate.py.

The original 40 captures comprise 27 signed image-deflector frames and 13 grating frames: 28 fitting frames, 12 heldout. Augmentation adds 28 upstream known-tilt frames: two projection settings, two repeats, zero, ±x, ±y, ±x/2. Twenty zero/full-axis frames support fitting; eight half-axis frames are heldout. Both compared JSONs report all 68 captures. This is an information ablation at equal collection cost; standalone baseline needs 40.

L1 upstream elements are nominal by rule. Fixed commands were derived from our own public nominal model to approximate 5 mrad specimen tilt with negligible translation. No actual unknown-instance chief ray or transfer coefficient B is read. Camera centroids measure the response. Predictions use an own-model chief-ray surrogate with a frozen 2 micrometre component noise/model-error floor, enlarged by the measured even response.

Protocol and numerical-source hashes were frozen before reserved practice 29/31 measurements. Both outputs must be frozen before aggregate-only official evaluation. No retuning or private-leaderboard selection. Keep baseline default absent confirmed benefit.

The schema requires 18 [value, one-sigma] pairs, 18 canonical verdicts and total captures. Documented info() metadata is allowed; truth and private/unlisted methods are blocked. Actual contest endpoint/authentication remain unverified.
