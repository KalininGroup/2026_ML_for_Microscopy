# F12_training800_OOF_ranking

Learned ranking on 800 Training images under strict out-of-fold evaluation (formula folds). This is a separate experiment from the internal Validation 473 set. Grey: physics rank 1 (B3). Blue: an independently retrained replica of the LightGBM 2209 recipe (R_SM), scored out of fold; the frozen booster is in-sample on these images and is not shown.
- (left) RMSD histogram of registered structures;
- (centre) cumulative fraction over all 800 (unregistered structures never reach the curve);
- (right) median and IQR.

Mean RMSD over registered structures: 0.450 → 0.161 Å (772 vs 773 registered). Strict hits: 305 → 359 of 800. Unregistered: 28 → 27.

**Source data:** `machine_learning/source_data/additional_training800_*.csv`; script `machine_learning/scripts/ml_figure.py`.
