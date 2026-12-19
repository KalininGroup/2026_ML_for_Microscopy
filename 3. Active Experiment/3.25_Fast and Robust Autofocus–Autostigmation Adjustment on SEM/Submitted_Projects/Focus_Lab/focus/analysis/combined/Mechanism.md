# Why correct stops survived the clean replay

The clean score ordering explains a key result. This is a conditional argument about the specific controller in combined.py and the replay data in rank_check.csv. It does not imply robustness to noise or independence from the benchmark.

Write e for the expert position. Let G be the multiscale score and W the weak-axis score. The controller does not know e. The evaluator can inspect the complete grids.

Assume that repeat requests produce identical scores at each position, G(e) is strictly larger than G at all other reachable positions, and the two focus positions two units away from e are available. These conditions held on all 40 cached grids, including the two-cell exterior used in the replay. The raw simulator spot checks test the feature pipeline on a subset.

Take any episode in which the old rule ends at e.

1. The combined rule uses exactly the same observations and moves until that point.
2. If the optional probe occurs, it moves at most two units along focus. The controller has already set aside the price of returning. The probe can only be kept when both W and G improve. By the strict maximum assumption G cannot improve. The controller therefore returns to e.
3. The final selector requires a strictly higher G to move again. No observation can meet this condition.

Under these assumptions the combined rule cannot spoil a correct stop. It may still use extra images, and the assumptions say nothing about how often it can repair incorrect stops. A random return control also has no eligible override at e. Zero spoils on these clean grids therefore tell us little about operation on new materials.

## Where the argument can break

The smallest G gap was only 0.332% relative to the runner-up on volume 10. For the selected pair, the runner-up tied or won in 5 of 32 Gaussian draws at σ = 8 gray levels and 3 of 32 illustrative Poisson draws. The same check showed no reversal for the other 39 pairs at these settings. These are repeated corruptions of fixed images, not new specimens or observed failure probabilities of the full controller.

In a noisy run, the current observation can differ from an earlier visit at exactly the same position. An earlier high value can be a noise outlier. A different specimen can also have its true expert setting below the maximum gradient energy, even with no noise at all.

## Transfer test

For the next independently acquired session, fix the controller weights, action mapping, cap, comparisons and random start list before revealing the operator targets. Keep the two individual fixes and late escape as comparators. Obtain specimen identifiers and acquisition metadata. Request independent repeated images near expert settings if the operator has them. Report every specimen separately, including wrong stops, exits and acquisitions. Additional static grids alone cannot establish settling time on an instrument.
