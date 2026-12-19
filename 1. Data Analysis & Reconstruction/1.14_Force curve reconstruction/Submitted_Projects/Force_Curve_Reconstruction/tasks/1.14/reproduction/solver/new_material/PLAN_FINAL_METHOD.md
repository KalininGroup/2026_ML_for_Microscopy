# Extra test after the final result: the FINAL method on the new-material test

Written on 17 Dec 2026 before the script `final_method_test.py` was run. Label everywhere: **extra test, after the final result**.

Why: the "new material" test (stress.py, results/new_material.json) used only the simpler learned version (one Gaussian, even points). The judge asked for the final method (a/a.py, 8-part mixture, chosen points) on the same test.

What stays the same as stress.py: Forward scan, **development rows 0-69 only** (7,000 curves; rows 70-99 are never loaded), two materials from the 2-means split of the curve shapes (cluster 0 = the less sticky one, cluster 1 = the sticky one, built exactly as in stress.py), 5 tests of 14 neighbouring rows (no gap), 15 of 150 points, the scorer common/score114.py (median curve error in % of each curve's range, also peak and adhesion), straight lines on the same test curves as the baseline.

What is tested: train on cluster-0 curves of the training rows only, test on cluster-1 curves of the test rows, with **0, 50 and 200 full curves of cluster 1** added to the training set (taken from the training rows only, random draw). The final method = `a.positions(15, train)` (points chosen on the training curves) and `a.fit_predict(train, kept, idx)`. Three random draws of the extra curves (seeds 0, 1, 2); the 0-curve case has no draw. Reported: median over all test curves per draw, and the mean of the three draws.

Reading rule (set now): "better than straight lines" means median curve error below the straight-line value for the same condition. No limit is changed, no verdict is changed by this test. Whatever comes out is reported, also if the final method loses at 0 curves (the earlier simpler version lost: 4.02 straight lines, 10.79 learned).

Not done: no locked row (75-99) is read, `final/check.py` is not run, a/a.py and a/a1.py are not touched. The test is on one map (same sample, probe and scan), the two materials are a split of that map, so it says nothing about another sample or instrument.

Budget: under 40 minutes of run time, nice 15, 2 threads. If the first fold alone would take more than 8 minutes the test is stopped and left under "next".
