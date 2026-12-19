**Internal design.** The pixel feature may rebuild the label. The reference was fitted to the same raw image, and a background-subtracted centroid is a cheaper version of that fit. The detector-centroid residual then approximates the error against the reference by construction. A 10% MAE gain would show that the centroid tracks the provider's fit and say nothing about which estimate is wrong. The within-field shuffle cannot expose this, since it destroys honest and mimicked signal alike.

Correction: score the centroid vector as an estimator on the same linked pool, and add the residual norm alone as a comparator.

Rule: if the centroid's median error against the fit is below the filtered detector's in four of five compositions, report "refit locally" and claim no risk prediction from Sm-BFO. Otherwise keep Codex's gates, labelled as same-image agreement.

**Stack design.** Bulk SrTiO3 is centrosymmetric, so the reference displacement should sit near zero in every cell. The error nearly equals the measured vector length, which both frozen arms already hold as "vector size". A bare |v| rule would likely beat both arms, whose gap would reflect how each tree used |v| on Sm-BFO, where the fitted vector can reach tens of pm. Coverage changes meaning too: Sm-BFO errors are two estimators disagreeing on one image, stack errors mostly single-frame noise.

Correction: freeze |v| alone as a baseline, and gate on reference displacement before scoring any detector output.

Rule: if the 90th percentile of reference displacement norm in average A is under 10 pm, declare a null-displacement specimen, report risk transfer descriptively and claim nothing positive. Raw against filtered yield becomes the usable result. Above 10 pm, run the transfer test and require the pixel arm to beat |v|.

**Checked.** Only the text in this request; no files opened, nothing run. Unverified: the provider's fitting method, zone axis, bulk cubic structure of this specimen, dose per frame.