# 2-minute narration (~290 words)

[0:00–0:12] Hi, we are team 待补充. This is PhysSTEM-Recon, our solution to Task 2.8: reconstructing a full 3D crystal from a single STEM image and its chemical formula.

[0:12–0:30] The image shows atomic columns seen from above. It tells us the lattice and roughly which elements sit in each column, but not how high each atom is. In the official simulator we checked this directly: moving atoms up or down changes the image by exactly zero.

[0:30–0:55] So we combine what the image does determine with crystallography. First, our physics stage detects the lattice and the columns, assigns elements under the formula, and builds candidate crystals from Wyckoff templates learned from the training data. Every candidate is a valid periodic crystal by construction. A thickness model then sets heights and vacuum.

[0:55–1:15] Finally, a LightGBM ranking model looks at the ten best candidates through 55 physical features — image fit, forward simulation, layer chemistry — and picks one. On our internal validation set this cut the mean error by 57 percent compared with the physics ranking alone.

[1:15–1:40] On the official test set, which we scored once, locally, and without formal authorisation from the organisers, 45 percent of the structures — 160 of 352 — are within 0.1 ångström. Most remaining error is out of plane: about four times larger than in plane, exactly where the image carries no information.

[1:40–2:00] Our failure analysis shows that most hard cases fail at candidate generation, and many are indistinguishable in projection. That points to the next step: depth-sensitive signals and richer structural priors. Code, frozen model and full documentation are on our GitHub. Thank you!
