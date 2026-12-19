# Abstracts

**50 words.** PhysSTEM-Recon reconstructs full 3D periodic crystals from one simulated STEM image and a reduced formula. Physics-guided crystallographic candidates are refined by a learned thickness model and ranked by LightGBM over 55 physical features. On the official test (local, unauthorised single run), 45.5 % of structures reach Cartesian RMSD < 0.1 Å.

**100 words.** A single STEM projection does not determine atomic heights. In the official simulator, intensity is independent of z. PhysSTEM-Recon therefore combines what the image determines — lattice, columns, element weights — with crystallographic structure: Wyckoff templates from Training data, stoichiometry, and distance and coordination physics. A learned ExtraTrees prior sets thickness and vacuum, and a LightGBM LambdaRank model picks among the ten best physical candidates. On internal Validation this cut mean Cartesian error by 57.3 % relative to the physics ranking. On the official test (single local run, not formally authorised), 160/352 structures fall below 0.1 Å; most residual errors are out-of-plane.

**150 words.** Use the 100-word version and add: "A post-test analysis of the 31 worst cases found that 26 failures arise in candidate generation rather than ranking, and 14 are empirically projection-degenerate under the simulator, which motivates depth-sensitive imaging or additional priors."
