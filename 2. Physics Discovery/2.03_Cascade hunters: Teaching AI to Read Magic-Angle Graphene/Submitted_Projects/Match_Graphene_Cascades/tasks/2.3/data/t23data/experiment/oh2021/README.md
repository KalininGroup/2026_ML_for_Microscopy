# Oh et al. 2021: STM dI/dV(V_s, V_g) on an AA site at 1.13 deg, 0.2-0.25 K

Panels: `fig1c.npz` (cascade map, V_g -50..60 V, V_s +-40 mV) and `fig1d.npz` (high resolution near nu = -2..-3). Keys: bias (mV), gate (V), didv (arbitrary units as stored); maps are (n_bias, n_gate).

- Paper: M. Oh, K. P. Nuckolls, D. Wong, R. L. Lee, X. Liu, K. Watanabe, T. Taniguchi and A. Yazdani, Evidence for unconventional superconductivity in twisted bilayer graphene, Nature 600, 240-245 (2021) https://doi.org/10.1038/s41586-021-04121-x
- Data: Zenodo https://doi.org/10.5281/zenodo.5722484
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Cite the paper and the data source when you use or pass on these files.
- Changes: (V_s, V_g, dI/dV) triplet lists rearranged onto their complete regular grid (every grid point present once, no interpolation); V_s V -> mV; axes sorted increasing; no other processing. Only Fig. 1c and 1d converted (superconducting-gap fits skipped).

Units, setpoints, twist angle, temperature and the gate-to-filling calibration are in `meta.json`.
