# Wong et al. 2020: cascade of transitions, STM dI/dV(V_b, V_g)

Panels: `fig1c_low_res.npz`, `fig1c_high_res.npz` (AA site, 1.06 deg, ~6 K; the main cascade map) and `fig3a.npz`, `fig3b.npz` (AB site, 1.05 deg, 0 T / 9 T). Keys: bias (mV), gate (V), didv (nS), current (nA, Fig. 1 only); maps are (n_bias, n_gate).

- Paper: D. Wong, K. P. Nuckolls, M. Oh, B. Lian, Y. Xie, S. Jeon, K. Watanabe, T. Taniguchi, B. A. Bernevig and A. Yazdani, Cascade of electronic transitions in magic-angle twisted bilayer graphene, Nature 582, 198-202 (2020) https://doi.org/10.1038/s41586-020-2339-0
- Data: Zenodo https://doi.org/10.5281/zenodo.3653524
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Cite the paper and the data source when you use or pass on these files.
- Changes: plain-text matrices converted to npz; bias V -> mV, current A -> nA; bias and gate axes sorted increasing (source gate axes are stored descending for fig_1 low_res and fig_3); no other processing. Only Fig. 1c (low/high res) and Fig. 3a,b were converted.

Units, setpoints, twist angle, temperature and the gate-to-filling calibration are in `meta.json`.
