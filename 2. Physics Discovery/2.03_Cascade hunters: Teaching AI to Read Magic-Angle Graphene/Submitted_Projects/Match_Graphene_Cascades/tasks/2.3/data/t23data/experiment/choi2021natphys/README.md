# Choi et al. 2021 (Nat. Phys.): STM point spectra vs gate at 1.06 deg, 0.4 K

Panel: `fig4a.npz`. Keys: bias (mV, +-100), gate (V, -6..6), didv (lock-in Y output in pA, ~nS), current (nA), lockin_x (pA); maps are (n_bias, n_gate). Sample on WSe2 with a graphite gate.

- Paper: Y. Choi, H. Kim, C. Lewandowski, Y. Peng, A. Thomson, R. Polski, Y. Zhang, K. Watanabe, T. Taniguchi, J. Alicea and S. Nadj-Perge, Interaction-driven band flattening and correlated phases in twisted bilayer graphene, Nat. Phys. 17, 1375-1381 (2021) https://doi.org/10.1038/s41567-021-01359-0
- Data: Zenodo https://zenodo.org/record/5173159 (folder Fig4/Fig4a of data.zip)
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Cite the paper and the data source when you use or pass on these files.
- Changes: 601 raw Nanonis point-spectrum files of Fig. 4a assembled into one map (one column per file, gate from the 'Output 2 (V)' column); bias V -> mV, current A -> nA, lock-in A -> pA; axes sorted increasing; no other processing.

Units, setpoints, twist angle, temperature and the gate-to-filling calibration are in `meta.json`.
