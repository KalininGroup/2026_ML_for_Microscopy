# Hu et al. 2025: optical compressibility proxy (2s exciton sensing) vs filling at 1.09 deg

Panel: `fig1c.npz` with photon_energy_eV, gate (V), nu, dR_over_R0 (n_energy, n_gate). The sawtooth of the WSe2 2s exciton line vs nu (around 1.75-1.79 eV) tracks the TBG compressibility. Not dI/dV.

- Paper: Q. Hu, S. Liang, X. Li, H. Shi, X. Dai and Y. Xu, Link between cascade phenomenon and correlated Chern insulators in magic-angle twisted bilayer graphene, Nat. Commun. 16, 9516 (2025) https://doi.org/10.1038/s41467-025-64520-w
- Data: Zenodo https://doi.org/10.5281/zenodo.17066806 (file 1c.dat)
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Cite the paper and the data source when you use or pass on these files.
- Changes: text matrix (row 1 = V_g, column 1 = photon energy) converted to npz; energy axis sorted increasing (stored descending); filling nu added from the authors' plotting-script formula; no other processing.

Units, setpoints, twist angle, temperature and the gate-to-filling calibration are in `meta.json`.
