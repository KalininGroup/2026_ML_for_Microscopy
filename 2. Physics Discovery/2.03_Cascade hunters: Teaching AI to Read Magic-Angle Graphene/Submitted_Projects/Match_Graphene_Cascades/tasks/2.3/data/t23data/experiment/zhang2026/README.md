# Zhang et al. 2026: planar tunnelling dI/dV(V_b, V_g) and inverse compressibility dmu/dn(n, T)

Panels: `fig1b.npz` (bias mV, gate V, didv arb. units, nu_2d = n/n0 per pixel; 0.3 K), `fig2b_dmu_dn.npz` (nu, T_K, dmu_dn in 1e-12 meV cm^2) and `fig2c_mu.npz` (nu, T_K, mu_meV). Planar tunnelling through hBN with a graphite probe, not STM; whole-sample average.

- Paper: Z. Zhang, S. Wu, D. Calugaru, H. Hu, T. Taniguchi, K. Watanabe, B. A. Bernevig and E. Y. Andrei, Entropy plateaus, combinatorial degeneracy, local moments, and heavy-fermion mass renormalization in magic-angle graphene, Nat. Commun. 17, 9785 (2026) https://doi.org/10.1038/s41467-026-76179-y
- Data: Source Data of the article (MOESM3.xlsx, MOESM4.xlsx)
- Licence: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Cite the paper and the data source when you use or pass on these files.
- Changes: Source Data xlsx sheets converted to npz; Fig1b triplets rearranged onto their complete (V_b, V_g) grid with n/n0 from sheet Fig1e attached per pixel; dmu/dn triplets reshaped to (T, n/n0); mu columns transposed and labelled with the Fig. 2c legend temperatures; axes sorted increasing; no other processing.

Units, setpoints, twist angle, temperature and the gate-to-filling calibration are in `meta.json`.
