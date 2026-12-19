# Reference theory: DMFT with CT-QMC (as provided by Lorenzo Crippa, Univ. Hamburg)

Files exactly as sent to us on 2026-12-06. `for_ai.pdf` is Lorenzo's own description of every set.
Solver: single-site DMFT with a continuous-time QMC impurity solver (CT-HYB); real-axis spectra by analytic continuation.
These are the accurate reference spectra; the IPT grid in `theory/ipt/` is the fast approximate theory.

| Folder | What | Strain | T | Phase | Grid |
|---|---|---|---|---|---|
| cascade_plot_1 | local A(ω, ν), 8-band model (Madrid group) | 0 | 5.8 K | symmetric | ν −3.97…3.97; `cascades_full.dat` + `w.dat`, `nu.dat`, `plot_it.py` |
| cascade_plot_2 | local A(ω, ν), THF model | 0 | 11.6 K | symmetric | ν −4…4 step 0.025; ω ±250 meV |
| cascade_plot_3 | local A(ω, ν), THF | 0.15 %, relaxed | 11.6 K | symmetric | ν −4…4 |
| cascade_plot_4 | A(ω, ν) at Γ (`_G`) and K (`_K`), THF | 0.15 %, relaxed | 11.6 K | symmetric | ν −4…4; ω ±300 meV |
| cascade_plot_5 | local A(ω, ν), THF | 0 | 5.8 K | ordered: K-IVC (ν = 0, ±2), K-IVC+VP (±1) | ν −2.55…0; mirror ν → −ν for ν > 0 |
| cascade_plot_6 | local A(ω, ν), THF | 0 | 46.4 K | symmetric | ν −3…4 |
| temperature_plot_1/2/3 | local A(ω, T) at ν = −2, −1.5, 0 | 0 | up to ~600 K | symmetric | ω ±250 meV |

File format, unless the folder README says otherwise: three columns, `occupation = ν + 12`, ω in meV, A.

Please cite: G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024), and for cascade_plot_1 the paper of the Madrid group
[reference to be confirmed with L. Crippa].
