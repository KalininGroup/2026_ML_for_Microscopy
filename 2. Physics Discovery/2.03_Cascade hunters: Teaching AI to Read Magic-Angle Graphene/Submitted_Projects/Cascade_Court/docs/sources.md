# Sources and the claims they support

Every outside source the page, README and write-up rely on, with the claim it backs, so each can be re-checked (for example with a
source-checking MCP server). Results computed in this repository are not listed: they come from the code and the files in `results/`.

| Source | Used for |
|---|---|
| Wong et al., Nature 582, 198 (2020) | Real STS cascade maps (Fig. 1c, low- and high-resolution files) and the published twist angle compared after the blind fit |
| Oh et al., Nature 600, 240 (2021) | Real STS cascade map (Fig. 1c) and its published twist angle (1.13°, outside the theory grid) |
| Y. Choi et al., Nat. Phys. 17, 1375 (2021), doi:10.1038/s41567-021-01359-0 | Real AB-site STS map (Fig. 4a) and its published twist angle |
| G. Rai, L. Crippa et al., Phys. Rev. X 14, 031045 (2024) | The IPT theory grid of cascades (the model behind the 86 grid points) |
| D. Călugăru et al., arXiv:2303.03429 | Theory background of the cascade model |
| L. Crippa et al., Phys. Rev. B 113, L241112 (2026), doi:10.1103/x2mz-hm8y; arXiv:2509.19436 | CT-QMC references with and without 0.15 % heterostrain; the filling-independent ±10 meV strain peak; IPT vs CT-QMC differences |
| Y. Xie et al., Nature 572, 101 (2019) | Tip-induced gating and bias offsets of several meV in STM, which set the wider nuisance ranges for real maps |
| N. P. Kazmierczak et al., Nat. Mater. 20, 956 (2021), doi:10.1038/s41563-021-00973-w | 4D-STEM Bragg interferometry maps local twist angle and heterostrain in twisted bilayer graphene ("One twist, three views") |
| Cascade Hunters starter kit, github.com/omniscale-ai/cascade-hunters (MIT) | Forward model (broadening kernels, gate map, tip shift, noise), pseudo-experiment recipe, scorer, dataset loaders |

Standard results used without a citation: the moiré period λ = a / (2 sin(θ/2)) with a = 0.246 nm; the first-order graphene
reflection 1/d = 2 / (√3 a); thermal broadening of dI/dV of about 3.5 k<sub>B</sub>T (full width at half maximum of −df/dE); and the
full width at half maximum √3 V<sub>peak</sub> of the lock-in kernel the organisers use, (2 / πV²) √(V² − x²).
