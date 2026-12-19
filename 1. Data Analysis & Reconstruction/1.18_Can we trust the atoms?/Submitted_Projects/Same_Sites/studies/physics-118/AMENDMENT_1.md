# Amendment 1 · thermal amplitudes and pilot record

16 December 2026, 14:01 CET · Written before any Ti-only or O-only thermal scene exists

This amends [the pre-registration](PREREGISTRATION_118_PHYSICS.md), whose 12:59 hash record stays as it is. At this point the static set is complete. The thermal renders on disk are the null scene and part of the whole-column control, all at provisional amplitudes.

## Amplitudes

Rohit supplied both papers. Their room-temperature harmonic displacement parameters, in Å²:

| Source | Sr | Ti | O along Ti–O | O across |
|---|---:|---:|---:|---:|
| Jauch & Reehuis 2005, Table 2 | 0.00577 | 0.00395 | 0.00334 | 0.00932 |
| Abramov et al. 1995, Table 2, model I, 296 K | 0.00785 | 0.00556 | 0.00463 | 0.01205 |

**Primary: Jauch & Reehuis.** Their section 6.1 reports that Abramov's values run about 40% high, possibly from scan truncation, and that their own agree with lattice-dynamical and neutron results. They found no anharmonicity, which matches the Gaussian displacements abTEM draws.

**Sensitivity: Abramov.** Run after the primary set on the null, the whole-column pair and the Ti-only ±10 pm pair. I read the Abramov digits from a scanned page. Confirm them before quoting.

Oxygen is set per site. Each O moves least along its own Ti–O bond. The apical O that shares the projected Ti column has its bond along the beam, so it gets the large amplitude in both image directions. Per-direction amplitudes in Å, primary set: Sr 0.0760, Ti 0.0628, O 0.0578 along the bond and 0.0965 across. [check_sigmas.py](check_sigmas.py) drew 400 configurations and recovered every site and axis within 1%. The same seed gave the same configuration seeds twice.

The earlier from-memory values were Abramov's for Sr and Ti with isotropic oxygen. The pilot that used them stays in `stage0-provisional/` as an upper-amplitude isotropic run. It decides nothing.

## Recorded so far

**Static set, rule T1.** The 3.1 nm planes match the archived scenes within 7.5 × 10⁻⁸. Ti-only plus O-only equals the joint gain within 0.028. The opposed case misses its prediction by 0.262. T1 fails, so gain is not described as a species weight.

**Static Ti-only gain at 10 pm** by thickness, 3.1 to 25.0 nm: 0.503, 0.857, 0.772, 0.639, 0.762, 0.839, 0.631, 0.757. The 0.50 figure is the thinnest slab.

**Thermal null, provisional amplitudes, four configurations per block.** All 16 sites found in every readout. The four blocks scatter around zero with a spread of 1 to 3 pm and a 16-configuration mean under 1.6 pm. This is sampling noise. The 11 pm drift in the two-configuration smoke run was one sample.

**Compute.** One render uses about one core, so scenes and blocks run as separate processes. The 4.4-hour sequential estimate no longer limits the design.

## Correction

Earlier today I told Rohit the equal oxygen and titanium response at 3.1 nm was implausible. Smeaton et al. (Nano Letters 2023) show the mechanism with frozen-phonon multislice and experiment: oxygen in a shared column steers the probe within the first few nanometres, and the apparent cation shift oscillates with thickness before levelling near 40 nm. In LaNiO₃ a 35 pm oxygen offset moved the La column by about 3.7 pm. Harikrishnan and Muller (2025) state that HAADF greatly underestimates the Ti–Pb displacement in PbTiO₃. Under-reading is known. What this study can add is its size for the Ti–O column of SrTiO₃ and what it does to a displacement readout. The expectation recorded at 12:59 stands as written.

## Unchanged

The matrix, seeds, gates and rules T2 to T4. Analysis now records how many of the 16 sites each readout found. Outputs at locked amplitudes go to `thermal/`. Stage 0 runs there on the null and the whole-column pair, and those renders are reused in the main set.
