# Challenge 1.1: consistent indexing of serial precession ED frames of aspirin

The pipeline indexes serial electron-diffraction frames against a unit-cell metric. It then resolves the a/c pseudo-symmetry between frames from intensities alone, and writes an (h,k,l, I, sigma) list.

## Deliverables (in `results/`)
| File | Content |
|---|---|
| `aspirin_setting_A.hkl`, `aspirin_setting_A.ins` | Unmerged, scaled SHELX HKLF4 list (33,722 observations from 321 frames). The minimal .ins holds the cell, the electron wavelength and Laue symmetry P2/m (LATT 1, SYMM -X,Y,-Z), with no space group. Replace SFAC with electron scattering factors before refinement. |
| `aspirin_setting_B.hkl`, `aspirin_setting_B.ins` | The same list reindexed (h,k,l) -> (l,-k,h): the other global label. |
| `aspirin_merged_2m_setting_A.csv` / `_B.csv` | Merged in Laue class 2/m: H,K,L, mean I, sigma, multiplicity, \|g\|. 1,148 unique reflections to 0.95 A, 99.8% complete, median multiplicity 19. |
| `aspirin_unmerged_setting_A.csv` | Unmerged list with frame id. |
| `frames.csv` | Per usable frame: file, setting (+1 keep / -1 reindexed), intensity confidence z, metric preference dL, indexing score. |
| `real_summary.json`, `sealed_check.json`, `plant_*.jsonl`, `*.json` | All numbers quoted in SUMMARY.md. |

Use setting A or B. Setting A is the label that the pooled metric weakly favoured (bootstrap 0.74), fixed before the CIF was opened. Both are internally consistent, and the cell metric alone cannot tell which one carries the published a/c labelling (see SUMMARY.md). The sealed check (comparison with the CIF after the method was frozen) shows that **setting A** matches the published labelling.

## Information used
- **Used:** the chemical formula C9H8O4 and Z = 4, only in the .ins files; the cell metric (a, b, c, beta and their esds); Friedel's law; the lattice point group of the monoclinic metric (2/m), used for merging; the pixel scale and precession angle from `datainfo.txt`; an assumed accelerating voltage of 200 kV (wavelength 0.02508 A; `datainfo.txt` names the JEOL JEM-F200 but not the voltage); the measured intensities.
- **Not used for indexing or resolution:** atomic positions, space group, systematic absences, the CIF. The CIF was used only after the method was frozen: the sealed check (one completed run; two earlier attempts crashed before printing a number), its permutation control, and the phasing tests. It played no part in indexing or resolution. The planted-truth tests (simulated frames with known answers) use random fake molecules, not the CIF.
- **The CIF is not redistributed** (it is excluded by `.gitignore`). Place it at `data/sealed_cif/aspirin.cif` to rerun the sealed check.

## How to run
```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
./run_all.sh data/raw          # 5 CPU cores, no GPU; a clean rerun took 735 s (results/facts.json, results/rerun.log)
```
Environment: Python 3.12.4, numpy 1.26.4, scipy 1.15.3, numba 0.65.1, pandas 2.2.2, tifffile 2026.3.3, matplotlib 3.10.8, gemmi 0.7.5 (gemmi only for the simulation and the CIF checks).

The clean rerun logged in `results/rerun.log` ended with exit 1. Every analysis step finished and its statistics matched the frozen results; only the last step, `figures.py`, failed because it needs the planted-truth results (`results/plant_ladder.jsonl`), which `run_all.sh` does not make. `run_all.sh` now skips the figures with a message when those files are absent. Frames 83 and 418 have two orientations with equal scores (h -> -h, Friedel mates), so unmerged indices of those two frames can change sign between runs; the 2/m merge is unchanged.

Steps (`src/`):
1. `peaks.py`: corrects the detector cross (wide pixels, factor 1.59) and dead/hot pixels, subtracts the background, and finds peaks with an empirical z-score.
2. `indexer.py`: refines the beam centre from Friedel pairs, then runs a template search over a 1.2 deg grid of beam directions (count in `results/facts.json`). Each direction is correlated with the peak map in polar coordinates over 360 in-plane angles. The best 40 candidates go to Gauss-Newton refinement (rotation, centre, small per-frame distortion) and are scored by a log-likelihood ratio. Time per frame: `results/facts.json`.
3. `calibrate.py`: a detector map fitted from the cell metric only. The per-frame scale depends on the direct-beam position (robust standard deviation 1.55%, five times the a/c difference). A cubic polynomial in beam position and spot position removes most of it.
4. `pipeline.py`: indexes each frame, refines both a/c settings, integrates intensities (3.6 px aperture, precession Lorentz factor), and applies the usable rule (score > 60 and score > decoy-cell score + 30).
5. `ambiguity.py`: one sign per frame. Each frame gives a vector over swap mates (hkl <-> lkh), d = y(hkl) - y(lkh); the signs maximise the summed correlation, and the leading eigenvector seeds 31 starts.
6. `merge.py`, `resolve_real.py`: merge, write the outputs, and compute all controls.
7. `plant_test.py`, `simulate.py`: planted truth. `sealed_check.py`, `sealed_negative_control.py`: final check against the CIF.
8. `charge_flip.py`, `cf_validate.py`, `cf_positive_control.py`, `cf_matched_control.py`: an ab initio phasing test (charge flipping in P1), run after freezing. Our list did not solve; the same code solves exact CIF amplitudes. See SUMMARY.md.

## Credits and sources
- Brehm, W. & Diederichs, K. (2014). Breaking the indexing ambiguity in serial crystallography. Acta Cryst. D70, 101-109. doi:10.1107/S1399004713025431. Source of the idea: cluster snapshots by mutual intensity correlation, without a reference.
- Gildea, R. J. & Winter, G. (2018). Determination of Patterson group symmetry from sparse multi-crystal data sets in the presence of an indexing ambiguity. Acta Cryst. D74, 405-410. doi:10.1107/S2059798318002978. It treats lattice pseudo-symmetry (accidental ambiguity) with the same tools.
- Data: NanoMEGAS (S. Nicolopoulos, P. P. Das), Hackathon 2026 data set.
- Reference structure (used only for the checks after freezing; not redistributed): CCDC 2164673; Muthusamy, R. & Karuppannan, S. (2023). Liquid-liquid phase separation and crystallization of aspirin polymorphs from a water-acetonitrile mixed solvent medium through a swift cooling process. CrystEngComm 25, 6611-6621. doi:10.1039/D3CE00611E.
- Electron scattering factors: gemmi (simulation and CIF checks only).

## License
MIT, see `LICENSE`.

## AI-use statement
An AI agent (Claude) wrote the code, ran the analyses and drafted the text, under a human-set team protocol (planted truth before real data, a sealed check after freeze, an append-only log). The log is `LOG.md` (a copy of the team log for this entry). Every number in the documents comes from a file in `results/` made by a script in `src/`.
