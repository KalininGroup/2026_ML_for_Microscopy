# Meteorite targets for the overnight run

Ranked list of meteorite molecules (Cu111-Ar5x scans) for the overnight run, chosen by image quality from `afm-scores.json` and `folder-index.json`.
Image quality is not chemistry: 'Zahl's guess' entries would be expert best guesses, not ground truth, and no meteorite folder has any yet.

## Folder ranking

Ranked by **best noise-free crop score**. Score = good / (good + close + far) per XLog crop (the formula in `make_index.py`). A crop is noise-free if its local contrast is ≥ 3 (the `make_index.py` threshold), computed by a numpy port of `loc.py` that matches the `loc` values in folder-index.json exactly. Averages are shown for context. The best crop is used because the run needs one clean image per molecule, not a folder that is good on average.

| Rank | Folder | .nc scans | XLog PNGs | good / close / far | Noise-free crops | Avg score (all) | Avg score (noise-free) | Best noise-free crop |
|---|---|---|---|---|---|---|---|---|
| 1 | **Meteorite-03** | 58 | 38 | 16 / 19 / 3 | 26 / 38 | 0.462 | 0.313 | **0.896** (`704`) |
| 2 | **Meteorite-04** | 43 | 28 | 15 / 11 / 2 | 26 / 28 | 0.424 | 0.432 | **0.878** (`740`) |
| 3 | **Meteorite-misc** | 67 | 38 | 14 / 23 / 1 | 37 / 38 | 0.399 | 0.398 | **0.852** (`298`) |
| 4 | **Meteorite-11** | 62 | 40 | 10 / 27 / 3 | 38 / 40 | 0.280 | 0.282 | **0.775** (`981`) |
| 5 | **Meteorite-02b** | 27 | 18 | 1 / 17 / 0 | 18 / 18 | 0.175 | 0.175 | **0.725** (`686`) |
| 6 | Meteorite-09 | 33 | 26 | 6 / 14 / 0 | 19 / 20 | 0.287 | 0.258 | 0.715 (`867`) |
| 7 | Meteorite-05 | 36 | 24 | 6 / 18 / 0 | 21 / 24 | 0.307 | 0.235 | 0.675 (`771`) |
| 8 | Meteorite-01 | 78 | 52 | 7 / 44 / 1 | 47 / 52 | 0.320 | 0.273 | 0.657 (`625`) |
| 9 | Meteorite-02 | 54 | 36 | 5 / 31 / 0 | 36 / 36 | 0.180 | 0.180 | 0.650 (`660`) |
| 10 | Meteorite-10 | 25 | 16 | 1 / 15 / 0 | 16 / 16 | 0.271 | 0.271 | 0.604 (`921`) |
| 11 | Meteorite-00 | 21 | 12 | 1 / 11 / 0 | 12 / 12 | 0.207 | 0.207 | 0.571 (`594`) |
| 12 | Meteorite-06 | 31 | 20 | 1 / 14 / 5 | 20 / 20 | 0.121 | 0.121 | 0.478 (`812`) |
| 13 | Meteorite-07 | 18 | 12 | 0 / 12 / 0 | 12 / 12 | 0.084 | 0.084 | 0.475 (`828`) |
| 14 | Meteorite-08 | 6 | 4 | 0 / 3 / 1 | 4 / 4 | 0.026 | 0.026 | 0.066 (`845`) |

**Checking the expected list (04, 02b, 05, 03, 02).** Partly confirmed. 04, 03 and 02b are in the top 5. 05 (best 0.675) ranks 7th and 02 (0.650) ranks 9th; 11 (0.775) and misc (0.852) outrank them. 03 rises to first because its best noise-free crop (scan 704, 0.896) is better than the one folder-index.json shows (699, 0.650): folder-index ranks crops by a damped key, not by raw score. Ranked by noise-free average instead, the top 5 would be 04, misc, 03, 11, 01.

Noise frames have to be filtered out. 13 crops in 03 (7 of them), 01, 05 and 09 score 0.84–1.0 but have contrast 1.3–2.7, which means flat noise and not a resolved molecule (e.g. 03/708, 709, 711 score 1.0 at contrast ≈1.3). One case is borderline: 03/707 fails as `XLogr8r5` (contrast 1.46) but passes as `XLogr8` (3.23), so the `XLogr8` version is the one in the target list.

## Target crops (top 5 folders)

Up to 3 per folder, all noise-free: verdict 'good' first, then highest score. Only one crop is taken per scan, because `XLogr8` and `XLogr8r5` are two filterings of the same scan. Pixel size dx comes from afm-scores.json; the .nc file is the matching `McBSP-Freq` (Δf) scan in the same folder.

| Folder | PNG | .nc | dx (Å/px) | Verdict | Score | Contrast | Zahl's guess |
|---|---|---|---|---|---|---|---|
| Meteorite-03 | `Cu111-Ar5x-704-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-704-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.896 | 3.31 | — |
| Meteorite-03 | `Cu111-Ar5x-699-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-699-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.650 | 8.89 | — |
| Meteorite-03 | `Cu111-Ar5x-707-Xp-McBSP-FreqXLogr8.png` | `Cu111-Ar5x-707-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.544 | 3.23 | — |
| Meteorite-04 | `Cu111-Ar5x-740-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-740-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.878 | 5.42 | — |
| Meteorite-04 | `Cu111-Ar5x-742-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-742-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.809 | 3.60 | — |
| Meteorite-04 | `Cu111-Ar5x-739-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-739-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.683 | 7.35 | — |
| Meteorite-misc | `Cu111-Ar5x-298-Xp-McBSP-FreqX1XLogr8r5.png` | `Cu111-Ar5x-298-Xp-McBSP-Freq.nc` | 0.1573 | good | 0.852 | 3.95 | — |
| Meteorite-misc | `Cu111-Ar5x-306-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-306-Xp-McBSP-Freq.nc` | 0.1295 | good | 0.791 | 3.39 | — |
| Meteorite-misc | `Cu111-Ar5x-311-Xp-McBSP-FreqXLogr8.png` | `Cu111-Ar5x-311-Xp-McBSP-Freq.nc` | 0.1295 | good | 0.750 | 3.67 | — |
| Meteorite-11 | `Cu111-Ar5x-981-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-981-Xp-McBSP-Freq.nc` | 0.1351 | good | 0.775 | 3.70 | — |
| Meteorite-11 | `Cu111-Ar5x-969-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-969-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.737 | 3.23 | — |
| Meteorite-11 | `Cu111-Ar5x-989-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-989-Xp-McBSP-Freq.nc` | 0.1351 | good | 0.638 | 11.10 | — |
| Meteorite-02b | `Cu111-Ar5x-686-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-686-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.725 | 4.62 | — |
| Meteorite-02b | `Cu111-Ar5x-685-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-685-Xp-McBSP-Freq.nc` | 0.1368 | close | 0.422 | 5.76 | — |
| Meteorite-02b | `Cu111-Ar5x-684-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-684-Xp-McBSP-Freq.nc` | 0.1368 | close | 0.249 | 8.21 | — |

Zahl's guess is empty for every row. No CDXML exists in any Meteorite-* folder (the only CDXMLs in the data are under `CPTsample/CDXMLs/`), the folder names carry no structure labels, and `references/benchmark_cases.csv` lists `ref_kind=none` for every meteorite case.

### Alternates: folders on the expected list that are outside the top 5

| Folder | PNG | .nc | dx (Å/px) | Verdict | Score | Contrast |
|---|---|---|---|---|---|---|
| Meteorite-05 | `Cu111-Ar5x-771-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-771-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.675 | 5.21 |
| Meteorite-05 | `Cu111-Ar5x-772-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-772-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.607 | 3.83 |
| Meteorite-05 | `Cu111-Ar5x-770-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-770-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.449 | 7.14 |
| Meteorite-02 | `Cu111-Ar5x-660-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-660-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.650 | 7.92 |
| Meteorite-02 | `Cu111-Ar5x-664-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-664-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.644 | 5.59 |
| Meteorite-02 | `Cu111-Ar5x-661-Xp-McBSP-FreqXLogr8r5.png` | `Cu111-Ar5x-661-Xp-McBSP-Freq.nc` | 0.1368 | good | 0.625 | 6.24 |

## Open questions

1. **02b has only one good crop.** Its 2nd and 3rd picks are rated 'close' (scores 0.42 and 0.25). Keep them in the run, or limit 02b to scan 686?
2. **What is a folder?** Does each Meteorite-NN folder hold one molecule imaged repeatedly (at different heights or tips), or several molecules? If it holds one, the 3 crops per folder are redundant views of the same molecule. If it holds several, they are separate targets.
3. **Meteorite-misc** spans scans 016–311 at two pixel sizes (0.157 and 0.129 Å/px), so it is almost certainly a mix of different molecules. Should it count as one 'folder' in the ranking at all?
4. **Mapping to the paper.** Which scans correspond to Fig. 10 / Appendix C2 structures in Frye-Jones et al. (2026)? This mapping is needed before any 'Zahl's guess' can be filled in. Ask Zahl for the meteorite CDXMLs, as was done for the pitch samples.
5. **Score reliability.** The auto-Z verdict scores small molecules on very few pixels (e.g. misc/311 is 72 % background; 01/607 is 74 %). Are these crops clipped molecules or genuinely small ones?
6. **Meteorite-09** has 6 additional `McBSP-Exec` (excitation) XLog crops (scans 859–861) that afm-scores.json does not score. They are counted under XLog PNGs but excluded from all scores.
7. **Meteorite-08** has only 4 XLog crops, none good. Drop it from the run?

---

## Background: paper target list (Frye-Jones et al., PSJ 7:213, 2026)


**Source:** [paper, DOI 10.3847/PSJ/ae9a8d](https://doi.org/10.3847/PSJ/ae9a8d); [supplemental data, Zenodo 18891055](https://zenodo.org/records/18891055). The structures below are the authors' proposed interpretations, not confirmed ground truth. These are visual core and substituent summaries from Fig. 10 and Appendix C2; they are not extracted SMILES.

### Target list

| Target | Carbon-core motif (schematic) | R sites / candidate groups described by paper | Validation / mapping |
|---|---|---|---|
| Fig. 10-1 | Small aromatic islands connected by alkyl linkers | Several edge groups; one may be COOH; other candidates include CH3, OH, NH2 | No scan/file mapping established; force-volume coverage not stated |
| Fig. 10-2 | More continuous, smaller aromatic core | End groups tentatively COOH, OH, or CH3; possible pyridazine on opposite end | No scan/file mapping established; force-volume coverage listed |
| Fig. 10-3 | Extended fused-ring aromatic core | Three possible COOH substituents | No scan/file mapping established |
| Fig. 10-4 | Compact central fused aromatic core | One possible COOH and two uncertain groups, possibly CH3 and NH2 | No scan/file mapping established; force-volume coverage listed |
| Fig. 10-5 | Long sequence of linked/fused rings, including a possible pyrrole/pyrrolidine-like unit | Terminal R unresolved | No scan/file mapping established; force-volume coverage listed |
| Fig. 10-6 | Long ring chain with an attached benzene-like unit | One benzene attachment resolved; remaining peripheral groups uncertain | No scan/file mapping established; force-volume coverage listed |
| Fig. 10-7 | Four aromatic rings linked to an aliphatic ring | Two R sites; possible ester-containing group | No scan/file mapping established |
| Fig. 10-8 | Long aromatic chain with a naphthalene-like substituent | Upper R may be ethyl; two other R sites unresolved | No scan/file mapping established |
| Fig. 10-9 | Four-ring aromatic system plus saturated cyclopentane-like ring | Peripheral R unresolved | No scan/file mapping established |
| Fig. 10-10 | Fused aromatic core with attached benzene-like ring | Possible OH and amine | No scan/file mapping established |
| Fig. 10-11 | Long saturated/aliphatic chain | Two R sites; lower one may close into a ring | No scan/file mapping established |
| Fig. 10-12 | Aromatic islands / discontinuous core | Possible COOH, OH, plus two unresolved R sites | No scan/file mapping established |
| Fig. 10-13 | Island-type aromatic core fused/connected to saturated rings | Possible aldehyde plus three unresolved R sites | No scan/file mapping established; force-volume coverage listed |
| Fig. 10-14 | Fused aromatic and saturated six-membered rings | One R may be OH or methyl; image is partly clipped where molecule contacts tip | No scan/file mapping established |
| Appendix C2-1 | Fused indene/PAH-like core | One edge R; authors discuss a possible larger-than-six-membered ring (likely C8) at the second site from right, while the drawing uses C6 | No scan/file mapping established |
| Appendix C2-2 | Fused polycyclic core | Terminal OH-like group and two lower-edge R sites are visible in the proposed drawing | No scan/file mapping established |
| Appendix C2-3 | Fused PAH-like core | Two edge R sites | No scan/file mapping established |
| Appendix C2-4 | Extended linked/fused saturated and aromatic ring chain | One R on the lower saturated ring | No scan/file mapping established |

The paper's general R examples include H, CH3, OH, NH/NH2; individual figures also discuss possible COOH, CHO, ester, alkyl, and ring closures. Treat the per-target possibilities above as hypotheses from the drawings and text, not definitive assignments. Force-volume Z maps are shown for Fig. 10 molecules 1, 2, 4, 5, 6, and 13 (Appendix C3–C5); the paper notes that absolute Z offsets and drift/creep limit interpretation.

### Data linkage still needed

The full local share snapshot is under `data/raw/HRAFM-exp-images/`, including the meteorite folders, `Meteorite-misc`, and `folder-index.json`. I have not established which image/file corresponds to each numbered Fig. 10 or Appendix C2 structure, so the file-to-target mapping is deliberately left unassigned. Do not infer it from folder names alone; verify against Zahl's index and figure/source metadata.

### Analysis constraints and workflow

- Use MS formula evidence and the paper's DBE-versus-carbon context to filter plausible side groups; do not treat those constraints as structural proof.
- Build a core with a mapped wildcard at each visible R site only after linking the figure to a source image. Compare core matches separately from side-group proposals.
- Score candidate groups with structure simulations and report confidence and alternatives. The paper says model-compound imaging is needed for definitive structures.
- Before using Appendix force-volume data, confirm the relevant files and sharing terms with the data owner.
