# Data (not committed)

1. Open the BNL Box share from the challenge (link on Miro / Slack) in a browser.
2. Download everything into `data/raw/` and keep the original folder names.
3. Write what you found in the table below and commit only this README.

Share name: **HRAFM-exp-images** (8 folders, 3.4 MB, updated 24–27 Oct 2026).
Use the **Download** button to get everything as one zip, then unzip it into `data/raw/`.

| Folder | Size | Role | Molecule | Format / # frames (fill in) |
|---|---|---|---|---|
| PTCDA | 608 KB | **reference** | PTCDA, C24H8O6 (also the ppafm example!) | |
| H2Pc | 562 KB | **reference** | free-base phthalocyanine, C32H18N8 | |
| TOAT_exp | 188 KB | **reference** | TOAT (confirm structure) | |
| TOAT-Cl-2Br | 462 KB | **reference** | halogenated TOAT, a heteroatom test | |
| CPTsample | 846 KB | **benchmark** | coal tar pitch (CPT = CTP) and petroleum pitch (PP) molecules, TS/TI fractions; expert structures in Zahl et al. SI | 60 JPEG + annotations.json |
| meteorite0 | 115 KB | **unknown** | meteorite extract | |
| meteorite1 | 394 KB | **unknown** | meteorite extract | |
| meteorite2 | 341 KB | **unknown** | meteorite extract | |

SMILES for the references: `references/known_molecules.csv`.

### What the files actually are (checked 14 Dec)
- **Rendered images, not raw data:** `.png` (FreqXLogr8 = log-scaled frequency shift) and, in CPTsample, `.nc.npy.jpeg`.
  The loader reads them as grey images. Ask the challenge owner whether the raw GXSM `.nc` files are available.
- **Substrates:** Cu(111) (meteorites, CPT), Au(111) (H2Pc, TOAT), Ag(111) (PTCDA).
- **PTCDA = one molecule, 15 tip heights** (`_Z0` … `_Z14`, 25 Å × 25 Å, aligned): ideal for matching against ppafm at several heights.
- **CPTsample has `annotations.json`:** real labels! Two molecule types appear in the names: `CPT` and `PP`.
- After unzipping, the data sits in `data/raw/HRAFM-exp-images/<folder>/`.

GXSM files are NetCDF (`.nc`). If `io.load_image` picks the wrong variable, run
`python -c "from netCDF4 import Dataset; print(Dataset('file.nc').variables.keys())"` and add
the right name to `GXSM_VAR_PREFERENCE` in `src/hrafm/io.py`.

`make demo` writes a synthetic `data/raw/demo_frame.npy` for testing without real data.
