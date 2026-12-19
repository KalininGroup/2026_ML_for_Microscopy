# What Percy Zahl told us (email, 15 Dec 2026) and what it changes

| Question | Answer (paraphrased) | Action |
|---|---|---|
| Approach | "Solid approach!" | keep the propose, simulate, rank design |
| Tunnelling-current (I) maps | He has them, not cut to size; offers the **full original data folders** and would welcome help using them | ask for the folders; add I maps as a second input channel |
| Raw .nc data | Yes, same folders | parse GXSM NetCDF (Gxsm4 source: github.com/pyzahl/Gxsm4) |
| Elements | Use a known high-confidence subset, depending on the source | per-sample element sets: C, H, N, O, S default; Cl/Br only for TOAT-Cl-2Br |
| R groups | The PSJ paper lists more; **COOH etc. are candidates** | R options: H, CH3, OH, NH2, COOH, CHO (already in rank.py) |
| CPTsample labels | Tip-distance labels are for automated instrument control, "less relevant". **CPT = coal tar pitch (CTP), PP = petroleum pitch**; he shared an unfinished draft + SI | tip height = helper only; the pitch draft is a new benchmark |
| Force-volume F(z) maps | Some exist, incomplete, z often poorly defined (creep), "still provides extra insights" | optional extra evidence for out-of-plane groups |
| TOAT | Sent drawings of TOAT and TOAT-Cl-2Br | SMILES in references/known_molecules.csv |

## The pitch paper (Zahl, Arias, Zhang; draft + SI) in one screen
- 172 molecules imaged from 4 fractions: CTP-TS 81, CTP-TI 22, PP-TS 38, PP-TI 31; structures assigned by hand.
- **Our CPTsample files are these images**: `Cu111-CPT-TS308` = CTP-TS scan 308, `Cu111-PP-TI108` = PP-TI scan 108.
  The SI (Figs S1-S21) shows the expert structure for each scan number, which gives an expert reference (Zahl: not ground truth; cores only, side groups are placeholders).
- Experts assign on images after **two Laplacian-of-Gaussian filters (pixel radii 7 then 5)**: now `analysis.zahl_log`,
  and the agent sees the raw and filtered image side by side.
- Unresolved out-of-plane substituents are drawn as CH3 or R placeholders; '?' marks unassignable parts.
  This is the same R-group problem as the meteorite molecules.
- Statistics to compare against (Table 2): mean C 29-36, rings 7-10, five-membered rings in 19-30%,
  thiophenic S 0-10%, peripheral substituents 23-83% of structures.

## Benchmark plan with this data
1. Ask Zahl for the CDXML files (SI says they exist). RDKit reads CDXML, which gives exact SMILES for ~170 molecules.
2. Until then, compare **properties** per molecule: carbon count, ring count, five-membered rings, substituents,
   heteroatoms. This is robust even when side groups are unknown, and it is exactly how the paper reports results.
