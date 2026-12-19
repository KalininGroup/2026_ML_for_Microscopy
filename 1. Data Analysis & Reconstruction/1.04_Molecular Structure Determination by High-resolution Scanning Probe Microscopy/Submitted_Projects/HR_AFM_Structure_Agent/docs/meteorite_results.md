# Meteorite results (night_B1_meteorite_np)

Generated offline by `scripts/meteorite_report.py` from `results/eval/night_B1_meteorite_np/predictions.jsonl`. No ground truth exists for these scans: rows are model hypotheses, not identifications.

| folder | scan | top candidate SMILES | formula | heavy atoms | extent (A) | p(top) | confidence (whole) | evidence | abstain | closest_fig10 | verdict_proposed | reason | verdict_muhammed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Meteorite-03 | 704 | `Cc1ccc2c(c1)c(Cc1cccc3cc4c(Cc5ccc6cc7ccc8ccccc8c7cc6c5)cccc4cc13)cc1ccccc12` | C49H34 | 49 | 23.7 | 0.52 | 0.03 | core unresolved; side unresolved; hetero unresolved | yes | 10-1 | can't tell | islands+CH2 linkers resemble 10-1 motif, but abstained, core unresolved; same SMILES as 707 and 989 | can't tell |
| Meteorite-03 | 699 | `C1=CC2=Cc3ccc4ccc5c6ccc7cc8cc9cc%10c(ccc%11ccccc%11%10)cc9cc8c8ccc(c9cc(c3c4c59)C2C=C1)c6c78` | C49H26 | 49 | 21.7 | 0.88 | - | core ?; side -; hetero ? | no | 10-3 | can't tell | large fused PAH like 10-3/14, but odd sp3 fragment, no evidence labels | can't tell |
| Meteorite-03 | 707 | `Cc1ccc2c(c1)c(Cc1cccc3cc4c(Cc5ccc6cc7ccc8ccccc8c7cc6c5)cccc4cc13)cc1ccccc12` | C49H34 | 49 | 23.7 | 0.78 | 0.05 | core unresolved; side unresolved; hetero unresolved | yes | 10-1 | can't tell | identical SMILES to 704 and 989 -> generator prior, not image evidence | can't tell |
| Meteorite-04 | 740 | `C1=Cc2c3cc4c(ccc5ccccc54)cc3cc3c2c(cc2c3ccc3c4ccccc4ccc32)C1` | C37H22 | 37 | 19.5 | 0.50 | 0.10 | core unresolved; side probable; hetero none identified | yes | 10-4 | plausible | C37 fused core + saturated 5-ring like 10-4/10-9; size ok; abstained so weak | plausible |
| Meteorite-04 | 742 | `Cc1ccc2ccc3c4c2c1CC=C4C=C1c2ccc4cc5c(cc4c2C=CC13)C=C1c2cc3ccccc3c(C)c2C=CC15` | C45H30 | 45 | 23.8 | 0.37 | 0.05 | core unresolved; side unresolved; hetero none identified | yes | 10-13 | can't tell | partly saturated fused rings like 10-13/14, but conf 0.05, core unresolved | can't tell |
| Meteorite-04 | 739 | `c1ccc2cc3c(cc2c1)c1ccc2cccc4ccc(c3)c1c24` | C24H14 | 24 | - | 0.69 | 0.15 | core probable; side unresolved; hetero none identified | no | 10-9 | plausible | C24 four-to-six ring PAH, no hetero; fits small Fig.10 cores, no side group resolved | plausible |
| Meteorite-misc | 298 | `O=C(O)c1ccc2cc3c(cc2c1)cc1ccc2cccc4ccc3c1c24` | C25H14O2 | 27 | - | 0.54 | - | core ?; side -; hetero ? | no | 10-4 | plausible | PAH core + one COOH, group the paper repeatedly proposes (10-2/3/4/12) | plausible |
| Meteorite-misc | 306 | `c1ccc2cc3c(ccc4cc5ccc6ccccc6c5cc43)cc2c1` | C26H16 | 26 | - | 0.51 | 0.15 | core probable; side unresolved; hetero none identified | no | 10-9 | plausible | C26 catacondensed PAH, hydrocarbon core type in Fig.10; panel match weak | plausible |
| Meteorite-misc | 311 | `c1ccc2cc3cc4ccccc4cc3cc2c1` | C18H12 | 18 | - | 1.00 | 0.05 | core unresolved; side unresolved; hetero none identified | yes | - | can't tell | bare tetracene C18, 72% background crop, p=1.00 but abstained; C18 is above the paper's approximate C12 mass-spectrometry cutoff; the paper gives no minimum carbon count for Figure 10, and the image evidence is weak | can't tell |
| Meteorite-11 | 981 | `Oc1ccc2c(c1)ccc1cc3ccc4ccccc4c3cc12` | C22H14O | 23 | - | 0.74 | 0.20 | core probable; side unresolved; hetero none identified | no | 10-10 | plausible | hydroxy-PAH, OH is a proposed R in 10-10/12/14; fused not attached ring | plausible |
| Meteorite-11 | 969 | `c1ccc2cc3c(ccc4ccccc43)cc2c1` | C18H12 | 18 | - | 0.82 | 0.25 | core probable; side unresolved; hetero none identified | no | - | plausible | small C18 PAH, core probable; no matching panel, small vs Fig.10 | plausible |
| Meteorite-11 | 989 | `Cc1ccc2c(c1)c(Cc1cccc3cc4c(Cc5ccc6cc7ccc8ccccc8c7cc6c5)cccc4cc13)cc1ccccc12` | C49H34 | 49 | 23.7 | 0.96 | 0.10 | core unresolved; side unresolved; hetero none identified | yes | 10-1 | can't tell | identical SMILES to 704/707 despite other folder; abstained | can't tell |
| Meteorite-02b | 686 | `-` | ? | - | - | - | - | no structured output from agent | no output | - | no output | no structured output (failed parse) | |
| Meteorite-02b | 685 | `-` | ? | - | - | - | - | no structured output from agent | no output | - | no output | no structured output (failed parse) | |
| Meteorite-02b | 684 | `-` | ? | - | - | - | - | no structured output from agent | no output | - | no output | no structured output (failed parse) | |

## Summary

15 scans: the agent abstained on 6/15, gave no structured answer on 3/15; median whole-structure confidence 0.10 (max 0.25).  
Top candidates are physics-ranked hypotheses from the v22/v23 generator (non-planar allowed); they are not identifications and none should be reported as a solved structure.


## Plausibility review vs Fig. 10 (Frye-Jones et al. 2026, PSJ 7:213)

Verdicts are Muhammed's (`verdict_muhammed`, final); he agreed with all 12 proposed verdicts. Fig. 10 matches are motif resemblances only: the scan-to-panel mapping is not established and nothing is identified.

- Of 15 scans: 6 answered, 6 abstained, 3 failed parses (no structured output).
- Of 12 with a SMILES (final verdicts): 6 plausible, 0 implausible, 6 can't tell.
- Median whole-structure confidence 0.10 (max 0.25; 10 of 12 have a value).
- 704, 707 and 989 (two folders) returned an identical SMILES: generator prior, not image evidence.
- Key message: the agent is cautious on unknown molecules; no top candidate is claimed as an identification.
