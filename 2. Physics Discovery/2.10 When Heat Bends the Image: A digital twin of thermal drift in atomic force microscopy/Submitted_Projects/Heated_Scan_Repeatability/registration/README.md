# External AFM check · compare only within supported intervals

**The primary transfer test failed.** All ten readers lacked a corroborated 30-cycle path on both materials. Before attributing a friction change to chemistry, an operator can inspect relative matches within the intervals below. Across a gap, flag possible sampling of a different patch and withhold a same-location comparison until a separate reference connects the two sides.

![Two height maps with measured mask boundaries, published strip areas, unsupported path areas and the individual links that pass local consistency checks](external-support.png)

Each series contains thirty 2 × 2 µm fields and one 10 × 10 µm final view. For display, a line was subtracted from each height row and the scale clipped at ±8 nm. The open contour marks the cropped LSFO patch. All readers used the same scans.

| Case | Local line-time intervals | Consecutive links, line-time / same-direction | Complete path |
|---|---|---|---|
| LSFO, primary | 2–9 and 10–30 separately | 27/29 vs 24/29 | Withhold |
| LSMO, exploratory | 11–13, 15–17 and 19–30 separately | 15/29 vs 13/29 | Withhold |

**LSFO.** The CSV's `supported=True` records the initial full-rank fit only. Cycle 1 lacked a qualifying triangle and no corroborated link crossed 9→10. The line-time fit agreed with 22 of 22 eligible triplets, the same-direction control with 20. The final mask reached 37 top-edge cells, preventing the full-shape test. Absolute discrepancies from the published strip were **9.73 µm² for line-time and 1.58 µm² for raw phase**. Raw phase passed just one local triplet. Neither area measures position error.

**LSMO.** The fit lacked velocity anchors and reached rank 22 of 29. Its 28.22 µm² includes filled gaps. The direct 16→18 shift and the chain through 17 disagree by 145.42 pixels, or **1.14 µm of closure error**. The cause and physical displacement remain unknown. Twelve triplets qualified and the line-time fit agreed with all twelve. The accepted texture patch covers 2.83 µm², rising to 3.18 after one-cell dilation, below one complete nominal 4 µm² field. Only the fixed square gave a unique placement (IoU 0.652), and it passed zero triplets. Reject a whole-track interpretation. All secondary height, friction and joint masks declined on both materials.

**Conditional check.** If at least half of LSFO's eroded patch lies within 100 nm of real contact, the lower bound on the center range of fixed-orientation 2 µm fields rounds to **0.270 µm on one axis**. This fraction is unverified. LSMO gives no positive bound. These shared-image checks favor the line-time solution and establish no calibrated motion accuracy, thermal cause or hardware gain.

**Format intervention.** The original run stopped at the LSMO height header. The continuation allowed its constant 1.399859 V offset for relative heights only. The archived LSFO prediction remained byte-identical. [Audit details and reproduction](AUDIT.md) cover all twenty method-by-material records, seals, local checks and assumptions.

Adapted from Muzaffar Maksumov, Anton Kaus, Karin Kleiner, Felix Gunkel, Rüdiger-A. Eichel and Florian Hausen (2026), [Jülich DATA v1](https://doi.org/10.26165/JUELICH-DATA/PW9ZQQ), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Published removed-strip areas from [ChemElectroChem §3.4](https://doi.org/10.1002/celc.202500426). Display processing, mask outlines and consistency checks are independent adaptations.
