# Video script (DRAFT, gap for the v3 result)

1. **Problem (15 s).** Dual-phase steel micrographs. We need to segment martensite. Training settings matter, and testing them by hand is slow.
2. **Baseline (15 s).** B0: plain U-Net, 3 seeds on the A100. Martensite IoU 0.808 ± 0.004.
3. **The agent (45 s).** One setting per try. Literature search with quoted passages, 2-3 cards, a critic picks one, the run is scored, an analyst reads the error maps and asks the next question. Show one card and one error map.
4. **What v1.2 showed (30 s).** Focal+dice and lr 0.001 do not mix. U-Net++ halves the epochs. Colab keeps are inside seed noise. That is why v3 exists.
5. **Result (30 s).** B2 ___ vs B0 0.808. B3 ___. Cost ___ $. [GAP: fill from `scripts/make_results.py`]
6. **Limits and close (15 s).** Few seeds, reconstructed validation split. Everything is in the repo and the release.
