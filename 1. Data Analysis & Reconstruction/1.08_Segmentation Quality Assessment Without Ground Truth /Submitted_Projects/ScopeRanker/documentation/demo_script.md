# Demo script (about 5 min)
1. `streamlit run app/main.py` -> Dashboard: ROIs, variants, composite histogram, **ROIs to inspect first**.
2. Explorer: image + variant overlays, 3D slice slider.
3. Quality inspector: ranked variants with rank interval and P(best); group-score heat map; read an explanation.
4. Uncertainty explorer: disagreement map, deviation from consensus, ranked uncertainty regions. State the caveat: agreement can hide shared errors.
5. Reports: download `ranking.csv` (single `file` column), PDF, log a human review.
6. Be explicit: equal-weight composite is a prior; show validation table and the calibrated leave-one-ROI-out result. Say which numbers are synthetic and which (if any) are real.
