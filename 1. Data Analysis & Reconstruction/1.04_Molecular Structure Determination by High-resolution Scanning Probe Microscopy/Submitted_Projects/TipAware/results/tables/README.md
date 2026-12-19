# Result tables

Each file is written by the script with the same prefix (`p14_detectabilidad_v3.csv` ← `scripts/p14_detectabilidad.py`;
`e1_…`, `e2_…` ← `p2_variantes_sitio.py` and `p4_aplicacion_sitio.py` run on molecules 13 (M1), 1 (M3) and 2 (M7), with their blocks in `configs/simulacion.yaml` and `configs/pilas_extra.yaml`; `conocidas_…`, `inventario…`, `pilas_z.csv` ←
the data scripts). See `scripts/README.md` for what each script does. Column names are in Spanish.

When a step was rerun after a correction, the final version carries a suffix (`_v2`, `_v3`) and is the one used in the
slides, the summary and the notebooks. Earlier versions are kept in `superseded/` for traceability only; no figure or
number in the deliverables comes from them.

Suffixes that are not versions: `_k0.25_q0.0`, `_k0.5_q-0.1` (tip stiffness in N/m and charge in e, the tip
sensitivity checks); `_deriva12` (each slice gets its own drift shift, within ±12 px); `_indep`, `_c44`, `_c45`, `_c46` (independent
conformers generated with seeds 43, 44, 45 and 46).
