# Resultados v1

Ver `../README_es.md`, §6, para el contenido de cada archivo.

Cómo se pasa de lo crudo a lo entregado (igual que la v0 salvo el reparto y N):

- `kon = kon_c × 1,584` y `koff + kdig = koff_kdig × 1,407`, salvo con dt = 0,2 s, que no se calibran;
- `D_anchor × 1,201`;
- condiciones sin digestión (C04 y C12; en test, `kdig0 = True` en `clasificacion_test.csv`):
  `kdig = 0` y `koff = koff + kdig`;
- resto: `kdig = 0,640 × (koff + kdig)` y `koff = 0,360 × (koff + kdig)`;
- en test, las películas con `N = 18` en `clasificacion_test.csv` usan el ajuste con N = 18
  (`estimaciones_crudas_N18.csv`).

Los bonds de data/ no cambian respecto a la v0: `../../results_data/v0_hmm/bonds_data.zip`.
