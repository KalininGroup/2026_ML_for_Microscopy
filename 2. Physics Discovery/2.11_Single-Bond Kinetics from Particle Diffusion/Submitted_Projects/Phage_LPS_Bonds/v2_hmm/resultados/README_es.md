# Resultados v2

| archivo | contenido |
|---|---|
| `params_data.csv`, `params_test.csv` | constantes entregadas + `n_binders` |
| `bonds_data.zip`, `bonds_test.zip` (en `../../results_data/v2_hmm/`) | `bonds/<movie_id>.csv` de cada conjunto, 75 películas cada uno. **Los dos cambian respecto a la v1**, porque cambia el motor |
| `estimaciones_crudas_v2.csv` | ajuste de las 150 películas sin calibrar: `kon_c`, `koff_kdig`, `D_anchor`, `off`, `sigma_D`, verosimilitud, vueltas del EM, trazas y filas |
| `resumen_v2.json` | puntuación de los ejemplos, factores de calibración y recuento de la entrega |

Cómo se pasa de lo crudo a lo entregado:

- `kon = kon_c × 1,179` y `koff + kdig = koff_kdig × 1,111`, **también con dt = 0,2 s**
  (la v0 y la v1 dejaban esas 10 películas sin calibrar; ver §4 del README);
- `D_anchor × 1,219`;
- condiciones sin digestión (C04 y C12; en test, `kdig0 = True` en
  `../../v1_hmm/resultados/clasificacion_test.csv`): `kdig = 0` y `koff = koff + kdig`;
- resto: `kdig = 0,640 × (koff + kdig)` y `koff = 0,360 × (koff + kdig)`;
- N en test: el de `../../v1_hmm/resultados/clasificacion_test.csv` (10 películas con N = 18).

Los factores de calibración salen de las 3 películas de `examples_kinetics`.

Entrega verificada: 150 archivos de bonds, 56 212 606 filas (las mismas que los parquet de
origen), bonds dentro de [1, N], ningún valor vacío; 10 películas con N = 18 y 10 (data) y
8 (test) con kdig = 0. Las 156 películas convergieron.
