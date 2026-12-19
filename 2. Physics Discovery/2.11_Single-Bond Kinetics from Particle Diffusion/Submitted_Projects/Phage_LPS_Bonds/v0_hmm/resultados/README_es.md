# Resultados v0

| archivo | contenido |
|---|---|
| `params_data.csv`, `params_test.csv` | constantes entregadas (calibradas) + `n_binders`, una fila por película |
| `bonds_data.zip`, `bonds_test.zip` (en `../../results_data/v0_hmm/`) | `bonds/<movie_id>.csv` (`track_id, frame, bonds`), todas las filas de cada película (56 212 606 en total) |
| `estimaciones_crudas.csv` | salida del HMM **sin calibrar** por película (data, test y ejemplos): `kon_c`, `koff_kdig`, `D_anchor`, `off`, `pi_k1`, log-verosimilitud, vueltas del EM, tiempo |
| `evaluacion_ejemplos.json` | puntuación con `score.py` en los ejemplos (moda y mediana), factores de calibración, fracción de kdig |

Cómo se pasa de lo crudo a lo entregado (ver `../README_es.md`, §5):

- `kon = kon_c × 1,584` y `koff + kdig = koff_kdig × 1,407`, salvo con dt = 0,2 s, que no se calibran;
- `D_anchor × 1,201`;
- `kdig = 0,548 × (koff + kdig)` y `koff = 0,452 × (koff + kdig)`.

Para descomprimir los bonds y puntuarlos con el `score.py` del reto, por ejemplo con los ejemplos:
`unzip ../../results_data/v0_hmm/bonds_data.zip` y luego `python score.py bonds <carpeta_verdad> bonds/`.
