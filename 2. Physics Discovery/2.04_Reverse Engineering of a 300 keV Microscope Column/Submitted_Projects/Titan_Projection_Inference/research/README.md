# Scripts de investigación (no forman parte de la entrega)

Esta carpeta contiene los **prototipos y diagnósticos** usados durante el
desarrollo de la solución. Están aquí por trazabilidad histórica, **no** son
parte del pipeline que produce la entrega final.

| Script | Qué hace | ¿Lee `truth()`? |
|---|---|---|
| `proto_fit.py` | Problema inverso linealizado sobre los observables del modelo (`observables()`), con comparación contra la verdad de la semilla de práctica para puntuar el prototipo. | Sí, solo `seed < 1000` |
| `proto_hybrid.py` | Gauss-Newton con Jacobiano del modelo y residuo de la simulación, sobre un directorio de imágenes ya adquirido. | No |
| `proto_local.py` | Estimador de rejilla local (chirp-aware) usado por `measure.py`. | No |
| `diagnose_objective.py` | Evalúa el coste de la etapa directa en varios `theta` (nominal, archivado, baseline actual) con **los mismos observables**, para localizar si el fallo está en los datos o en el solver. | No |
| `basin_search.py` | Muestreo del prior truncado y búsqueda de cuencas sobre el modelo barato; mide el volumen del prior y la correlación de Spearman entre coste y accuracy. | No |
| `local_fisher.py` | Fisher local del objetivo directo en un punto dado: ¿los parámetros malos son localmente invisibles o globalmente plegados? | No |
| `ab_extractor.py` | A/B del extractor de calibración y del documento de observables sobre el objetivo de modelo. | No |
| `profile_six.py` | Perfil del coste directo en el subespacio de los parámetros mal estimados del punto archivado. | Sí, solo `seed < 1000` |
| `profile_barrier.py` | Dónde vive la barrera archivado→verdad: descompone el coste directo entrada por entrada a lo largo de la línea recta. | Sí, solo `seed < 1000` |

> **Nota (15-dic).** `ensemble_members.py` y `aggregate_candidates.py` **salieron de esta
> carpeta** a la raíz del repositorio: forman parte del pipeline que produce la
> entrega, y en la raíz heredan automáticamente la auditoría de
> `tests/test_compliance.py` (ausencia de `truth()`, no importación de
> `validate.py` ni de `research/`).

## Reglas

* Los scripts de investigación **nunca** se invocan desde `run_pipeline.sh`,
  `acquire.py`, `measure.py`, `calibrate.py`, `fit.py` ni `submit.py`.
* `proto_fit.py` sólo puede ejecutarse con **semillas de práctica**
  (`seed < 1000`), que es exactamente el rango en el que el reto oficial
  permite consultar `truth()`. El propio oráculo rechaza `truth()` para
  semillas secretas (`seed >= 1000`).
* Contra el servidor de evaluación (`--backend server`) la solución sólo usa
  las llamadas públicas: `info`, `elements`, `nominal`, `hidden_parameters`,
  `set_lens`, `set_deflector`, `set_specimen`, `set_ht_offset`, `reset`,
  `acquire` y `state`.

La comprobación automática de estas reglas vive en
[`tests/test_compliance.py`](../tests/test_compliance.py) y se ejecuta en CI.
