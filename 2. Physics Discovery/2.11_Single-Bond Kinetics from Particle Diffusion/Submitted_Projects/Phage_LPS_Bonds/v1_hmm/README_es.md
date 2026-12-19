# v1 — reparto de koff / kdig y N en test

La v1 **no cambia el HMM** de la v0 (ver `../v0_hmm/README_es.md`): mismo modelo, mismo ajuste,
misma decodificación (mediana) y misma calibración. Cambia dos decisiones que la v0 tomaba a ciegas:

| | v0 | v1 |
|---|---|---|
| reparto de koff + kdig | kdig = 54,8 % de la suma en todas las películas | kdig = 0 en las condiciones sin digestión (C04, C12); 64,0 % en el resto |
| N en test | 6 en todas | 18 en las 10 películas que parecen de C01 o C03; 6 en el resto |

Las dos dependen de **reconocer de qué condición viene cada película de test**, que no trae `condition_id`.

Archivos:

| archivo | qué hace |
|---|---|
| `clasificar.py` | rasgos por película, clasificador de condiciones, validación y decisión de kdig = 0 y N en test |
| `armar_v1.py` | puntúa con `score.py` en los ejemplos y escribe `submission/` (reutiliza `../v0_hmm/armar_v0.py`) |
| `resultados/` | entrega y tablas intermedias (ver §6) |

---

## 1. Por qué hacía falta

- **koff y kdig no se distinguen en una trayectoria**: los dos sueltan un enlace con la misma
  tasa por enlace. El HMM solo mide la suma, y la mide bien (error log10 dejando una fuera: 0,095).
  Todo el error de koff y kdig de la v0 venía del reparto fijo.
- La firma de kdig es colectiva (agotamiento de LPS, menos aterrizajes con el tiempo). La probamos
  y **no funcionó**: la caída de aterrizajes salió mayor en la película con kdig = 0 (FZKVZK) que en
  las que digieren, con errores del tamaño de la señal; queda dominada por `label_fraction`.
- En cambio, en los ejemplos la película de **C12 tiene kdig = 0** (FZKVZK en `kinetics.csv`;
  BWPU3Z es de la misma condición). En `conditions.csv`, C04, C09 y C12 son **idénticas** (9NA,
  N = 6, mismas concentraciones, dt y ruido): lo que cambia entre ellas son las constantes ocultas.
  En data/, C04 y C12 se comportan igual y distinto de C09: la suma koff + kdig cruda es unas
  4 veces menor (mediana 0,0023 y 0,0024 frente a 0,0097) y el 65–85 % de las trazas sigue viva al
  final de la película (19 % en C09). Es justo lo que produce quitar la digestión, así que C04 se
  trata igual que C12.
- Con un error simétrico en log10, poner kdig = 0 cuando la verdad es 0,0112 cuesta ~1,5 y
  viceversa; por eso el umbral natural de probabilidad es 0,5.

## 2. Rasgos por película (`clasificar.py`)

21 rasgos, los mismos para data/, test y ejemplos (tabla completa en `resultados/rasgos.csv`):

- **14 medidos directamente en las trayectorias**, sin modelo: ritmo de aterrizaje y número de
  trazas (divididos por `label_fraction`), duración mediana de las trazas, fracción de trazas vivas
  al final, varianza de los primeros pasos (k ≈ 1) y cociente con la de pasos tardíos, cuantiles
  10/50/90 del desplazamiento cuadrático, covarianza de pasos consecutivos (ruido de localización),
  partículas visibles en los últimos 300 s, cociente de aterrizajes tardíos/tempranos,
  `label_fraction` y log(dt).
- **7 del HMM con N = 6** (para que sean comparables entre películas con N distinto; las 10
  películas de data/ con N = 18 se reajustaron con N = 6 solo para esto): log kon_c,
  log(koff + kdig), log D_anchor, log off, π(k=1), fracción de posiciones con k = 6 y k medio.

## 3. Clasificador

- **Bosque aleatorio** (`RandomForestClassifier` de scikit-learn) de 15 clases entrenado con las
  75 películas de data/ y su `condition_id`. Es lo único de la solución que se entrena con muchas
  películas; aprende **condiciones**, no constantes (en data/ no hay constantes verdaderas).
- **5 películas por condición en test**: test calca a data/ (tiene exactamente 5 películas con
  dt = 0,2 s y 5 con dt = 5 s), así que las probabilidades de test se reescalan (Sinkhorn) para que
  cada condición sume 5. Se promedian 5 semillas de 2000 árboles.
- **kdig = 0** si P(C04) + P(C12) > 0,5.

Validación:

| prueba | resultado |
|---|---|
| condición exacta, data/ dejando una fuera | 78,7 % (59/75) |
| grupo kdig = 0 (C04/C12 frente al resto), data/ dejando una fuera | **98,7 %** (falla OJQYV0, de C08) |
| 6 ejemplos (no vistos al entrenar) | grupo kdig = 0 correcto en 6/6; condición exacta 5/6 (8PXAOX, C09, sale C05) |

En test salen **8 películas con kdig = 0**: 7 claras (P de 0,78 a 0,93) y KC844L al límite
(0,51). 76I9VS (0,47) queda fuera por poco. Ver `resultados/clasificacion_test.csv`.

## 4. N en test

Se ajustaron **todas** las películas de data/ y test también con N = 18
(`correr.py --N-forzado 18`, abajo). Se combinan dos señales:

1. **Ganancia de verosimilitud** del HMM con N = 18 frente a N = 6, por cada 1000 filas.
   En data/: N = 18 verdadero → +0,10 a +1,27 (mediana 0,38); N = 6 verdadero → −1,21 a +0,32
   (mediana −0,01). Se solapan entre 0,10 y 0,32.
2. **Probabilidad del clasificador** de C01 o C03.

Una regresión logística con las dos (entrenada en data/, con la probabilidad del clasificador
calculada dejando una fuera) da una probabilidad por película; en test se toman las **10 más
probables** (2 condiciones × 5 películas).

| regla, data/ dejando una fuera, 10 más probables | acierto | fallos |
|---|---|---|
| solo verosimilitud | 89,3 % | 8 |
| solo clasificador | 97,3 % | QOEI1F (C04), ZHC6P8 (C03) |
| las dos | 97,3 % | QOEI1F (C04), ZHC6P8 (C03) |

En data/ la verosimilitud no añade aciertos al clasificador, pero en test las dos coinciden en
las 6 más claras y ayuda a ordenar las dudosas. Las 10 elegidas: 5NQ9ZN, 7TU8DK, 76INFX, Z43JAC,
CE0VRB, 7WTZRV, 1MFN9H, 7LXU2J, YNOFL6, UA9KNA (probabilidad 0,80 a 1,00). La siguiente,
O8V6S8 (0,68), queda fuera; si test no tuviera exactamente 10, sería la primera en entrar.

En esas 10 películas, bonds y constantes salen del ajuste con N = 18; los bonds llegan hasta 14.

## 5. Resultados con `score.py` (ejemplos)

Bonds: **sin cambio** (los 3 ejemplos son N = 6): acierto exacto **0,4807**, MAE **0,5958**.

Constantes en `examples_kinetics`, error medio |log10|, calibración dejando una fuera:

| | kon | koff | kdig | D_anchor |
|---|---|---|---|---|
| v0 | 0,141 | 0,290 | 0,707 | 0,046 |
| v1 optimista | 0,141 | **0,167** | **0,031** | 0,046 |
| v1 estricto | 0,141 | 0,342 | 0,510 | 0,046 |
| baseline: mediana constante de los ejemplos | 0,137 | 0,168 | 0,685 | 0,074 |

**Ojo con kdig**: hay **un solo ejemplo con kdig = 0** (FZKVZK), y de él sale la regla.

- *Optimista*: la regla y la fracción salen de los 3 ejemplos. Es lo que pasaría con las películas
  de C12 de test **si la regla es cierta**.
- *Estricto*: si se esconde FZKVZK no queda nada que diga que C12 tiene kdig = 0, así que esa
  película vuelve a costar 1,47. La mejora frente a la v0 viene solo de la fracción 64 % frente a 55 %.

Lo que está validado es la **clasificación** (98,7 % en data/, 6/6 en los ejemplos). Lo que es una
**apuesta** es que todas las películas de C12 tengan kdig = 0, y más aún que las de C04 también
(no hay ningún ejemplo de C04). La apuesta es razonable: dentro de una condición las constantes
estimadas varían un 7–25 %.

Coherencia (medianas de la entrega, data/ frente a test):

| grupo | kon data / test | koff data / test | D_anchor data / test |
|---|---|---|---|
| N = 18 | 0,0045 / 0,0053 | 0,0044 / 0,0046 | 0,571 / 0,577 |
| kdig = 0 | 0,0056 / 0,0054 | 0,0033 / 0,0038 | 0,496 / 0,528 |
| resto | 0,0116 / 0,0114 | 0,0048 / 0,0049 | 0,477 / 0,496 |

Los grupos elegidos en test se parecen a los de data/ con condición conocida.

## 6. Resultados (`resultados/`)

| archivo | contenido |
|---|---|
| `params_data.csv`, `params_test.csv` | constantes entregadas + `n_binders` |
| `bonds_test.zip` (en `../results_data/v1_hmm/`) | `bonds/<movie_id>.csv` de test (cambian las 10 películas con N = 18). **Los bonds de data/ son idénticos a la v0**: `../results_data/v0_hmm/bonds_data.zip` |
| `clasificacion_test.csv` | por película de test: P(kdig = 0), P(N = 18) del clasificador, ganancia de verosimilitud, probabilidad combinada, N y kdig0 elegidos |
| `clasificacion_ejemplos.csv` | lo mismo para los 6 ejemplos, con su condición verdadera |
| `validacion_clasificador.json` | validación dejando una fuera, matriz de confusión, distribución de la ganancia de verosimilitud |
| `rasgos.csv` | los 21 rasgos de las 156 películas |
| `estimaciones_crudas_N18.csv` | ajuste con N = 18 de las 150 películas, sin calibrar |
| `resumen_v1.json` | factores, fracción de kdig y puntuaciones |

Entrega verificada: 150 archivos de bonds, 56 212 606 filas (igual que los parquet), bonds en
[1, N], ningún NaN; 10 películas con N = 18 y 5 sin calibrar tasas (dt = 0,2 s) en cada conjunto;
kdig = 0 en 10 películas de data/ y 8 de test.

## 7. Cómo correrlo

Requisitos: lo de la v0 más `scikit-learn`.

```bash
export P1_DATOS=/ruta/a/Phage_tracking_kinetics_hackaton/public
cd v0_hmm                                                  # 1. ajustes
python3 correr.py data --N-forzado 18 --salida ../salidas/v1_N18
python3 correr.py test --N-forzado 18 --salida ../salidas/v1_N18
python3 correr.py data --N-forzado 6  --salida ../salidas/v0_N6   # solo hacen falta las 10 de C01/C03
cd ../v1_hmm
python3 clasificar.py                                      # 2. ~10 min en 14 núcleos
python3 armar_v1.py                                        # 3. escribe ../submission_v1/
```

Se supone que `../salidas/v0` tiene ya los ajustes de la v0 (data, test y ejemplos).

## 8. Qué revisar (lista para el equipo)

1. ¿Estamos de acuerdo con la apuesta «C04 y C12 → kdig = 0»? Es lo que más mueve el resultado.
2. Las dudosas: KC844L (kdig = 0 con P = 0,51), 76I9VS (P = 0,47) y O8V6S8 (11.ª en N = 18).
3. La fracción 64 % sale de **dos** películas (55 % y 73 %); con más condiciones podría ser otra.
4. Calibración: los factores salen de películas con N = 6 y dt = 1 s y se aplican también a N = 18.
5. Sigue pendiente de la v0: el EM no es monótono, `off` raro con dt ≠ 1 s, y c(t) no modelado.
