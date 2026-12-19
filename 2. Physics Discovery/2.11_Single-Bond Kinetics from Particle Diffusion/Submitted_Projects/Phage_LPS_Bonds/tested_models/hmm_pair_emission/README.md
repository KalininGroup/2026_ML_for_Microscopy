# v3: v2 + emisión por par de estados (paso 3 de la etapa 1)

**Estado:** código listo y probado en pequeño; **falta correrlo completo y validarlo** (instrucciones abajo,
pensadas para una máquina con muchos núcleos). Nada de `v2_hmm/` ni de sus `resultados/` se modificó.

## 1. Qué cambia respecto a la v2

Solo la emisión. En v2, el paso t → t+1 se emite con la varianza del estado de la fila t, `v(k_t)`. En v3 se
emite con la del **par** (k_t, k_t+1):

| caso | varianza por coordenada |
|---|---|
| k no cambia (i = j) | `v(i)` (igual que v2) |
| k cambia (i ≠ j) | `(1 − mezcla)·v(i) + mezcla·v(j)`; con `mezcla = 0,5`, promedio 50/50 |

con `v(k) = 2·D_anchor·e·dt·s/k + off`. **Por qué:** en el diagnóstico (`notas/contexto_etapa1.md`, §6) la
única falla de especificación fue que, en los ~5 % de pasos donde k cambia, la mezcla 50/50 da mejor
verosimilitud que `v(k_t)` (+0,01 a +0,02 por paso en las 3 películas con verdad). Con dt = 5 s, `off` sube a
0,14–0,32 porque absorbe esa varianza; la mezcla debería bajarlo y acercar `kon_c` al oráculo.

Consecuencias en el algoritmo (`hmm_v3.py`): la emisión pasa a la transición (`al_{t+1}(j) = Σ_i al_t(i) A(i,j) E_t(i,j)`;
la última fila no emite), `xi_t(i,j)` incluye la emisión, y el paso M de `D_anchor` y `off` acumula
`W` y `R` por (s, q, i, j). Tasas, π, `sigma_D`, SQUAREM y decodificación (mediana de la posterior): como en v2.
`mezcla = 0` reproduce la v2 **exactamente** (ver §3).

**Coste:** cada paso E es ~2× más lento que el de v2 (matriz N×N por fila y escala). Con N = 18, 324 valores por
fila y escala, ~70 MB por traza de 3000 filas; los xi se acumulan en bloques de 256 filas.

## 2. Archivos

| archivo | qué hace |
|---|---|
| `hmm_v3.py` | el HMM con emisión por par; una película. Reutiliza `../v2_hmm/hmm_v2.py` (rejilla, prior, arranque, SQUAREM) |
| `correr_v3.py` | lanza las películas en paralelo, una por proceso; reanudable; `--previo` y `--mezcla` |
| `armar_v3.py` | puntúa los ejemplos y escribe `submission_v3/` (envuelve `armar_v2.py` con otros valores por defecto) |
| `comparar_v2_v3.py` | bonds con IC bootstrap y diferencia pareada v3 − v2, acierto por k, parámetros v2 → v3 |
| `prueba_noregresion.py` | con `mezcla = 0` la v3 debe dar lo mismo que la v2 (verosimilitud, estadísticos, bonds) |
| `prueba_submuestreo.py` | dt = 5 s con los ejemplos submuestreados (verdad conocida) |
| `prueba_sintetica.py` | datos simulados sin mezcla (N = 18, dt = 0,2 y 5 s): no debe romperse |

**Nunca se lee la columna `bonds` en el ajuste**; solo se usa para puntuar (`comparar_v2_v3.py`, `armar_v3.py`).

## 3. Verificación y resultados ya obtenidos (portátil, 16 dic 2026)

**No regresión** (`prueba_noregresion.py`, 60 trazas de 8PXAOX): con `mezcla = 0` la LL coincide con la de v2
hasta 2·10⁻¹⁶ (relativo), los estadísticos X, E, π, W, R hasta 10⁻¹² y los bonds son idénticos.

**Los 6 ejemplos, mezcla 0,5, arranque desde v2** (`salidas/v3/`; 94 s en total, las 6 convergen en 3–7 vueltas):

| | v2 | v3 | diferencia pareada |
|---|---|---|---|
| bonds exacto | 0,5504 | 0,5514 | **+0,0011** (IC95 +0,0008 a +0,0014) |
| bonds MAE | 0,4874 | 0,4857 | −0,0017 (IC95 0,0014 a 0,0020) |
| factores de calibración kon / suma / D | 1,179 / 1,111 / 1,219 | 1,169 / 1,104 / 1,217 | |
| kon (|log10| LOO, optimista) | 0,0237 | 0,0194 | |
| kon_c 8PXAOX (oráculo 0,01778) | 0,01420 | 0,01446 | |
| off 8PXAOX (oráculo 0,0347) | 0,0381 | 0,0376 | |

**Lectura:** la mejora es real en sentido estadístico (el IC pareado no incluye 0) pero **diez veces menor que
lo esperado (+0,5 a +2 puntos)** y no cierra el hueco de kon con el oráculo. Con dt = 1 s la mezcla casi no
importa; donde debería notarse es dt = 5 s y dt = 0,2 s (`prueba_submuestreo.py`, pendiente). Decidir con eso.

## 4. Cómo correrlo (máquina con muchos núcleos)

Requisitos: los de la v2 (numpy, pandas, scipy, pyarrow, scikit-learn). CPU, sin GPU. Un proceso por película;
hilos de BLAS fijados a 1 en `correr_v3.py`.

Entradas esperadas bajo `salidas/` (como en la v2): `v0/` y `v1_N18/` (arranque), `v1/clasificacion_test.csv`
(N y kdig = 0 en test) y `v1/clasificacion_ejemplos.csv`. Opcional: `salidas/v2/` (los ajustes de la v2; con ellos
acorta las vueltas). Sin ellos, `correr_v3.py` avisa y arranca en frío.

```bash
export P1_DATOS=/ruta/a/Phage_tracking_kinetics_hackaton/public

# A. Verificación rápida (segundos)
python3 -I v3_hmm/prueba_noregresion.py

# B. Los 6 ejemplos (en 6 núcleos, ~10-15 min con --previo salidas/v2)
python3 -I v3_hmm/correr_v3.py examples_bonds examples_kinetics --procs 6 --previo salidas/v2
python3 -I v3_hmm/comparar_v2_v3.py --boot 500          # bonds v3 vs v2 con IC pareado
python3 -I v3_hmm/armar_v3.py --solo-evaluar             # constantes (calibración dejando una fuera)

# C. dt = 5 s y prueba sintética (no deben empeorar)
python3 -I v3_hmm/prueba_submuestreo.py --salida salidas/sub5m
python3 -I v3_hmm/prueba_sintetica.py /tmp/p1v3

# D. SOLO si B y C pasan la regla de aceptación: las 156 películas
python3 -I v3_hmm/correr_v3.py --procs 76 --previo salidas/v2
python3 -I v3_hmm/armar_v3.py --calibrar-fino                       # escribe submission_v3/
```

**Tiempo esperado:** la v2 tardó 14 min en 76 núcleos (826 s la más lenta). Medido en un paso E: la v3 cuesta
~1,5× la v2 con N = 6 y **~5× con N = 18** (matriz N×N por fila y escala). Arrancando de v2 las vueltas bajan
(33 → 7 en 8PXAOX), así que en los ejemplos (N = 6) la v3 fue 2,5× MÁS RÁPIDA que la v2 desde v0. Estimación
para las 156 películas en 76 núcleos: 20–40 min con `--previo salidas/v2`, 1–1,5 h sin él (dominan las 20 de
N = 18). Memoria: ~0,4 GB por proceso con N = 18 y trazas de 3500 filas; ~1,2 GB con una traza de 15 000 filas.
Reanudable: si se corta, repetir el mismo comando.

## 5. Regla de aceptación (`notas/contexto_etapa1.md`, §8)

Aceptar v3 como entrega solo si: (1) bonds exacto mejora **fuera del IC bootstrap** (la diferencia pareada de
`comparar_v2_v3.py` con IC95 > 0); (2) no empeora en dt = 5 s (v2: 0,427 exacto, MAE 0,678) ni en la prueba
sintética; (3) `kon_c` queda más cerca del oráculo (×1,16 por encima de v2) y `off` baja. Referencia v2 en los
ejemplos: exacto 0,5504, MAE 0,4874 (IC 0,544–0,558); oráculo 0,560. Esperado: +0,5 a +2 puntos. Si la mejora es
marginal, documentarlo y quedarse con v2 (la entrega de v2 ya está en `../v2_hmm/resultados/`).

## 6. Qué NO cubre

Variación de tasas por partícula (paso 4), reentrenar N / condición en test (paso 5) y las dudas del organizador
(§7 de las notas) siguen pendientes y son independientes de este cambio.
