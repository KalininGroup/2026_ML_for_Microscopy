# v4: resultados del entrenamiento (30 000 simulaciones)

Ejecutado el 16 dic 2026 con el código de esta rama (commit `da7ed44`, simulador ya corregido).
Las simulaciones se generaron en el clúster: 30 000 en 2 h 02 min con 120 núcleos, **0 fallos**.

## Qué hay en esta carpeta

| fichero | qué es |
|---|---|
| `modelo/npe.pkl` | la posterior del NPE entrenada (sbi, flujo NSF, 41 componentes) |
| `modelo/clasificador.pkl` | el detector de `kdig = 0` (gradient boosting calibrado) |
| `modelo/norma.json` | normalización de las entradas |
| `modelo/validacion.json` | métricas en las 3 600 simulaciones apartadas |
| `modelo/validacion_filas.csv` | una fila por simulación de validación |
| `modelo/comparacion_v1_v4.json` | la tabla de abajo, en bruto |
| `sims/sims_v4_30000.npz` | las 30 000 simulaciones ya resumidas: `X` (30 000 × 41), `T` (verdad), condición, `c_final`, `N`, `dt` |

El `.npz` evita tener que volver a simular: son 4,9 MB frente a 3,7 GB de los json crudos, y permite
reentrenar en unos 4 minutos en un portátil.

## Validación (error medio |log10|, métrica oficial)

Primero se entrenó con 13 992 simulaciones y después con las 30 000 completas. **Las cifras no se
mueven**, así que el límite no es el tamaño del conjunto de entrenamiento:

| | 13 992 | 30 000 |
|---|---|---|
| acierto de `kdig = 0` | 0,730 | 0,732 |
| `koff` | 0,225 | 0,222 |
| `kdig` | 0,560 | 0,554 |
| cobertura del intervalo 90 % de `f` | 0,888 | 0,883 |

Comparado con el reparto de la v1, sobre las mismas simulaciones apartadas:

| reparto `koff` / `kdig` | `koff` | `kdig` | acierta `kdig = 0` |
|---|---|---|---|
| `f = 0,64` fijo a secas | 0,343 | 0,765 | — |
| v1 (detector de cero + `f = 0,64`) | **0,208** | **0,181** | 0,987 |
| v4 NPE | 0,222 | 0,554 | 0,732 |

En `koff` empatan. En `kdig` el NPE va unas tres veces peor, y la causa está en la última columna:
el detector de la v1 acierta el cero el 98,7 % de las veces y el de la v4 el 73,2 %.

(Las tres primeras columnas salen de `validacion.json`, sobre las 3 600 simulaciones apartadas. Un
cálculo independiente sobre las 30 000 da 0,343 / 0,750 y 0,216 / 0,185: lo mismo dentro del ruido
de muestreo.)

Por grupos, el reparto fijo gana al NPE en todos los grupos con `kdig > 0`. Donde el NPE sí aporta
es en `koff` cuando `kdig = 0` de verdad (0,105 frente a 0,435), pero ahí su `kdig` se va a 1,009
precisamente por los ceros que no detecta.

Con esto **no se cumple la regla de aceptación de la §6 del `CONTEXTO.md`**, así que la entrega del
reto se queda con la v2 (HMM) más el reparto de la v1.

## Una pega metodológica

El simulador está bien: `comprobar.py` pasa con las 30 000 (ninguna componente con más del 10 % de
las películas reales fuera, ningún |z| medio > 1).

Pero el resumen de las simulaciones y el de las películas reales no se calculan desde el mismo sitio.
En `correr.py` (línea 135) el EM de cada simulación **arranca en los parámetros verdaderos** divididos
por los factores de calibración, y da 3 pasos. Medido sobre las 30 000:

- **0 de 30 000 convergieron**;
- el EM se aleja del arranque **0,014–0,017 dex**, mientras que la distancia a la verdad es
  **0,047–0,084 dex**: es decir, se queda prácticamente donde lo ponen.

En películas reales, en cambio, el arranque es el ajuste de la v2 ya convergido, que lleva su propio
error y su dispersión. El resultado es que el vector de entrada que la red ve en entrenamiento es
sistemáticamente **más limpio** que el que vería al aplicarse. Eso juega a favor del NPE en su propia
validación, y aun así pierde contra una regla fija de un solo número.

Si se retoma, el camino no es generar más simulaciones, sino que el arranque del EM en las
simulaciones tenga la misma dispersión que en los datos reales, o dejarlo converger.

## Segunda lectura (17 dic): películas reales, variantes y qué no probar

Añadido después de reentrenar en local desde el `.npz` (`entrenar.py --npz ... --modelo v4_hmm/modelo_local`, 5 min 53 s en CPU,
sin GPU; reproduce lo de arriba: acierto de cero 0,731, koff 0,221, kdig 0,554) y de correr por primera vez
`aplicar.py --sin-entrega` sobre las películas reales.

### Aclaración sobre la tabla de v1 de arriba

El «v1 (detector de cero + f = 0,64)» de las simulaciones (koff 0,208, kdig 0,181) es un **oráculo**: en
`entrenar.py` se calcula suponiendo que el cero se detecta siempre bien (`koff_v1ideal`, `kdig_v1ideal`). El 98,7 % de
acierto es del clasificador de condiciones de v1 sobre las películas **reales**, no sobre simulaciones. Contra reglas
que no conocen el cero, el NPE gana (suma de errores koff + kdig: NPE 0,775; f = 0,30 fijo 0,952; f = 0,64 fijo 1,108).
Lo que mide el oráculo es cuánto vale conocer el cero (0,330 con la mediana de f).

### Películas reales con constantes conocidas (`aplicar.py`, modelo local)

| película | f verdadero | f que decide el NPE | P(kdig = 0) | error koff / kdig del NPE |
|---|---|---|---|---|
| SAUJ7P | 0,55 | 0,33 | 0,26 | 0,17 / 0,22 |
| FZKVZK (kdig = 0) | 0 | 0,35 | 0,34 | 0,18 / **1,18** |
| X6BIQ3 | 0,73 | **0** | 0,51 | 0,56 / **1,90** |

Error medio del reparto (suma tomada de v2): NPE koff 0,305, kdig **1,10**; v1 koff 0,074, kdig 0,042. La cifra de v1 es
optimista (su regla «C12 → kdig = 0» sale de estos mismos ejemplos; en la evaluación estricta su kdig es ~0,55), pero el
NPE sigue siendo peor y **falla justo en el cero**: no lo detecta en FZKVZK y lo declara en X6BIQ3.
kon, suma y D_anchor del NPE salen bien (SAUJ7P: kon 0,0159 frente a 0,0169 real; D 0,646 frente a 0,668).

Por condición (data/ y ejemplos, mediana de las películas): con agotamiento fuerte (C01, C02, C08, C13) `P(kdig = 0)` ≈ 0 y
f entre 0,56 y 0,71, coherente con que digieren. En C04 y C12, donde v1 apuesta por cero, el NPE da `P(kdig = 0)` 0,25 y
0,39 (f = 0,475 y 0,19): solo C12 sale algo más bajo que las demás. Dispersión grande entre réplicas (C06: f de 0 a 0,62).
En test el NPE da kdig = 0 en 4 películas (v1: 8). La regla de `rel_lps_conc` de `aplicar.py` acierta el 96 % en data/.
**No se cumplen los criterios 2 y 3 de §6 del `CONTEXTO.md`**: la entrega sigue siendo v2 + reparto de v1.

### Qué hace el NPE cuando kdig > 0 (2 482 simulaciones de validación)

| | NPE | f = 0,64 fijo |
|---|---|---|
| koff | **0,277** | 0,302 |
| kdig | 0,357 | **0,263** |
| kdig, sin contar falsas alarmas | 0,274 | **0,244** |

Sí aprende algo de f (correlación con el f verdadero 0,39; error absoluto 0,21 frente a 0,24 de f = 0,5 constante), pero
solo cuando el LPS cae más de ~3 %: correlación 0,15 con caída < 3 %, 0,44–0,48 con caída mayor. Lo que arruina kdig son
las **falsas alarmas**: en el 7,2 % de las películas con kdig > 0 decide «cero», con error 1,42 cada una.
kon, suma y D_anchor en simulación: 0,014 / 0,011 / 0,011.

### Resultado negativo: cambiar la regla de decisión del cero no ayuda

Probado sobre las 3 600 simulaciones de validación (`modelo_local/validacion_filas.csv`; suma de errores koff + kdig):

| regla | koff | kdig | suma |
|---|---|---|---|
| **decisión actual (pérdida esperada con P(cero) y la posterior de f)** | 0,221 | 0,554 | **0,775** |
| nunca cero, f = mediana del NPE | 0,241 | 0,644 | 0,885 |
| cero si P > 0,5, si no la mediana | 0,236 | 0,580 | 0,816 |
| cero si P > 0,8, si no la mediana | 0,241 | 0,631 | 0,872 |
| f = 0,30 fijo / f = 0,64 fijo | 0,262 / 0,343 | 0,690 / 0,764 | 0,952 / 1,108 |
| oráculo del cero + mediana de f | 0,177 | 0,153 | 0,330 |

La decisión actual ya es la mejor que no usa el oráculo: sube o baja el umbral, o nunca decir cero, solo empeora. Lo que
falta (0,775 → 0,330) es el coste de **no saber cuándo kdig es cero**, y eso no se arregla con la regla de decisión.
Tampoco ayuda cambiar el resumen para «distinguir cómo se perdió un enlace»: en una trayectoria suelta por koff y por
kdig son eventos idénticos; la única diferencia es colectiva (la caída de LPS) y ya está en la entrada.
Más simulaciones tampoco (13 992 frente a 30 000: mismas cifras).

### Qué se podría probar (dos opciones; ninguna promete mejora)

**Opción 1. Híbrido: el cero lo decide v1, el reparto lo decide el NPE.**
- Qué: `kdig = 0` en las películas que v1 marca como cero (`salidas/v1/clasificacion_test.csv`, columna `kdig0`; en data/ las
  condiciones C04 y C12); en el resto, `f` = mediana del NPE (`f_mediana` de `v4_hmm/resultados/reparto_npe.csv`) en vez de 0,64.
- Por qué: elimina las falsas alarmas y aprovecha lo que cada método sabe hacer (v1: el cero por la condición; NPE: algo
  de f con agotamiento > 3 %).
- Cómo evaluarlo: no se puede en simulación (v1 no está definido allí). Solo con los 3 ejemplos y la coherencia entre réplicas.
  Con lo medido hasta ahora, sin falsas alarmas el NPE queda igual que 0,64 en simulación (koff 0,282 frente a 0,298; kdig
  0,274 frente a 0,244; suma 0,556 frente a 0,542) y en los ejemplos no lo supera (X6BIQ3: mediana 0,38 frente a 0,73 real).
  **Esperar un resultado neutro**; solo tendría sentido aplicarlo en las condiciones con caída de LPS > ~3 % (C01, C02, C08 y C13), donde el NPE sí se correlaciona con f, y dejar 0,64 en el resto.
- Coste: 1–2 h, solo CPU, con lo que ya hay. Sin riesgo para la entrega actual.

**Opción 2. Arreglar el arranque del EM en las simulaciones y reentrenar** (lo propone también el issue #6).
- Qué: en `correr.py::una_sim` el EM arranca en los parámetros verdaderos con `c_med = (1 + c_final)/2`:
  `th0 = dict(kon_c = kon·c_med/FACT, koff_kdig = suma/FACT, D_anchor = D/FACT, ...)`. Eso (a) deja `l_kon_c`, `l_suma` y `l_D` pegados
  a la verdad (0 de 30 000 convergieron; se mueven 0,014–0,017 dex frente a 0,047–0,084 de error real de v2) y (b) mete
  **información del agotamiento** en la entrada, porque `c_med` depende de cuánto LPS se digirió: una fuga que en las
  películas reales no existe. Propuesta: quitar `c_med`, y arrancar de `verdad × exp(N(0, σ))` con σ ≈ 0,05–0,08 dex (el error de v2
  frente a la verdad), o dejar converger el EM (`max_pasos` alto, más lento).
- Cómo: borrar `salidas/npe/sims/`, regenerar (el `.npz` solo guarda los resúmenes ya calculados; los JSON crudos no están en el
  repo): unas 2 h con 120 núcleos para 30 000 (basta con ~10 000: más simulaciones no mejoraban); repetir `comprobar.py`;
  reentrenar con `entrenar.py` (~6 min) y volver a correr `aplicar.py --sin-entrega`.
- Qué esperar: la validación en simulación **empeorará** (la entrada ya no será artificialmente limpia); lo que se busca es que
  el comportamiento en las películas reales (los 3 ejemplos y las condiciones) se parezca al de la simulación. Mejora de
  koff/kdig reales: no garantizada, y la señal de fondo sigue siendo la misma (caída de LPS < 8 % en el 55 % de los casos).
- Aceptar solo si: en los 3 ejemplos no empeora el reparto de v1 y detecta el cero en FZKVZK sin declararlo en X6BIQ3.

Archivos de esta segunda lectura (sin versionar a fecha 17 dic): `v4_hmm/modelo_local/` (modelo reentrenado aquí),
`v4_hmm/resultados/reparto_npe.csv` y `resumen_v4.json` (salida de `aplicar.py --sin-entrega`) y la opción `--npz` de `entrenar.py`.

## Reproducir

```bash
python3 -I v4_hmm/comprobar.py     # contrasta las simulaciones con las películas reales
python3 -I v4_hmm/entrenar.py      # reentrena desde los JSON de salidas/npe/sims
python3 -I v4_hmm/entrenar.py --npz v4_hmm/sims/sims_v4_30000.npz --modelo v4_hmm/modelo_local   # sin los JSON (~6 min en CPU)
python3 -I v4_hmm/aplicar.py --modelo v4_hmm/modelo_local --sin-entrega   # películas reales
```

Hace falta `torch` y `sbi` (unos 1,1 GB con `python3 -m venv --system-site-packages`).

## Cómo leer las simulaciones

```python
import numpy as np
z = np.load("v4_hmm/sims/sims_v4_30000.npz", allow_pickle=False)

X = z["X"]              # (30000, 41)  el vector de entrada del NPE, en el orden de resumen.NOMBRES
T = z["T"]              # (30000, 4)   la verdad: log kon, log(koff+kdig), f = kdig/(koff+kdig), log D_anchor
nombres = z["nombres"]  # los 41 nombres de las columnas de X
cond = z["cond"]        # condicion de la plantilla (C01..C15)
c_final = z["c_final"]  # concentracion de LPS al final (1 - c_final es el agotamiento)
semilla = z["semilla"]; N = z["N"]; dt = z["dt"]

koff = np.exp(T[:, 1]) * (1 - T[:, 2])
kdig = np.exp(T[:, 1]) * T[:, 2]
print(X.shape, (kdig == 0).mean())      # (30000, 41)  0.2997
```

`X` es exactamente lo que devuelve `resumen.vector(...)`, así que se puede entrenar directamente sin
pasar por `cargar_sims` ni por los json. Para reentrenar con otra arquitectura basta sustituir la
llamada a `cargar_sims` de `entrenar.py` por esta carga.

Y para leer la validación del modelo que ya está entrenado:

```python
import json
v = json.load(open("v4_hmm/modelo/validacion.json"))
print(v["acierto_cero"], v["error"])     # metricas globales
print(v["por_grupo"])                    # desglose por agotamiento y por kdig = 0
```

`modelo/validacion_filas.csv` tiene una fila por simulación de validación, con la `f` verdadera, la
`P(kdig = 0)` que dio el clasificador, la mediana y el intervalo del NPE, y los errores de cada
variante del reparto. Es el fichero para mirar dónde falla caso a caso.
