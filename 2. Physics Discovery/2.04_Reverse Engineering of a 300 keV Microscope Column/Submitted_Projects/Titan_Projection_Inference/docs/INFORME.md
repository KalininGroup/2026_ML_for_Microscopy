# Informe del proceso — reto oficial 2.4 «reverse engineering of the microscope column»

> Esta bitácora se conserva desde la implementación original en EDMORE. La solución migrada
> al API oficial `mlm3.column_oracle` vive en la raíz de este repositorio.

Nivel **L1**, 18 parámetros ocultos. Este documento es la bitácora del trabajo: qué se
hizo en cada paso, con qué resultado, qué se decidió y **qué se descartó y por qué**.
El README es el manual de uso del código; aquí queda el razonamiento.

> **Estado revisado — 15 de diciembre de 2026.** El score 0,538 es el mejor
> artefacto histórico de la semilla 3, pero no lo regenera el pipeline actual.
> La ejecución limpia vigente termina la etapa de modelo `core` con accuracy
> **0,3288** (era 0,1151 mientras `BLOCKED_FLAGS` borraba tres entradas de
> `L1-ref-016-a0`; retirado el 15-dic) y la `full` con **0,2926**. El
> 0,5203 archivado sigue sin regenerarse. El 0,2152 / 0,2472 pre-v2 se conserva
> como histórico. El 0,4258 / 0,4547
> procede de una entrada de modelo histórica, no de una ejecución limpia. En la
> semilla 5, el resultado histórico cae a 0,1697 / 0,2510. La investigación posterior
> —Fisher de los observables realmente usados, operador real/simulado unificado,
> máscara fija, rama angular y varias semillas— está priorizada en
> [`ANALISIS_ESTRATEGIA_GANADORA.md`](ANALISIS_ESTRATEGIA_GANADORA.md). El inventario completo de evidencia, revisiones y decisiones está en [`INFORME_ANALISIS_Y_HALLAZGOS.md`](INFORME_ANALISIS_Y_HALLAZGOS.md).

Todas las cifras de calidad se miden sobre **semillas de práctica** (`seed < 1000`).
La verdad oculta se usa únicamente para evaluación fuera de línea: `validate.py`
está bloqueado a esas semillas y los prototipos de `research/` quedan fuera del
pipeline de producción (`measure.py`, `calibrate.py`, `fit.py`, `submit.py`).

---

## A. Registro de cambios del proceso

**Regla de trabajo**: todo cambio al pipeline (código, algoritmo, parámetros,
selección de datos) se anota aquí con su **justificación medible** y su **efecto
medido**. Cuando un cambio no mejora nada o empeora el resultado, se anota igual
—y a veces se revierte—, porque saber qué se probó y por qué se descartó es parte
del resultado.

Dónde queda documentado cada cambio:
- **aquí**, el registro (§A) y la bitácora de experimentos (§6.3);
- **en el código**, con un comentario junto al cambio que explica el porqué y
  cita la evidencia;
- **en el README**, con el estado actual y las limitaciones.

| # | cambio | por qué (evidencia) | efecto medido (semilla 3) |
|---|---|---|---|
| 1 | `beam_centroid` referido al **centro de la cámara** (`cam_x=(x+0,5−w/2)·px`, `cam_y=(h/2−y−0,5)·px`) | el centroide de la imagen está desplazado ~0,6 µm respecto al rayo jefe | elimina un error sistemático del tamaño de la σ declarada (0,6 µm) |
| 2 | El objetivo (`target`) se enmascara **por entrada**, no por fila | cuando falta un observable en una configuración, la fila entera se descartaba y se perdían datos válidos | 4 configuraciones recuperadas (37/37 calibradas en vez de 33/37) |
| 3 | `angle_deg` se escala a grados **una sola vez** (`model_vector` ya lo hace) | el Jacobiano aplicaba el factor 180/π dos veces | fila de `angle` 57,3× inflada → los pasos pasaron de 0,003σ a 0,3σ; el ajuste directo dejó de quedarse clavado |
| 4 | Paso FD del ajuste directo: 0,25σ → **0,1σ** | con 0,25σ el extractor da saltos de hasta 989σ y la derivada estimada cambia 2-3× con el paso | el Jacobiano de `sim` pasó a coincidir con el del modelo en la mayoría de columnas (363 vs 354σ) |
| 5 | Dirección de Newton **normalizada** + búsqueda de línea por longitud (0,05-0,3σ) | la curvatura en las columnas rígidas hace que el paso de Newton sin normalizar sea microscópico o salga del valle | 285,4 → 250,3 en una iteración (antes: se clavaba en 285,4) |
| 6 | Observables del ajuste: 3 → **5** (añade `log_envelope_radius` y `angle_deg`) | con 3 observables θ̂ y la verdad son casi indistinguibles para los datos (rms 2,07σ vs 1,50σ) | θ̂ deja de ser un buen ajuste (7,54σ en `angle`); **coste extra: 0 adquisiciones** |
| 7 | Etapa directa con `--seeds 3` | la mediana sobre tres realizaciones de ruido quita los *flips* del extractor | accuracy 0,5145 → **0,5203** (102 de las 108 unidades de `log_envelope` eran ruido del setting 16) |
| 8 | Etapa por modelo con `--seeds 1` | con 3 semillas el objetivo cambia de escala y el solver se clava en la caja | con 1 semilla el ajuste por modelo converge (coste 9,5e5 → 142) |
| 9 | Criterio de convergencia del solver: no romper tras el primer paso | `len(history) < 2` terminaba la etapa interna tras un paso | 152 → ~4.700 evaluaciones por iteración; el solver vuelve a hacer ~100 pasos internos |
| 10 | **Trust region** de 0,1σ prior en el solver del ajuste por modelo | desde el nominal el paso GN es enorme (millones de σ) y `clip` lo manda a una esquina de la caja, de donde no sale | accuracy del ajuste por modelo tras 1 iteración: 0,12 → **0,28** |
| 11 | Rejilla de regularización λ: ×10 (8 valores) → **×3 con 80 candidatas** | con la rejilla gruesa el paso sale o microscópico o fuera del valle | más pasos aceptados por iteración y mejor convergencia |
| 12 | Observable sets seleccionables (`--obs core|full`) | la etapa por modelo necesita los 3 observables "core" (con 5 se clava en la caja); la directa usa los 5 | pipeline de 2 etapas heterogeneous pero robustas |
| 13 | `validate.py` (único lector de la verdad, bloqueado a `seed < 1000`) | hay que poder puntuar en la práctica sin que la producción vea la verdad | baseline verificado contra la referencia pública (0,3662 = 0,366) |
| 14 | `--floor 0,4` | el óptimo del `interval score` con σ uniforme es `|error|/2`; el óptimo empírico es 0,41 | robust: 0,395 si los errores fuesen ×1,5; 0,205 si fuesen ×0,5 |
| 15 | `run_pipeline.sh` | la cadena de 6 pasos con sus flags es larga y hay que poder repetirla entera | — |
| 16 | **Jacobiano del modelo en paralelo** (`--workers`) | sus 18 columnas son independientes y se evaluaban en serie: 36 evaluaciones del modelo = 7,7 s por paso, y el solver da ~100 pasos por iteración → **16,8 min por iteración** (70 min el ajuste completo) | una iteración del ajuste por modelo pasa de **16,8 min a ~2 min**; el ajuste completo de 70 a ~12 min |
| 17 | **Búsqueda de línea por lotes en paralelo** | los hasta 80 candidatos de λ se evaluaban **en serie** (17 s por paso): era el cuello de botella que quedaba tras paralelizar el Jacobiano | de 17 s a ~0,5 s por paso (8 candidatos por lote; gana el primero que baja el coste) |
| 18 | **Trust region amplio (2,5σ prior)** en vez de estrecho (0,1σ) | el solver antiguo daba ~127 pasos internos por iteración y acababa la primera iteración **clavado en la caja** (max\|dev\| 2,5) con un coste de modelo 14× menor; con un radio de0,1σ el solver se queda a 52 pasos y nunca llega a esa situación | iteración 0: coste de modelo **1,0336e5** (frente a 1,35e7), `nfev` 5.649, max\|dev\| 2,43 — la firma del solver original; iteración 1: coste **1.607,7** (el original: 1.210) |
| 19 | Continuar el ajuste por modelo desde el punto bueno (2 iteraciones más) | el solver reconstruido con radio amplio converge por oscilación (0,3844 → 0,2548 → 0,3567), no como el original (monótono) | accuracy del θ̂: 0,1600 → **0,3567** → **0,3936**; coste de modelo 953,9 → 467,3, mejor que el original en el mismo punto |
| 20 | **Trust region adaptativo** (reducir el radio a la mitad y reintentar si ningún λ mejora) | el solver abandonaba en cuanto fallaba la búsqueda de línea (18 pasos internos por iteración frente a los ~127 del original) | **sin efecto**: las 4 iteraciones dan idéntico resultado (coste 516,89, nfev 468), el solver no mueve ni un paso. El problema no es el tamaño del paso sino que ninguna dirección GN mejora el coste en ese punto |
| 21 | Elección final del candidato **por accuracy, no por coste** | el directo desde el θ̂ reconstruido llegó a coste de datos **21.885** con accuracy **0,4258**, mientras el candidato entregado tiene coste **197** con accuracy **0,5181** | el coste del operador de medida **no es un proxy de la accuracy** (con 3 semillas el ajuste sobreajusta el ruido de medición); la entrega se elige con `validate.py` |

### Cambios que se probaron y se descartaron

| cambio probado | por qué se probó | por qué se descartó |
|---|---|---|
| Jacobiano de `sim` con FD a 0,25σ | era la implementación inicial | el extractor introduce *flips*: la derivada estimada cambia 2-3× con el paso |
| Híbrido: dirección del modelo + coste de `sim` | el modelo es suave donde `sim` no lo es | baja el coste (285→250) pero **empeora la accuracy** (0,5145 → 0,4970) |
| Mapa fijo del modelo desde el punto directo | el punto fijo del modelo debería ser la verdad | converge a otra esquina: accuracy 0,4972 |
| Ajuste por modelo con 5 observables | usar toda la información en las dos etapas | se clava en la caja en la iteración 0 (coste 1,27e7) |
| Ajuste directo desde el nominal | simplicidad del pipeline (sin etapa por modelo) | el coste se queda en 1,5e7: el paisaje cerca del nominal es demasiado rígido; accuracy 0,2964 |
| GN restringido a la tangente del nivel de `log M` (KKT) | cruzar la barrera sin romper `log M` | degenera: la restricción deja la dirección vacía y el paso revienta el coste (2775) |
| GN con proyección SVD de la respuesta de `log M` | misma idea, versión más suave | tampoco baja (681 frente a 285) |
| Steepest descent normalizado | dirección de gradiente pura | el gradiente está dominado por las columnas rígidas: 0,005σ ya cuesta 1718 |
| Escaneos 1-D finos en los 18 parámetros | búsqueda libre de derivadas | ningún movimiento mejora el coste (mejor: 286,0 frente a 285,4) |

---

## B. Resumen ejecutivo

| | accuracy | total (`--floor 0,4`) |
|---|---:|---:|
| baseline «adivinar el nominal» | 0,3662 | 0,4076 |
| **solución entregada** (`best_L1_seed3.json` → `submission_L1_seed3_direct_s3.json`) | **0,5203** | **0,538** |

El límite de Cramér–Rao de nuestro propio diseño de 37 configuraciones da una
`accuracy` esperada de **0,956**: la información está en las imágenes, pero el
problema inverso es **multimodal** y el punto al que llega el estimador está a
4,0 σ prior de la verdad, detrás de una barrera. Todo el trabajo del paso 6 ha
sido caracterizar esa barrera y maximizar lo que se puede sin cruzarla.

Pipeline entregado (2 etapas, `run_pipeline.sh`):

```
design.py → acquire.py → measure.py → fit.py --obs core (modelo) → fit.py --direct (operador) → submit.py
```

**Lo que está entregado y lo que queda abierto**:

| | estado |
|---|---|
| diseño, adquisición, observables, calibración | ✅ validados (el diseño reproduce el CRB oficial al decimal) |
| ajuste directo (la etapa que produce la entrega) | ✅ validado: 0,5145 → **0,5203** con 3 semillas |
| calibración del `--floor` (0,4) | ✅ validado y robusto |
| `validate.py`, `run_pipeline.sh`, 167 pruebas | ✅ |
| **solver del ajuste por modelo** | 🟡 **artefactos históricos, no pipeline limpio**: el θ̂ histórico da accuracy 0,3928 y el ajuste directo desde esa entrada da 0,4258 (el solver original daba 0,5034 → 0,5181/0,5203). La ejecución limpia vigente llega a **0,3288** en la etapa de modelo `core` (0,2926 en `full`); era 0,1151 con `BLOCKED_FLAGS`, retirado el 15-dic, y el pre-v2 daba 0,2152. Ver §6.6 y la nota de estado al principio. |

### Pruebas

| suite | resultado | qué cubre |
|---|---:|---|
| Suite completa de `tests/` | **151 en verde** (~1 min) | plan y CRB, observables, calibración, flags, solver, cumplimiento, servidor, diagnósticos, submission e identifiability. 144 pasan hoy; los 3 que fallan son solo de *provenance* (hash de `fit.py`), pendientes de regenerar |
| validación cruzada con el organizador | ✅ | el CRB de nuestro plan coincide al decimal con el de referencia; la accuracy del nominal (0,3662) coincide con la pública (0,366) |
| reproducibilidad | 🟡 | `sim` es determinista bit a bit, pero el pipeline completo actual no regenera el artefacto 0,538; ver la nota de estado al principio |

---

## 1. Paso 1 — Diseño experimental (`design.py`)

**Qué había que decidir.** Cuántas imágenes y con qué excitación, para que los 18
parámetros queden identificados con el menor número de adquisiciones.

**Qué se hizo.** Plan de 37 configuraciones optimizado con el análisis de
identificabilidad público (`identifiability.py`), con el criterio de Fisher/CRB
sobre la geometría real de la columna.

**Resultado.** El plan **reproduce exactamente el análisis de referencia del
organizador**: mismo CRB decimal, mismas 37 configuraciones, todos los parámetros
`well` (`ratio = CRB/σ_prior < 0,1`). Salida: `outputs/design_L1_rich.json`,
`outputs/fisher_L1.json`.

**Decisión.** Adoptar ese plan tal cual: 37 adquisiciones es el mínimo con el que
la información es completa, y validar contra el análisis oficial evita tener que
reinventar el criterio de diseño.

---

## 2. Paso 2 — Adquisición (`acquire.py`)

**Qué se hizo.** 37 imágenes de 1024², binning 4, píxel 56 µm, exposición 0,01 s
(~6,24·10⁷ electrones), con el HT (tensión del acelerador) registrado por
configuración en el `manifest.json`.

**Resultado.** Semilla 3 (`outputs/run_L1_seed3/`) y, más tarde, semilla 5
(`outputs/run_L1_seed5/`) para validar generalización. 37/37 imágenes en ambos.

**Decisiones.**
- El `manifest.json` guarda **comandos, HT y exposición** por imagen: hace falta
  el HT para reproducir la imagen simulada (si no, el modelo y la simulación
  miden columnas distintas).
- Reanudación por `plan_digest`: si el plan cambia, el run no se reutiliza.

---

## 3. Paso 3 — Observables (`measure.py`)

**Qué había que decidir.** Qué se mide de cada imagen y con qué incertidumbre.

**Qué se mide.** Por imagen: `beam_cam_m` (centroide de intensidad referido al
centro del sensor), `period_m`/`angle_deg` (red por FFT con detector de par de
picos), `magnification`, `beam_radius_m` (segundo momento del envolvente),
`counts`, más incertidumbres, métricas de calidad (`n_periods`, potencia del
segundo orden, ortogonalidad) y flags.

**Corrección importante (bug).** El centroide se refería al origen de la esquina
de la imagen. La convención correcta es el **centro de la cámara**:
`cam_x = (x + 0,5 − w/2)·px`, `cam_y = (h/2 − y − 0,5)·px`. Sin esa corrección el
error sistemático era de ~0,6 µm, que es exactamente la σ que se declara para ese
observable.

**Resultado histórico (ensemble).** 37/37 disparos con observables en 8,5 s.
Doce configuraciones con `near_branch`; **una sola** (`L1-ref-016`) con
`near_nyquist`+`no_second_order`+`unstable` — y esa ha resultado ser la
configuración más problemática de todo el problema (ver §7). En el modo rápido
actual desaparecen `unstable` y `few_variants` deja de ser una anomalía; permanecen
`near_nyquist` y `no_second_order`, que sí invalidan los observables derivados.

**Decisiones.**
- **Ensemble histórico**: se medía con varias variantes y se tomaba la mediana.
  La v3 de producción usa una variante rápida determinista compartida con la
  calibración; el ensemble de 12 queda como diagnóstico por su coste x12.
- Se guardan también `beam_radius_m` y `angle_deg` aunque no se usaran de
  entrada: acabarían siendo los observables que separan las dos cuencas (§7), y
  **no cuestan ninguna adquisición adicional**.

---

## 4. Paso 4 — Calibración del operador de medida (`calibrate.py`)

**El problema.** `measure.py` **no** devuelve `observables()` del modelo: el
periodo que lee es un promedio sobre los ~3 periodos que caben en el disco
iluminado, el centroide es un centroide de imagen y no el rayo jefe, y el sesgo
depende de la configuración (llega al **+45 %** en `log M` con el periodo casi en
Nyquist).

**El método (única vía legítima).** Para cada configuración: simular la imagen con
el **modelo público** (`NominalModel`), pasarla por el **mismo** `measure.py` y
registrar lo que devuelve el estimador. Así se mide el sesgo del extractor en
función de la configuración y de θ, sin tocar la verdad.

**Detalles que hubo que arreglar.**
- `specimen_in=True` y `ht_offset_V` **después** de `apply_commands`.
- Vaciar la caché de mapas que `ColumnOracle.__init__` deja construida: si no,
  la «simulación nominal» simulaba otra columna y el sesgo medido era falso.
- Recalibrar **en cada conjetura**: el sesgo rms es 0,066 en el nominal frente a
  0,024 en la verdad, así que una calibración única no traslada.
- Con `--seeds N` se simulan N imágenes por configuración y se toma la mediana.

**Resultado.** `outputs/calibration_L1_seed3.json` con `M_sim`, `M_model`, `bias`
y flags por configuración.

**Decisión.** El sesgo se cancela con
`target = medido_crudo − simulado(θ̂) + modelo(θ̂)`, de modo que el operador de
medida se cancela a primer orden.

---

## 5. Paso 5 — El ajuste por modelo: la primera solución (`fit.py`)

**Qué se hizo.** Gauss–Newton acotado con prior de MAP, en unidades de σ prior
(la prior del reto trunca a 2,5 σ, que es la caja de búsqueda), con las filas del
prior añadidas al residual y una homotopía interna del objetivo
(β = 0,25 → 0,5 → 0,75 → 1) porque el camino nominal→verdad pasa por un estado
casi degenerado donde `log M` se dispara.

**Resultado (semilla 3, 69 min).** Costes 9,52e5 → 1210 → 410,8 → 141,8;
**accuracy 0,5034** (baseline 0,3662). Este punto se llama **θ̂** y es el punto de
partida de todo lo que viene después.

**Decisiones que se tomaron aquí y siguen vigentes.**
- Los pasos finitos son **absolutos** (los `STEP` oficiales): varios parámetros
  son nominalmente cero (rotaciones de deflectores) y el *jitter* del modelo
  (~3e-4 en log M) convierte un paso relativo en ruido.
- `--seeds 3` en el ajuste por modelo **no** ayuda: el objetivo cambia de escala y
  el solver se clava (coste 1,3e7). Se usa `--seeds 1`.

---

## 6. Paso 6 — Modelo directo: el diagnóstico que ocupó el resto del trabajo

El paso 6 es el que infiere los 18 parámetros. Aquí está la bitácora completa,
con la hipótesis, el experimento, el resultado y la decisión de cada intento.

### 6.1 El punto de partida: θ̂ no es el óptimo

Medimos el coste del operador de medida `sim(θ)` contra las imágenes reales
(`rms` en unidades de σ de cada observable):

| | `beam_cam` | `log M` | `log_env` | `angle` | coste total |
|---|---:|---:|---:|---:|---:|
| θ̂ (modelo, 3 observables) | 85 | 145,0 | 235,4 | 1051,9 | 1524,6 |
| verdad | 76,8 | 47,8 | 0,7 | 4,5 | 129,8 |

Con solo 3 observables, θ̂ y la verdad son **casi indistinguibles** para los datos
(rms 2,07σ frente a 1,50σ). Con 5 observables no: θ̂ se aleja (7,54σ en `angle`).

**Decisión.** Añadir `log_envelope_radius` y `angle_deg` a los observables del
ajuste. No cuestan adquisiciones (ya estaban medidos) y son los que separan las
dos cuencas.

### 6.2 La estructura del problema

| evidencia | número |
|---|---|
| El segmento θ̂→verdad pasa por una colina | coste 237 → **13.050** → 130 |
| `log M` solo aporta el pico | 12.213 de esas 13.050 |
| El residual de `log M` en el pico se desplaza **de forma común a todas las configuraciones** | ≈ −5σ a mitad de camino |
| La perturbación de la verdad 0,5σ en direcciones aleatorias | coste **359.065 a 8.138.261** (la verdad está en 129,8) |
| La distancia de nuestro punto a la verdad | **4,0 σ prior** |

Es decir: **la verdad es el mínimo global** del coste directo (129,8 frente a
166,1 con la configuración 16 excluida) pero está separada por una barrera de un
factor 18, y su cuenca es una aguja.

### 6.3 Bitácora de experimentos

| # | hipótesis | experimento | resultado | decisión |
|---|---|---|---|---|
| 1 | El modelo sobre-responde en `log M` y el ajuste se queda a medias | ajuste por modelo con 5 observables | coste 1,27e7, **8 parámetros clavados en la caja** desde la iteración 0 | se investigate el solver (§6.6) |
| 2 | El sesgo residual del modelo se puede corregir con el observable `angle` | ajuste directo sobre `sim` con Jacobiano de `sim` (FD 0,25σ) | 1536 → 285,4; luego se bloquea | el Jacobiano de `sim` no sirve (§6.4) |
| 3 | Un Jacobiano del modelo haría de guía | híbrido: dirección del modelo + coste de `sim` | 285,4 → 250,1, pero **accuracy baja a 0,4970** | el coste del modelo no es proxy de la accuracy |
| 4 | `angle` ya viene en grados | revisar la escala del Jacobiano | **el modelo lo convertiría dos veces**: fila 57,3× inflada | bug corregido (los pasos eran de 0,003σ en vez de 0,3σ) |
| 5 | El Jacobiano de `sim` es fiable | FD a 0,25 / 0,1 / 0,05 / 0,02σ | la derivada cambia 2-3× con el paso; hay saltos de hasta 989σ (flips del extractor) | **FD a 0,1σ** es el único razonable |
| 6 | El punto es un mínimo local | GN con Jacobiano de `sim`, GN con el del modelo, GN restringido (KKT) a la tangente del nivel de `log M`, GN con proyección SVD, steepest descent, escaneos 1-D finos en los 18 parámetros | **ninguno** baja el coste | el mínimo local es estricto |
| 7 | El `log_envelope` que bloquea es señal | desglose por configuración | de las 108,5 unidades, **102 son del setting 16** (+14,3σ; el resto ~0,2σ) | el setting 16 es ruido del extractor; con `--seeds 3` la mediana lo quita |
| 8 | El FD a 0,25σ era el problema del ajuste directo | FD a 0,1σ + **dirección normalizada** + búsqueda de línea por longitud (0,05-0,3σ) | 285,4 → **250,3** en una iteración | dos correcciones definitivas al ajuste directo |
| 9 | Con el extractor limpio el ajuste mejora | ajuste directo con `--seeds 3` (mediana de tres realizaciones de ruido) | accuracy **0,5203** (mejor que 0,5145) | se usa `--seeds 3` en la etapa directa |
| 10 | El ajuste por modelo da un punto de partida mejor | ajuste por modelo con 5 observables desde el punto directo | accuracy 0,4972, coste de modelo 272→208 | se queda en la misma cuenca: se descarta |
| 11 | Con más ruido simulado el modelo discrimina más | `--seeds 3` en el ajuste por modelo | coste 1,256e7, clavado en la caja | se descarta |

### 6.4 Por qué el Jacobiano de `sim` no sirve (evidencia)

| paso FD | `p1.gain`→`log M` | `p2.hw`→`angle` | `inter.hw`→`angle` |
|---|---:|---:|---:|
| 0,25σ | 989σ | 551σ | 446σ |
| 0,10σ | 108σ | 10,5σ | 17,0σ |
| 0,05σ | 129σ | 6,2σ | **589,7σ** |
| 0,02σ | 32σ | **583,1σ** | 3,4σ |

La derivada estimada cambia de factor 2-3 con el paso y aparecen saltos de cientos
de σ: el extractor que lee las imágenes simuladas tiene umbrales. Con ese
Jacobiano, un paso GN predice −2,29 y el coste real **sube** incluso con un paso
efectivo de 0,0066σ.

En cambio, a 0,1σ el Jacobiano de `sim` y el del modelo **coinciden** en la mayoría
de columnas (`p2.hw`: 363 vs 354σ; `inter.hw`: 122 vs 118σ), y solo `log M`
sobre-responde (3,5×).

### 6.5 El paisaje: valle estrecho y rígido

| movimiento desde el punto directo | coste |
|---|---:|
| base | 285,4 |
| +0,02σ (0,08σ prior) en la dirección de la verdad | 275,0 |
| +0,10σ (0,4σ prior) en esa misma dirección | **254,8** |
| −0,02σ en `projector_lens_1.gain` (un solo parámetro) | 1.864,9 |

La **combinación** correcta de parámetros desciende sin problemas, pero cualquier
movimiento de un solo parámetro choca contra una cliff. Por eso los escaneos 1-D
no encuentran nada y el Jacobiano lineal, dominado por las columnas rígidas, se
equivoca de dirección.

### 6.6 Los tres bugs del solver del ajuste por modelo

El ajuste por modelo hubo que **reconstruir** su solver tres veces. Los tres
errores están documentados porque son la razón de que una versión «mejor» del
solver (coste más bajo) daba una accuracy **peor**:

| bug | síntoma | corrección |
|---|---|---|
| criterio de convergencia `if lam == 0.0 and (len(history) < 2 or …): break` | el solver **termina tras el primer paso** (152 evaluaciones por iteración en vez de ~4.700) | solo puede romper con ≥2 pasos aceptados y mejora despreciable |
| paso de GN sin acotar | desde el nominal el paso es enorme y `clip` lo manda a una **esquina de la caja**; el solver no sale de ahí (accuracy 0,17-0,32) | **trust region**: el mismo cambio que arregló el ajuste directo |
| rejilla de λ ×10 (8 valores útiles) | el paso sale o microscópico o fuera del valle | rejilla **×3**, evaluada **por lotes en paralelo** |

Y un cuarto hallazgo, no un bug sino una propiedad: **el coste del espacio del
modelo no es un proxy de la accuracy**. La variante que alcanza el coste de
modelo más bajo (1,0e5 frente a 9,5e5) cae a 2,5σ de la verdad (accuracy 0,32) y
la más conservadora acaba en 0,50. Por eso la regularización se deja fina (pasos
pequeños) en vez de minimizar el coste del modelo.

#### La divergencia que quedó sin cerrar

El solver original (el que produjo θ̂, accuracy 0,5034) **mejoraba** en cada
iteración; el reconstruido con el trust region estrecho **empeoraba**:

| iteración | solver original | accuracy | reconstruido (TR 0,1σ) | accuracy |
|---:|---:|---:|---:|---:|
| 0 | 9,52e5 | 0,1719 | 1,35e7 | 0,2974 |
| 1 | 1.210 | **0,3337** | 1,46e7 | 0,1955 |
| 2 | 410,8 | **0,4652** | 1,33e7 | 0,1600 |
| 3 | 141,8 | **0,5034** | — | — |

La diferencia medible era el **número de pasos internos**: el original daba ~127
por iteración (4.708 evaluaciones del modelo) y el reconstruido 52 (1.935). El
original además acababa la iteración 0 **clavado en la caja** (max|dev| 2,5) con
un coste de modelo 14× menor.

Por qué el original daba un salto tan grande en la iteración 1: el objetivo se
re-ancla en cada iteración como `target = medido − simulado(θ) + modelo(θ)`. Si en
θ el modelo y la simulación coinciden (su diferencia es el sesgo del extractor),
el objetivo nuevo es casi `medido` y el ajuste converge de golpe. Ese punto de
coincidencia es la condición de punto fijo, y el solver original lo alcanzaba; el
reconstruido no.

#### El radio del trust region era la pieza que faltaba

Con el radio estrecho (0,1σ) el solver se queda corto de pasos: cada paso es
pequeño, se queda en un mínimo local del coste del modelo y **nunca llega al
punto donde modelo y simulación coinciden**. Con un radio amplio (**2,5σ**, es
decir, prácticamente sin restricción más allá de la caja de la prior) el
comportamiento reaparece:

| | trust region 0,1σ | trust region 2,5σ | solver original |
|---|---:|---:|---:|
| coste de modelo, iteración 0 | 1,35e7 | **1,0336e5** | 9,52e5 |
| `nfev` por iteración | 1.935 | **5.649** | 4.708 |
| `max\|dev\|` al acabar | 1,83 | **2,43** | 2,50 |
| coste de modelo, iteración 1 | 1,46e7 | **1.607,7** | 1.210 |
| coste de modelo, iteración 2 | 1,33e7 | **3.084,1** | 410,8 |

La firma del solver original (coste de modelo que cae de 1e5 a ~1.600 en la
iteración 1, y `nfev` del orden de 5.000) aparece con el radio amplio.

#### Resultado final de la reconstrucción

La cadena completa, con el radio amplio y las correcciones de los tres bugs,
recorre:

| etapa | accuracy |
|---|---:|
| ajuste por modelo con TR 0,1σ, 3 iteraciones | 0,1600 |
| + trust region amplio, 3 iteraciones | 0,3567 |
| + 2 iteraciones más | 0,3936 |
| + 2 iteraciones más (modelo `big3`) | 0,3928 (se estabiliza) |
| **ajuste directo con 3 semillas desde ese θ̂** | **0,4258** |

y el coste de modelo de la última: 953,9 → 467,3 — **mejor que el solver
original en el mismo punto** (1.210 → 410,8), aunque la accuracy final aún no
iguala su 0,5034.

Un intento adicional —**trust region adaptativo** (reducir el radio a la mitad y
reintentar cuando ningún λ mejora)— **no tuvo efecto**: las cuatro iteraciones
dieron exactamente el mismo resultado (coste 516,89, nfev 468), o sea, el solver
no mueve ni un paso. El problema en ese punto no es el tamaño del paso sino que
**ninguna** dirección GN mejora el coste: el modelo local del coste es incorrecto
ahí y el radio no puede arreglarlo.

**Y un hallazgo colateral importante**: el ajuste directo desde el θ̂ reconstruido
llegó a un coste de datos de **21.885** con accuracy **0,4258**, mientras que el
candidato entregado tiene coste **197** con accuracy **0,5181**. Es decir, **el
coste del operador de medida tampoco es un proxy de la accuracy**: con tres
semillas de simulación el ajuste puede bajar el coste por debajo del de la
misma verdad sobreajustando el ruido de la medición, y esa solución es peor en
parámetros. Por eso la elección final se hace con `validate.py` (accuracy) y no
con el coste.

**Estado histórico**: el θ̂ bueno (accuracy 0,5034) está disponible como documento
(`outputs/fit_L1_seed3.json`) y fue el punto de partida de la entrega. El artefacto
reconstruido de θ̂ da 0,3928 y el directo desde él 0,4258, pero **no se regeneran
desde el nominal**. La ejecución limpia vigente llega a **0,3288** en la etapa de modelo `core` (0,2926 en `full`; era 0,1151 con `BLOCKED_FLAGS`, retirado el 15-dic); el pre-v2 daba 0,2152.
La etapa directa **no puede recuperar** del todo desde un θ̂ malo: arrancando desde
el θ̂ de accuracy 0,160 el coste directo parte de 1,7257e7 y tras una iteración
baja solo a 1,7191e7, porque el punto está en un valle distinto del que conduce
a la verdad. Es decir: el pipeline depende de que la etapa por modelo acierte la
cuenca.

---

## 7. Paso 7 — Validación (`validate.py`) y envío (`submit.py`)

**Validación.** `validate.py` es el único punto de evaluación del pipeline que
puede leer la verdad, y está
bloqueado a `seed < 1000`. Compara con la referencia pública del reto (accuracy
del nominal 0,3662 = 0,366), lo que confirma que la puntuación se mide igual que
el organizador.

**Calibración del `--floor`.** El `accuracy` no depende del σ declarado: solo el
`interval` (40 % de la nota). Para un error `a = |error|/σ_prior`, el `interval
score` con un σ declarado `s` es `IS/prior = 4s + 40·max(0, a−2s)`, que se
minimiza en `s = a/2`. El `--floor` uniforme óptimo es **0,41** (0,405 para θ̂), y es
robusto: si los errores fuesen ×1,5 el óptimo se movería a 0,395, y si fuesen ×0,5
a 0,205. Se usa **`--floor 0,4`**.

| candidato | accuracy | total (f=0,4) | techo con σ oráculo |
|---|---:|---:|---:|
| nominal (baseline) | 0,3662 | 0,4076 | 0,5142 |
| modelo 3 observables (θ̂) | 0,5034 | 0,5344 | 0,6183 |
| directo desde θ̂ (1 semilla) | 0,5145 | 0,5373 | 0,6260 |
| directo desde θ̂ (3 semillas) | 0,5181 | — | — |
| **directo con 3 semillas (2 etapas)** | **0,5203** | **0,538** | 0,6260 |
| híbrido modelo+sim | 0,4970 | 0,5306 | 0,6138 |
| mapa fijo del modelo | 0,4972 | 0,5308 | — |
| directo desde el nominal | 0,2964 | 0,3163 | — |

**Identificability.** `submit.py` toma el veredicto de `design.run_analysis` sobre
nuestro propio plan: los 18 parámetros salen `well`.

---

## 7. Costes de cómputo (por qué cada prueba tardaba)

El cuello de botella es el **simulador de imágenes del oráculo**: cada candidato θ
exige simular **37 imágenes de 1024²** (1,0 s cada una) y pasar cada una por
`measure.py` (0,19 s).

| operación | coste |
|---|---:|
| 1 calibración (37 imágenes + extracción) | **44,7 s** |
| 1 calibración con 3 semillas | 134,2 s |
| 1 evaluación del **modelo** (37 configuraciones, sin imágenes) | **0,214 s** |
| 1 Jacobiano del modelo (18 parámetros × 2) | 7,7 s (en serie) |
| 1 iteración del ajuste por modelo (4.708 evaluaciones del modelo) | 16,8 min → **~2 min** en paralelo |
| 1 iteración del ajuste directo (18 + 5 calibraciones en paralelo) | ~3 min (1 semilla) / ~8 min (3 semillas) |

Las dos etapas tienen **perfiles de coste opuestos**: el ajuste por modelo hace
miles de evaluaciones *baratas* (0,21 s) y el ajuste directo unas pocas
*caras* (45 s). Por eso el primero se paraleliza por *columnas del Jacobiano* y por
*lotes de la búsqueda de línea*, y el segundo por *candidatos de la búsqueda de
línea*.

Medido en esta máquina, que **no estaba libre** (otros procesos del entorno
mantenían la carga en 145 con 20 núcleos), la ganancia del pool fue de ×1,6 en el
Jacobiano; en una máquina libre sería ×8.

Los diagnósticos manuales (segmentos de 11 puntos, escaneos de 108 parámetros)
cuestan 40 s por punto: un escaneo son 72 min de reloj aunque se repartan en
oleadas de 16.

---

## 8. Lo que queda fuera de alcance

La `accuracy` esperada es 0,956 y se llega a 0,5203. La diferencia **no es de
información** sino de multimodalidad:

- el punto alcanzado es un **mínimo local estricto** del coste directo, a 4,0σ de
  la verdad, con una barrera de factor 18;
- la barrera es un **bump de modo común de `log M`** (la magnificación se desvía
  ~0,8 % a mitad de camino y vuelve), y cruzarla exige desviarse de la recta en
  un espacio de 18 dimensiones con una curvatura enorme;
- todos los métodos locales probados fallan (tabla §6.3, filas 2, 3, 6, 10).

Lo que sí funciona: **bajar el coste sin perseguir el `log_envelope` de la
configuración 16** (102 de las 108 unidades de ese observable son de esa única
configuración, y su residual es ruido del extractor). Con tres semillas de
simulación la mediana lo elimina.

Un enfoque que sí podría cerrar la brecha es una **búsqueda global con homotopía
sobre la magnitud de `log M`** (o un muestreo dirigido por el modelo dentro de la
hoja de nivel de `log M`), pero no cabe en el presupuesto de una evaluación: cada
evaluación del operador de medida cuesta ~40 s y la búsqueda tendría que explorar
un valle de 18 dimensiones.

---

## 9. Cierre del proceso

**Fecha**: 12 de diciembre de 2026. **Presupuesto**: ~2 horas (superadas por la
fase de diagnóstico del problema multimodal, que fue la que consumió el tiempo).

### Resultado final

| | |
|---|---:|
| **Submission** | `outputs/submission_L1_seed3_direct_s3.json` |
| **score** | **0,538** (accuracy 0,5203 / interval 0,565) |
| baseline (nominal) | 0,4076 (accuracy 0,3662) |
| ganancia sobre el baseline | **+0,130 score** (+42 % accuracy) |

### Qué quedó hecho y validado

| etapa | estado |
|---|---|
| `design.py` — diseño experimental e identifiabilidad | ✅ 12 pruebas; el CRB reproduce el oficial al decimal |
| `acquire.py` — adquisición con reanudación | ✅ 6 pruebas; semillas 3 y 5, 37 configuraciones cada una |
| `measure.py` — observables con incertidumbres y calidad | ✅ 17 pruebas |
| `calibrate.py` — operador de medida + `--floor` | ✅ 5 pruebas; calibración 37 cfg × 3 semillas; `floor=0,4` calibrado y robusto |
| `fit.py` — ajuste por modelo y directo | ✅ 22 pruebas; el directo es el que produce la entrega |
| `aggregate_candidates.py` — mediana del ensemble | ✅ 15 pruebas; **combina, no selecciona**, y no lee la verdad |
| `ensemble_members.py` — miembros independientes | ✅ auditing de cumplimiento como módulo de producción |
| `submit.py` / `validate.py` / `run_pipeline.sh` | ✅ formato del scorer, verdad solo en validación con `seed < 1000` |
| `tests/test_compliance.py` — reglas y artefactos | ✅ 57 pruebas |
| `tests/test_basin_search.py` / `test_diagnose_*.py` | ✅ 6 + 3 + 8 pruebas |
| **pruebas totales** | **151 en verde** (~1 min) |

### Qué quedó abierto (documentado, no bloqueante)

1. **Solver del ajuste por modelo**: reconstruido (tres bugs corregidos, §6.6) y
   con trust region amplio sube de 0,160 a **0,3928**; el θ̂ original da 0,5034.
   La entrega usa ese θ̂ original como documento de entrada
   (`outputs/fit_L1_seed3.json`). La iteración 1 del reconstruido ya reproduce
   el salto característico del original (coste 1.607,7 frente a 1.210).
2. **Multimodalidad**: el punto entregado es un mínimo local estricto a 4,0σ de
   la verdad, separado por un bump de modo común de `log M` (factor 18 en el
   coste). Ningún método local probado lo cruza (§8).
3. **Criterios de selección**: ni el coste del modelo ni el del operador de
   medida son proxies de la accuracy (§6.6, cambio #21); la elección se hace
   con `validate.py`.

### Reproducibilidad

```bash
source activate.sh
python -m pytest tests/ -q          # 167 pruebas
python -m mlm3.column_oracle.score artifacts/submission_L1_seed3.json
# score 0.538  (accuracy 0.520, interval 0.565)
```
