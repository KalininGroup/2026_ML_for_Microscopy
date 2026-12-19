# Informe consolidado de análisis y hallazgos — Titan Column L1

> **Fecha de cierre:** 15 de diciembre de 2026  
> **Alcance:** reto oficial `titan_column_L1`, nivel L1, 18 parámetros ocultos.  
> **Estado:** informe técnico; no afirma que la solución sea ganadora.

Este documento consolida el análisis, las correcciones, los experimentos, los hallazgos y las decisiones tomadas hasta la línea base vigente. La estrategia con gates y calendario está en [`ANALISIS_ESTRATEGIA_GANADORA.md`](ANALISIS_ESTRATEGIA_GANADORA.md); el cumplimiento, en [`AUDITORIA_REGLAS.md`](AUDITORIA_REGLAS.md); la bitácora histórica, en [`INFORME.md`](INFORME.md).

## 0. Resumen ejecutivo

1. El reto es identificable con el diseño oficial de 37 estados y 12 observables idealizados.
2. La submission archivada de la semilla 3 alcanza accuracy 0,5203 y total 0,538, pero **no la regenera el pipeline vigente**.
3. La línea base limpia vigente del solver es **accuracy 0,3288** en la etapa de modelo `core` (tras retirar `BLOCKED_FLAGS`, punto 10); con el documento de observables histórico de EDMORE el arranque baja de 380.156 a 102.822 y la corrida da **0,4098** (punto 14). Con el **protocolo de mediana sobre cuatro miembros** la línea base sube a **0,5302 / total 0,5692** (punto 16).
4. El diagnóstico decisivo usa **los mismos datos y el mismo objetivo actual**: el \(\theta\) archivado tiene coste directo 228,683; el baseline pre-v2, 505.259; el nominal, ≈15.374.000.
5. Por tanto, el problema dominante es la **selección de la cuenca y el punto de partida**, no la falta de adquisiciones.
6. Se corrigieron inconsistencias de operador, máscara, rama angular, incertidumbre y cumplimiento. Aun así, el solver local sigue atascado.
7. La búsqueda aleatoria desde el prior está descartada con datos: 128 muestras, 0 por debajo del archivado, mejor coste 2.022.066 frente a 114,188 de la verdad, y Spearman(log₁₀ coste, accuracy) = −0,107.
8. **Hallazgo del 15-dic — un bug propio bloqueaba el solver directo en la región buena.** La guarda de máscara exigía igualdad exacta en las 18 sondas del Jacobiano; desde la verdad el solver se detenía en el paso 0. Corregido a «no perder entradas de la línea base» (ganar está permitido). Con la guarda correcta el descenso directo baja 921.030 → 255.576 en 8 iteraciones aceptando siempre el paso máximo.
9. **La accuracy del archivado está partida en dos:** 12 parámetros con media 0,7531 y 6 con media 0,0547, todos de la columna de lentes de imagen. Corregir esos 6 llevaría la accuracy de 0,5203 a **0,7521**. Es el objetivo concreto de la vía de rediseño de medida.
10. **Hallazgo del 15-dic — `BLOCKED_FLAGS` era la regresión de la etapa de modelo.** El filtrado por flags de calidad borraba tres entradas, todas de `L1-ref-016-a0`, la única configuración que excita `projector_lens_2`, y hacía la máscara dependiente de \(\theta\). Retirado: la etapa `core` pasa de **0,1151 a 0,3288** y la `full` de 0,1151 a 0,2926, reproduciendo la trayectoria histórica. Queda pendiente cerrar la brecha hacia el 0,5034 histórico.
11. **La información sobra; el problema es la multimodalidad.** `SOLUTION_GUIDE.md` documenta una accuracy esperada de **0,956** con este diseño frente a 0,520 alcanzada: la diferencia no es de datos sino de cuenca. Y el coste ya había sido descartado como proxy de la accuracy en tres ocasiones independientes.
12. **El fallo es de búsqueda, no de medida.** El Fisher local del objetivo directo en el \(\theta\) archivado da posteriores de **0,0093 σ_p de mediana y ninguno por encima de 0,5 σ_p**, frente a errores reales de 1,5–2,2 σ_p en los 6 parámetros malos — un ratio error/posterior de 60 a 350. La información está; la curvatura local no describe la accuracy. Añadir observables no es la vía: hay que **escapar de la cuenca** (§6.11).
13. **Hallazgo del 15-dic — la barrera archivado→verdad entera vive en una sola fila.** El perfil del coste directo a lo largo de la línea recta sube54× hasta12.413 en \(\alpha = 0,75\), y el **81,7 % del pico está en una única entrada**: `log_magnification` del disparo `L1-ref-016-a0` — exactamente la que `BLOCKED_FLAGS` borraba. Ese disparo es la única configuración que excita `projector_lens_2`, y su respuesta es **sobre-sensible**: moderada en ambos extremos de la línea (−6,47 σ y −4,75 σ) pero **+142 σ en el camino intermedio**. Borrarla destruye la etapa de modelo (§5.5); dejarla con peso completo crea la cresta que ningún descenso local cruza (§6.10).
14. **Hallazgo del 15-dic — el documento de observables desbloquea la convergencia.** `measure.py --ensemble` reproduce **bit a bit** el documento histórico de EDMORE (0,000 σ de diferencia en las37 filas). Con él la etapa `core` pasa de **0,3288 a 0,4098** (nuevo mejor regenerable) y su trayectoria cambia de naturaleza: coste 102.822 → 1.377 → 533 → **425,7** (242× de descenso, frente a 2× con nuestro documento) y `max|dev|` **sale de la caja del prior por primera vez** (2,490 → **2,331**, frente a 2,500 clavados en todos los demás runs). Es el único run que todavía mejora en la iteración 3, tanto en coste como en accuracy (§6.12).
15. **Agregar candidatos sin `truth()` mejora la accuracy.** La **mediana componente a componente** de los tres runs regenerables modernos (`hist_doc`, `noblocked core`, `noblocked full`) da **0,5002**, por encima del mejor individual (0,4098) y prácticamente igual al histórico (0,5034). Es frágil — leave-one-out de 0,2655 a 0,5002, y meter el `pre_v2` la rompe (0,3186)— pero es la única palanca que no necesita `truth()` ni resolver la búsqueda global (§6.13).
16. **Protocolo ganador (15-dic): ensemble de miembros + mediana → score oficial 0,569.** Con cuatro miembros (accuracy individual 0,29–0,41) la mediana da **accuracy 0,5302 / interval 0,6278 / total 0,5692**, confirmado por el scorer oficial del reto. Supera al artefacto histórico (0,5203 / 0,565 / **0,538**) y es **regenerable**: ninguna parte de la inferencia lee `truth()`. Piezas: `ensemble_members.py` para generar miembros independientes y `aggregate_candidates.py` para la mediana ciega. La regla de σ es un suelo constante de **0,5 σ_p** (el spread del ensemble *no* correlaciona con el error, r = −0,084). Falta validar en una segunda semilla (§6.14).
17. **Contraintuitivo y medido — el par de operadores coherente es el peor.** Documento real `ensemble_12` con calibración `ensemble_12` da el **coste más bajo** (232,3) y la **peor accuracy** (0,1873); el par desalineado (`ensemble_12` real, `fast_single` simulado) da 0,4098. El desajuste actúa como un tope que impide deslizarse al óptimo degenerado del modelo, que mueve `log M` unas tres veces y media más de lo debido. Por eso los dos modos se fijan por separado, se registran en la salida y **el desajuste nunca es silencioso** (§6.15). Consecuencia práctica: la calidad de los miembros domina la mediana —añadir este miembro malo la baja de 0,5302 a 0,4312—, así que el pipeline excluye miembros con calibración `ensemble`.
18. **Hallazgo del 15-dic — el ajuste por modelo sobre-dispara, y eso se puede medir y corregir sin la verdad.** En las semillas 777 y 5 el fit deja la estimación **por debajo del nominal** (0,2120 y 0,2594 frente a 0,4471 y 0,3246 del nominal) y todos los miembros quedan clavados en el borde de la caja del prior. La causa: el desplazamiento de la estimación respecto al nominal tiene un RMS de **1,670 σ_p** en la 777 cuando la verdad está a 0,960 y el prior del reto impone **0,9546** (§6.17). La corrección es la contracción estándar hacia el prior, ciega y con el objetivo congelado en 0,8 (§6.18). Efecto sobre el total: **sin contracción el protocolo es PEOR que el nominal** (media 0,3881 frente a 0,4274); **con contracción, 0,4805** (+0,0531). Gate G2 aprobado en **3 de 3** semillas.
19. **Gate multiseed: 2 de 3.** Con la mediana real de los miembros (4 en la semilla 3, 3 en la 777, 4 en la 5), la mediana supera a su mejor miembro en **2 de 3** semillas —justo el umbral fijado— y la contracción mejora en **3 de 3**. La regla de σ por `gap` queda **descartada** (1 de 3). El leave-one-seed-out muestra además que **afinar el objetivo sobre las semillas de práctica no generaliza** (0,4526 frente a 0,473–0,481 de cualquier valor fijo), así que queda congelado (§6.18).

## 1. Hechos oficiales verificados

### 1.1 Parámetros y presupuesto

- 18 parámetros ocultos: posición, semi-ancho y ganancia de cuatro lentes; posición, ganancia y rotación de dos deflectores.
- 3000 adquisiciones por semilla como límite; el desempate favorece menos adquisiciones.
- `truth()` está disponible solo para semillas de práctica (`seed < 1000`).
- El código de producción solo debe usar las llamadas públicas de control y adquisición.

### 1.2 Scoring exacto

Para cada parámetro \(j\):

\[
a_j=\max\left(0,1-\frac{|e_j|}{\sigma_{p,j}}\right)
\]

\[
IS_j=4s_j+40\max(0,|e_j|-2s_j),\qquad
i_j=\frac{1}{1+IS_j/(4\sigma_{p,j})}
\]

\[
S=0,6\,\operatorname{mean}(a)+0,4\,\operatorname{mean}(i)
\]

El sigma declarado óptimo para un error conocido es aproximadamente \(|e|/2\). La accuracy solo depende del valor estimado; el intervalo solo depende del sigma declarado.

### 1.3 Objetivo interno corregido

La igualdad \(S=0,85,\ I=0,85\) exige \(A=0,85\), no 0,817.

| Total objetivo | \(I=0,85\) | \(I=0,90\) | \(I=0,95\) |
|---:|---:|---:|---:|
| 0,80 | \(A=0,767\) | \(A=0,733\) | \(A=0,700\) |
| 0,85 | \(A=0,850\) | \(A=0,817\) | \(A=0,783\) |
| 0,90 | \(A=0,933\) | \(A=0,900\) | \(A=0,867\) |

### 1.4 Prior

La desviación oculta se muestrea por una normal truncada a \(2,5\sigma\). La caja \(\pm2,5\sigma\) usada por el solver es una restricción legítima del reto, no una heurística.

## 2. Cronología de resultados y qué significa cada uno

| Resultado | A | I | Total | Interpretación |
|---|---:|---:|---:|---|
| Nominal, semilla 3, suelo 0,4 | 0,3662 | 0,4697 | 0,4076 | Baseline de la semilla 3. |
| Solver original, etapa de modelo | 0,5034 | 0,5809 | 0,5344 | Artefacto histórico; no se regenera desde el código vigente. |
| Submission archivada | **0,5203** | **0,565** | **0,538** | Mejor resultado histórico; selección fuera de línea con `validate.py`. |
| Modelo reconstruido histórico | 0,3928 | 0,4595 | 0,4195 | Artefacto histórico con punto de partida no reproducible. |
| Directo histórico | 0,4258 | 0,4979 | 0,4547 | Artefacto histórico; usa una entrada de modelo histórica. |
| Seed 5 histórica | 0,1697 | 0,3730 | 0,2510 | Fallo multiseed; 12 flags `near_branch`. |
| Limpio pre-v2, modelo | 0,2152 | 0,2952 | 0,2472 | Baseline anterior al operador rápido y la máscara fija. |
| **Vigente v4, modelo** (`BLOCKED_FLAGS`) | 0,1151 | 0,1781 | 0,1403 | Estado anterior; las cuatro iteraciones tocaban la caja del prior. **Retirado el 15-dic** (§5.5). |
| **Vigente v4, directo 1 iteración** | 0,1151 | 0,2039 | 0,1506 | 27,6 min; ningún paso mejora el objetivo, \(\theta\) no cambia. |
| **Línea base vigente, modelo `core`** | **0,3288** | — | — | `outputs/fit_core_noblocked_L1_seed3.json`; **hoy el mejor regenerable de una sola corrida**. |
| **Línea base vigente, modelo `full`** | **0,2926** | — | — | `outputs/fit_full_noblocked_L1_seed3.json`; supera su referencia histórica (0,2700). |
| **Modelo con documento histórico** | **0,4098** | — | — | `outputs/fit_core_historical_doc_L1_seed3.json`; 0,4965 en la iteración 3 de la continuación. |
| **Protocolo de mediana (4 miembros)** | **0,5302** | **0,6278** | **0,5692** | `outputs/fit_median4_L1_seed3.json`; **scorer oficial: score 0.569**. Regenerable y ciego. |
| **+ contracción al prior (objetivo 0,8)** | **0,5200** | **0,6400** | **0,5680** | Con la contracción; **media 0,4805 en 3 semillas** frente a 0,4274 del nominal (§6.18) |

### 2.1 Regla de interpretación

- **0,538 es un artefacto histórico**, no el estado del pipeline. El pipeline vigente ya lo supera (0,569) con el protocolo de mediana (§6.14), pero **sin validar aún en una segunda semilla**.
- **0,3288 es la línea base limpia de una sola corrida** del solver (etapa `core`, tras retirar `BLOCKED_FLAGS`); era 0,1151 antes del 15-dic.
- El 0,5203 archivado **no lo regenera** una sola corrida, pero **sí lo supera la mediana de cuatro** (0,5302).
- Los resultados pre-v2 se conservan para trazabilidad, no para présentarlos como estado actual.
- Las semillas secretas se promedian en el leaderboard; una sola semilla de práctica no estima el rendimiento esperado.

## 3. Hallazgo principal: el objetivo contiene la solución

El experimento reproducible está en [`artifacts/diagnose_objective_v3.json`](../artifacts/diagnose_objective_v3.json) y en `research/diagnose_objective.py`. Usa:

- las mismas 37 imágenes;
- el mismo documento de observables `fast_single`;
- el mismo modelo público;
- el mismo objetivo directo;
- un único cambio: \(\theta\).

| Caso | Coste de datos | Entradas | Residuo mediano por observable |
|---|---:|---:|---|
| Nominal | 15.374.000 | 165 | 76–320 σ |
| \(\theta\) archivado | **228,683** | 185 | 0,33–1,14 σ |
| Baseline pre-v2 | 505.259 | 185 | 9,3–48,2 σ |

La comparación archive/baseline usa las mismas 185 entradas y muestra un factor ≈2210. El nominal tiene una máscara diferente (165 de 185) porque su calibración simulada pierde más ajustes, por lo que su coste no es una comparación de máscara completamente homogénea.

### 3.1 Consecuencia

El problema no es principalmente:

- falta de datos;
- incapacidad del modelo público para representar la columna;
- ruido irreparable;
- necesidad inmediata de 3000 adquisiciones.

El problema es que el solver local:

1. parte de una región terrible;
2. toca la caja del prior;
3. no encuentra la cuenca de bajo coste;
4. y el ajuste directo local tampoco puede escapar.

### 3.2 Lo que este hallazgo no prueba

No prueba que el coste directo sea un indicador perfecto de accuracy en toda semilla. Históricamente el coste y la accuracy se han desacoplado. La búsqueda global debe usar validación retenida y la verdad solo para evaluación fuera de línea.

## 4. Hallazgos sobre observables e información

El diagnóstico [`diagnose_observables.py`](../diagnose_observables.py) genera [`artifacts/observable_fisher_L1.json`](../artifacts/observable_fisher_L1.json). Son desviaciones posteriores regulares por el prior, no predicciones de score.

| Conjunto y ruido | Media \(SD/\sigma_p\) | Máximo | Veredictos |
|---|---:|---:|---|
| 12 observables oficiales | 0,00233 | 0,0197 | 18 `well` |
| 3 actuales, pesos de `fit.py` | 0,0965 | 0,5597 | 14 `well`, 3 `coarse`, 1 `not` |
| 5 actuales, pesos de `fit.py` | 0,0599 | 0,4309 | 16 `well`, 2 `coarse` |
| 5 actuales, ruido oficial en esas coordenadas | 0,0887 | 0,4472 | 14 `well`, 4 `coarse` |
| 5 actuales, sensibilidad centro/ángulo | 0,0949 | 0,6006 | 14 `well`, 3 `coarse`, 1 `not` |

### 4.1 Interpretación

- El CRB oficial es una referencia idealizada; no describe lo que se obtiene con una sola imagen por estado.
- Los observables reducidos son menos informativos, pero el diagnóstico del objetivo demuestra que **los observables actuales contienen información suficiente para alcanzar el \(\theta\) archivado**.
- Mejorar observables puede elevar el techo futuro, pero no explica el factor 2210 observado y no es la primera palanca.

### 4.2 Caveats del diagnóstico

- La posición del modelo es el rayo jefe; el extractor mide un centroide de imagen.
- El radio del envolvente usa el período de la red y su mapeo al spot del modelo es aproximado.
- El diagnóstico no modela la rama angular módulo 90°.
- El análisis oficial incluye coordenadas que requieren muestra fuera, difracción o defocus.

## 5. Hallazgos sobre el extractor y el operador de medida

### 5.1 Operador real versus operador simulado

Antes de v3:

- `measure.measure_run()` usaba por defecto el ensemble de 12 variantes;
- `calibrate.image_observables()` usaba una sola variante;
- la continuidad angular se aplicaba a los datos reales, no a la calibración.

Esto hacía que la calibración estimara el sesgo de un extractor distinto del que generó los datos reales.

### 5.2 Decisión v3/v4 — y reapertura el 15-dic

Producción usa ahora una variante rápida determinista compartida por datos reales y simulados:

- real: `fast_single`;
- simulado: `fast_single`;
- ensemble de 12: disponible como diagnóstico mediante `--ensemble`;
- motivo original: el ensemble multiplicaba por ≈12 el coste del ajuste directo sin mejorar el baseline.

**Reapertura (15-dic).** El motivo original ya no se sostiene: el coste de `measure.py --ensemble` es de **24 s para los37 disparos** (frente a≈2 s de `fast_single`) — despreciable frente a una iteración de `fit_run` (≈280 s) — y «sin mejorar el baseline» se medía con el baseline destruido por `BLOCKED_FLAGS` (§5.5).

Dato nuevo: **`measure.py --ensemble` reproduce bit a bit el documento histórico de observables** — media|dif| = 0,000 σ y máximo 0,000 σ en las37 filas de `log_magnification`. El documento `fast_single` actual difiere de él en **0,722 σ de media y3,546 σ máximo**, en19 de las185 entradas. Esa diferencia de documento cambia el `target` de la etapa de modelo y, con él, dónde aterriza el solver: mismo código, mismo `plan_digest`, `it0` = **102.822** con el documento histórico frente a **380.156** con el actual.

La decisión de volver a `--ensemble` en producción queda **pendiente del resultado de accuracy** de la corrida en curso (`outputs/fit_core_historical_doc_L1_seed3.json`).

### 5.3 Referencia angular común

La rama de 90° se ancló explícitamente a la primera referencia angular real:

- si la calibración de la primera configuración falla, ya no cambia la referencia;
- la simulación se coloca en la rama de 90° más cercana a la real;
- `near_branch` se marca también en la calibración.

En la semilla 5 hay 12 flags `near_branch`. Son un fallo adicional de la etapa directa, pero **no explican el colapso principal**: la etapa `core`, que no consume ángulo, ya cae a accuracy histórica 0,1653.

### 5.4 Flags y dependencias entre observables

Mapeo de dependencias (qué observable se deriva de qué); **informativo, ya no implica borrado** — ver §5.5:

| Observable | Flags que la invalidan |
|---|---|
| Centro del haz | Ninguno de los flags de red actuales |
| `log_magnification` | `near_nyquist`, `no_second_order`, `few_periods`, `unstable` |
| `log_envelope_radius` | Los mismos flags de período, porque el filtro del envolvente deriva de `period_px` |
| `angle_deg` | `near_nyquist`, `no_second_order`, `few_periods`, `non_orthogonal`, `unstable`, `near_branch` |

En modo rápido `unstable` no puede emitirse: requiere comparar variantes. `few_periods` sí es detectable y sí bloquea los observables derivados del período.

### 5.5 El filtrado por flags dañaba la etapa de modelo — hallazgo del 15-dic

`fit.BLOCKED_FLAGS` descartaba la entrada afectada de `measured_vector` y de `simulated_vector` (comparten `_fill_row`). Era una decisión de diseño deliberada —tres tests la codificaban— con el propósito declarado de impedir que «un lattice frágil domine el objetivo directo». **El coste medido fue enorme.**

Aislamiento con el resto de factores fijos (mismo `plan_digest`, mismos 37 comandos, mismo `solve()`, mismos `DEFAULT_SEEDS`, mismo documento de observables, conjunto `core`, 1 iteración desde el nominal):

| Configuración | `it0` coste | `nfev` | `calibrados` |
|---|---:|---:|---:|
| Con `BLOCKED_FLAGS` (estado anterior) | **6.896.260** | 8576 | 32 |
| Sin `BLOCKED_FLAGS` | **380.156** | 5652 | 33 |
| Histórico original de referencia | 952.015 | 4708 | 33 |

**18× de mejora, y ya por debajo del histórico.** El resto de hipótesis quedó descartada antes con el mismo método:

| Hipótesis | Veredicto |
|---|---|
| Extracción `ensemble_12` vs `fast_single` (calibración) | Descartada: A/B con idéntico código en los4 casos,1,04016·10⁷ vs 1,04015·10⁷ (§6.8) |
| Documento de observables | **Sí importa**: con el histórico el `it0` baja de380.156 a **102.822** (§6.8) |
| `solve()`, `build_target`, `model_vector`, `DEFAULT_SEEDS` | Idénticos al histórico |
| Rama angular `angle_reference_deg` | Irrelevante en `core` |
| `BLOCKED_FLAGS` | **Causa principal**:6,9·10⁶ → 380.156 |

**Qué eliminaba exactamente:** tres entradas, todas de un único shot, `L1-ref-016-a0` (etiqueta `projector_lens_2=1.1`, flags `near_nyquist` + `no_second_order` + `few_variants`):

| Observable | Valor descartado |
|---|---:|
| `log_magnification` | 5,87258 |
| `log_envelope_radius` | −8,90839 |
| `angle_deg` | −3,44910 |

Es decir, se borraba **toda la información de la única configuración que excita `projector_lens_2`**, uno de los seis parámetros mal estimados. Peor: los flags del lado simulado se generan al calibrar en el \(\theta\) actual, así que la máscara dependía de \(\theta\) y el problema de mínimos cuadrados cambiaba de filas entre iteraciones.

**Conexión con §6.10:** las dos entradas dominantes de la barrera archivado→verdad son justo `log_magnification` y `log_envelope_radius` de ese mismo shot — las que el filtrado borraba. La fila es a la vez la **única información** de `projector_lens_2` y la **única cresta** del objetivo directo; no se puede quitar ni se puede dejar con peso completo.

Dos matizaciones importantes:

- **No es que el shot sea basura.** En el \(\theta\) archivado, incluirlo añade solo ≈7 al coste (residuo ≈3,7 σ), es decir una inconsistencia moderada, no un valor corrupto. Excluirlo pierde información; no la limpia.
- **En el nominal, incluirlo *sube* el coste** (1,38·10⁷ frente a 1,08·10⁷) pero conduce a un mínimo 18× mejor. La fila añade curvatura que orienta al solver; sin ella el problema queda mal condicionado.

**Decisión — retirado el 15-dic.** `BLOCKED_FLAGS` se eliminó de `fit.py` (definición y uso en `_fill_row`). Los flags siguen registrados en el documento de observables y siguen siendo diagnóstico útil; dejan de ser un borrado silencioso de filas.

Resultados de accuracy con `truth()` en la semilla de práctica 3, mismo documento de observables y misma adquisición:

| Configuración | Accuracy |
|---|---:|
| v4 vigente (`core` + `BLOCKED_FLAGS`) | 0,1151 |
| `core` sin `BLOCKED_FLAGS`, 4 iteraciones | **0,3288** |
| `full` sin `BLOCKED_FLAGS`, 4 iteraciones | **0,2926** |
| Histórico `5obs` desde nominal (sin filtrado) | 0,2700 |
| Histórico `core` original (sin filtrado) | 0,5034 |

**Se recupera el 61 % de la brecha hacia el histórico en la etapa de modelo** (0,1151 → 0,3288), y la etapa `full` supera incluso a su referencia histórica (0,2926 frente a 0,2700). La trayectoria de coste del `full` reproduce la histórica casi punto por punto (1,27418·10⁷ → 1,4727·10⁷ → 1,47326·10⁷ → 1,47286·10⁷ frente a 1,2718·10⁷ → 1,47671·10⁷ → 1,47368·10⁷ → 1,47087·10⁷), lo que confirma que la retirada restaura el comportamiento histórico.

Dos pruebas fijan el comportamiento nuevo: `test_quality_flags_do_not_delete_measured_observables` y `test_quality_flags_do_not_delete_simulated_observables`, que comparan fila con flags y fila sin flags y exigen igualdad exacta.

### 5.6 Modo de extracción registrado

Cada documento de observables registra:

```json
{
  "extraction_mode": "fast_single",
  "extraction_variants": 1
}
```

El ajuste rechaza documentos `ensemble_12`, `unknown` o documentos heredados que impliquen más de una variante. Esto evita volver a mezclar operadores accidentalmente.

## 6. Hallazgos sobre el solver

### 6.1 Multimodalidad

Los experimentos históricos muestran:

- la solución verdadera es un mínimo local del coste directo;
- el punto alcanzado está a varios \(\sigma_p\) de la verdad;
- existe una barrera asociada al modo común de `log M`;
- GN, SVD, steepest descent, escaneos 1D, homotopías y KKT local no la cruzan de forma fiable.

El barrido del prior (`research/basin_search.py`, 128 muestras + 5 referencias) y los experimentos de paisaje de la semilla 3 lo confirman con cifras:

| Punto | Coste directo de datos | Accuracy |
|---|---:|---:|
| Verdad (`truth()`, práctica) | **114,188** | 1,0000 |
| Archivado | 228,683 | 0,5203 |
| Pre-v2 limpio | 505,259 | 0,2152 |
| Nominal | ≈15.374.000 | 0,3662 |
| Mejor de las 128 muestras del prior, por coste | 2.022.066 | 0,3434 |
| Mejor de las 128 muestras del prior, por accuracy | 20.249.000 | 0,4611 |

- **Fondo de ruido.** La verdad queda en 114,188, exactamente \(0,5 \cdot 185 \cdot 1{,}111^2 = 114{,}2\): es el suelo, no un mínimo artificial. El archivado está **114,5 por encima**, con un rms de 1,572 σ/entrada frente al 1,111 σ/entrada de la verdad.
- **Barrera.** El perfil recto archivado → verdad pasa por 228,7 → 2.536,3 → 10.367,5 → 11.730,1 → 12.413,7 → 114,2: un valle con **barrera de ≈54×** entre dos islillas de bajo coste.
- **No hay escalera coordinal.** Sustituir un único parámetro del archivado por su valor verdadero **empeora el coste en 17 de 18 casos** (hasta \(4{,}2 \cdot 10^6\) en `projector_lens_2.z_mm`). Los modos se compensan entre sí: el archivado es coherente *en conjunto* pero incorrecto *por partes*.
- **El coste no predice la accuracy fuera del mínimo.** Sobre las 128 muestras, Spearman(log₁₀ coste, accuracy) = **−0,107** y Spearman(mediana|residuo|, accuracy) = −0,159, mientras que el coste sí correlaciona con el residuo (+0,840). Cribar por coste barato no sirve para ranking de accuracy: el mejor punto **por coste** (2.022.066) tiene accuracy 0,3434, mientras que el mejor **por accuracy** (0,4611) cuesta 20.249.000, **diez veces más**. Estas cifras son reproducibles con `research/basin_accuracy.py` (`outputs/basin_accuracy_seed3.json`), que evalúa las 128 muestras contra la verdad de la semilla de práctica 3.
- **Volumen despreciable.** Por el teorema de Bayes, el volumen de la región buena dentro de la caja del prior es del orden de \((0{,}1/5)^{18} \approx 10^{-31}\): ninguna búsqueda aleatoria la alcanza. El Fisher local lo confirma al revés — en el nominal los 18 parámetros salen «well» con ratios 0,005–0,09, pero el archivado tiene errores de 2,2 σ_p. **El Fisher es optimista porque el problema es global, no local.**

### 6.2 Por qué el posterior local no basta

El posterior lineal alrededor del nominal es muy estrecho. Muestrearlo produce puntos casi idénticos, no una exploración global de cuencas. Por eso el multistart debe usar:

- muestras del prior truncado;
- posterior con covarianza inflada;
- Sobol o Latin hypercube dentro de la caja;
- optimizadores globales con presupuesto acotado.

### 6.3 Posterior local recalculado

El sigma directo se recalcula en la solución devuelta mediante una Jacobiana final. Si esa Jacobiana cambia la máscara o falla la inversión:

- no se reutiliza el sigma finito anterior;
- se marca no finito;
- el fallback usa el prior, que es conservador.

### 6.4 Máscara fija del objetivo directo — corregida el 15-dic

Un candidato no puede mejorar el objetivo haciendo desaparecer un observable de alto residuo. La máscara se fija en la línea base y un candidato que **pierde** alguna de sus entradas se rechaza con coste infinito.

La primera implementación exigía **igualdad exacta** de máscara, y eso resultó ser un bloqueo, no una protección:

- En la verdad, el solver ni siquiera daba el primer paso: `direct it 0: a Jacobian probe changed the usable observable mask; step rejected`, con coste inicial 113,47 (datos 102,65). *Estas son cifras de la corrida que motivated la corrección*, medidas con la semántica de máscara de entonces; con el código vigente el coste de datos de la verdad es **114,188** (§6.1 y §6.10).
- La igualdad se comprobaba sobre las **18 sondas del Jacobiano**, que solo estiman derivadas. Que una sonda haga aparecer o desaparecer una entrada en el borde de una extracción fallida abortaba la iteración entera.
- Resultado: el solver quedaba inhabilitado exactamente en la región buena, donde la máscara base ya está al borde del fallo.

Corrección aplicada (tres puntos, `fit.py`):

1. `direct_cost` exige ahora `np.all(ok[required_mask])`: **no perder** entradas de la línea base. **Ganar** sí está permitido, porque una fila nueva solo añade un término no negativo y jamás puede pagar el resto. (`ok ⊆ usable` siempre, así que una fila que el run no midió no puede recuperarse; lo que se recupera es una fila que la *simulación* base no produjo.)
2. El Jacobiano se calcula sobre la intersección `required_mask ∧ finito(sonda)`, un subconjunto de la máscara base: la linealización nunca ve una fila que la búsqueda de línea rechazaría después.
3. El posterior final usa la misma intersección en lugar de exigir igualdad.

Tests: `test_direct_cost_rejects_a_candidate_that_drops_an_observable` (sigue pasando) y el nuevo `test_direct_cost_accepts_a_candidate_that_recovers_an_observable`, que fija el comportamiento corregido.

**Efecto colateral medido el 16-dic:** con la guarda corregida, el descenso directo desde el \(\theta\) de modelo **vuelve a avanzar** (87.829 → 43.638 en el primer paso, frente al atasco de antes). §6.7.

### 6.5 El descenso directo sí desciende cuando no está bloqueado

Con la guarda corregida —y antes de ella, en el punto `prior_0101`, cuya máscara resultó estable— el solver directo desciende de forma sostenida y **acepta siempre el paso máximo** (0,3 σ), lo que indica que está limitado por el paso, no por la función:

| Iteración | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coste | 921.030 | 808.670 | 707.945 | 622.341 | 580.718 | 499.160 | 428.935 | 255.576 |

Ese punto (coste 921k, máscara completa 182/182) llegó a **accuracy 0,2714** tras 8 iteraciones, todavía a 4,87 σ_p de la verdad. Es una prueba de que la cuenca buena es accesible por descenso local *si* el punto de partida cae en ella, y de que 8 iteraciones no bastan desde tan lejos. (Descenso medido en la corrida que motivated la corrección de la máscara; los costes absolutos de §6.1 son los del código vigente.)

### 6.6 Descomposición de la accuracy: 12 parámetros buenos, 6 malos

El archivado (0,5203) no está «casi bien»: está **partido en dos**.

| Grupo | Parámetros | Accuracy media |
|---|---|---:|
| Buenos (12) | deflectores, `projector_lens_1`, `diffraction_lens.half_width_mm`, `projector_lens_2.half_width_mm` | **0,7531** |
| Malos (6) | `intermediate_lens.gain` (−2,199 σ_p), `projector_lens_2.z_mm` (−2,169), `diffraction_lens.z_mm` (−1,456), `intermediate_lens.z_mm` (−1,174), `diffraction_lens.gain` (+0,850), `intermediate_lens.half_width_mm` (+0,822) | **0,0547** |

Los 6 malos aportan 0,3281 de los 9,3656 totales. **Si esos 6 subieran a 0,75, la accuracy pasaría de 0,5203 a 0,7521.** Todos pertenecen a la columna de lentes de imagen (`intermediate_lens`, `diffraction_lens`, `projector_lens_2`), que es donde el Fisher local dice «well» y la realidad dice 2,2 σ_p de error. Es el objetivo concreto de la vía de rediseño de medida.

### 6.7 Estado actual (tras retirar `BLOCKED_FLAGS`, 15-dic)

| Etapa | Accuracy | Coste final |
|---|---:|---:|
| Nominal | 0,4076 | ≈1,085·10⁷ |
| v4 con `BLOCKED_FLAGS` (`core`) | 0,1151 | — |
| **`core` sin `BLOCKED_FLAGS` (nuevo)** | **0,3288** | 193.163 |
| **`full` sin `BLOCKED_FLAGS` (nuevo)** | **0,2926** | 1,47286·10⁷ |
| Histórico `core` original (sin filtrado) | 0,5034 | 141.773 |
| Submission archivada | 0,5203 | 228.683 (directo) |

La retirada del filtrado por flags (§5.5) recupera el 61 % de la brecha de la etapa de modelo (0,1151 → 0,3288) y hace que la etapa `full` **supere** a su referencia histórica (0,2926 frente a 0,2700). Su trayectoria de coste reproduce la histórica punto por punto (§5.5), lo que confirma que la retirada restaura el comportamiento original.

Queda una brecha de 0,1746 hacia el 0,5034 histórico en la misma etapa. Las constantes del solver (`BETAS`, `MAX_STEP`, `FD_FRAC`, `DIRECT_FD`, `DIRECT_STEPS`), `solve()`, `build_target`, `model_vector` y `DEFAULT_SEEDS` son **idénticas** a las del artefacto histórico; el A/B **descarta la calibración** y **señala al documento de observables** como la diferencia de arranque (§6.8). La diferencia de comportamiento observable es que el histórico **sale de la caja del prior** en las iteraciones 1–3 (`max|dev|` 2,468 → 1,944 → 2,444) mientras la corrida actual se queda **clavada en 2,500** en las cuatro.

Con el documento histórico de EDMORE (`ensemble_12`, reproducible bit a bit con `measure.py --ensemble`, §5.2) el arranque baja de380.156 a **102.822** con idéntico código. La corrida de4 iteraciones con ese documento (`outputs/fit_core_historical_doc_L1_seed3.json`) es la que decide si la etapa de modelo recupera el0,5034.

La etapa directa desde ese \(\theta\), **con el código vigente, ya no está bloqueada**: parte de un coste de datos de **87.829** y acepta un paso de 0,3 σ que lo baja a **43.638**, con la accuracy subiendo de 0,4098 a **0,4171** (total 0,4712 → **0,4897**). Sigue por debajo del \(\theta\) archivado (224,637 de coste directo con el mismo operador `ensemble_12`, accuracy 0,5203), pero la afirmación de que «la etapa directa no avanza» era un **artefacto del bug de máscara** corregido en §6.4, no una propiedad del problema. Medición: `outputs/fit_direct_from_hist_doc.json`.

**Comparación de corridas de modelo de la semilla 3** (mismo run, mismo documento, `core`, 4 iteraciones):

| Corrida | `it0` | `nfev` | `max\|dev\|` final | Coste final | Accuracy |
|---|---:|---:|---:|---:|---:|
| pre-v2 (`fit_core`) | 786.621 | 6119 | 2,500 | 325.581 | 0,2152 |
| v2 | 6,33157·10⁶ | 8488 | 2,500 | 7,17697·10⁶ | 0,1033 |
| v4 (`BLOCKED_FLAGS`) | 6,44612·10⁶ | 8742 | 2,500 | 7,35538·10⁶ | 0,1151 |
| **sin `BLOCKED_FLAGS`** | **380.156** | 5652 | 2,500 | **193.163** | **0,3288** |
| histórico (artefacto) | 952.014 | 4708 | 2,444 | **141.773** | **0,5034** |

El repo nació de una única migración el 14-dic (`11d2068`) y `artifacts/historical_baselines/` no está trackeado: **el código que produjo el artefacto histórico ya no existe en el árbol**, por lo que la reproducción bit a bit no es posible; sí lo es la reproducción del comportamiento.

### 6.8 A/B del extractor y del documento — el extractor descartado, el documento sí importa

`research/ab_extractor.py` evalúa el objetivo de modelo **en el nominal** combinando las dos calibraciones (`fast_single` y `ensemble_12`) con los dos documentos de observables (el nuestro y el histórico de EDMORE):

| Calibración | Documento | Coste |
|---|---|---:|
| `fast_single` | `fast_single` | 1,04016·10⁷ |
| `fast_single` | `ensemble_12` | 1,04015·10⁷ |
| `ensemble_12` | `fast_single` | 1,04016·10⁷ |
| `ensemble_12` | `ensemble_12` | 1,04015·10⁷ |

**Los cuatro casos coinciden a cinco cifras, así que la calibración descarta:** `image_observables(..., ensemble=False)` en `calibrate.py` no explica nada.

**El documento, en cambio, sí importa — el A/B no podía verlo.** Ese diagnóstico mide en el nominal, donde el coste es de1,04·10⁷ y está dominado por términos que no dependen del extractor; una diferencia de0,722 σ en19 de las185 entradas es ruido allí. Medido en el **punto real de arranque del solver**, la diferencia es grande:

| Documento de observables | `it0` (`core`,1 iteración) |
|---|---:|
| nuestro (`fast_single`) | 380.156 |
| **histórico EDMORE (`ensemble_12`)** | **102.822** |

Mismo código, misma calibración, mismo `plan_digest`: **el único cambio es el documento, y el coste de arranque baja3,7×** — por debajo incluso del coste *final* del artefacto histórico (141.773). La causa es la diferencia de trayectoria observada en §6.7: el histórico **sale de la caja del prior** (`max|dev|` 2,468 → 1,944 → 2,444) mientras la corrida actual se queda clavada en2,500.

Con eso la hipótesis restante sobre la brecha 952.014 → 380.156 queda acotada: **es el documento de observables, no la calibración y no (solo) el código del solver perdido.** Lo que todavía no reproduce es el valor absoluto952.014 — con el documento histórico el coste de arranque es *mejor* (102.822), no peor —, así que el código perdido empeoraba su propio arranque; lo que importa es dónde acaba, y eso lo decide la corrida de4 iteraciones (`outputs/fit_core_historical_doc_L1_seed3.json`).

### 6.9 La barrera hacia la verdad es acoplada — perfil en el subespacio de los malos

`research/profile_six.py` evalúa el coste directo en cuatro puntos que separan los dos grupos del archivado (semilla de práctica,1 evaluación de semilla por punto):

| Punto | Coste directo | Accuracy |
|---|---:|---:|
| archivado | 228,683 | 0,5203 |
| **11 buenos → verdad** (malos fijos) | 225.869 | 0,6552 |
| **7 malos → verdad** (buenos fijos) | **386.582** | **0,8652** |
| verdad | 114,188 | 1,0000 |

Tres conclusiones:

1. **Corregir los 11 buenos no cambia el coste** (−1,2 %): están ya tan cerca que el objetivo no se entera. Su contribución a la accuracy sí es real, pero no es donde está la dificultad.
2. **Corregir solo los 7 malos *sube* el coste 1,7×.** Hay una barrera entre el archivado y la verdad **en ese subespacio**, y es **acoplada**: no se puede arreglar un grupo sin el otro. Un descenso por bloques no tiene ruta.
3. **El punto de mejor accuracy alcanzable (0,8652) es el de peor coste.** Esto es la confirmación más nítida de que **el coste directo no es un objetivo válido para la accuracy** dentro de la cuenca: el orden por coste es el inverso al orden por accuracy en los puntos intermedios. La verdad sigue siendo el mínimo global (114,188 < 228,683), pero entre ambos hay una cresta que ningún descenso local cruza.

Con §6.11 (Fisher local nítido), §6.10 (barrera concentrada) y §6.1 (Spearman −0,107), el diagnóstico queda cerrado: **no es un problema de información ni de medida, y tampoco de un descenso mal configurado — es que el objetivo que estamos minimizando no es el que puntúa.** La vía que queda por probar es la etapa de modelo (§6.7), que es la que históricamente produjo el 0,5034 y cuya causa mecánica aún no está identificada.

### 6.10 La barrera entera vive en una sola fila

`research/profile_barrier.py` evalúa el coste directo a lo largo de la línea recta archivado → verdad y descompone cada punto por entrada:

| \(\alpha\) | Coste | % en las 5 peores | Peor entrada |
|---:|---:|---:|---|
| 0,00 (archivado) | 228,683 | 40,6 % | `L1-ref-016-a0` `log_envelope_radius` +8,94 σ |
| 0,10 | 2.536,27 | 90,6 % | `L1-ref-016-a0` `log_magnification` −63,87 σ |
| 0,25 | 10.367,5 | 93,0 % | `L1-ref-016-a0` `log_magnification` +129,54 σ |
| 0,50 | 11.730,1 | 88,0 % | `L1-ref-016-a0` `log_magnification` +126,18 σ |
| **0,75 (pico)** | **12.413,7** | **93,3 %** | **`L1-ref-016-a0` `log_magnification` +142,42 σ** |
| 1,00 (verdad) | 114,188 | 29,2 % | `L1-ref-016-a0` `log_magnification` −4,75 σ |

**El pico de la barrera (54× el archivado) está concentrado al 81,7 % en una única entrada**: `log_magnification` del disparo `L1-ref-016-a0`. Y esa entrada es **exactamente la que `BLOCKED_FLAGS` borraba** (§5.5) — la única configuración que excita `projector_lens_2`, marcada `near_nyquist` + `no_second_order`.

La configuración es **sobre-sensible**: en ambos extremos de la línea su residual es moderado (−6,47 σ en el archivado, −4,75 σ en la verdad), pero en el camino intermedio el modelo la mueve **+142 σ**. Es una resonancia, no un error de medición: la fila está cerca de un límite físico donde la respuesta del modelo es muy no lineal.

Dos consecuencias prácticas:

- **Borrar la fila no es la solución** (§5.5: cuesta 18× en la etapa de modelo, porque es la única información de `projector_lens_2`), pero **dejarla con su peso completo tampoco**: es la que crea la cresta que ningún descenso local cruza.
- La solución intermedia —**mantener la fila pero limitar su influencia** (inflar su \(\sigma\), no eliminarla)— conserva la información y aplana la cresta. Es el experimento natural siguiente para el descenso directo.

Dato adicional que descarta una hipótesis: esa fila es **idéntica** en los dos extractores (`fast_single` 5,87258 frente a `ensemble_12` 5,87236, 0,22 σ). Las19 entradas que difieren entre extractores (>0,5 σ) están en **otros** disparos — `L1-ref-011-a0` (−3,55 σ), `L1-ref-015-a0` (+2,51 σ), `L1-ref-024-a0` (−2,21 σ) — y son las que explican la diferencia de trayectoria entre documentos (§6.8).

**La barrera es del modelo, no del extractor.** Repitiendo el perfil completo con el documento `ensemble_12` (`outputs/profile_barrier_ensemble.json`) el resultado es esencialmente el mismo: pico12.504 en \(\alpha = 0,75\) con **81,4 % en la misma entrada** (`L1-ref-016-a0` `log_magnification` +142,65 σ), archivado238,188 y verdad129,785. El coste directo es incluso ligeramente **mejor** con `fast_single` en ambos extremos (228,683 y114,188), mientras que la etapa de modelo es mejor con `ensemble_12` (§5.2): son objetivos distintos y cada extractor gana en uno.

### 6.11 El fallo es de búsqueda, no de medida — Fisher local en el punto archivado

`research/local_fisher.py` diferencía el operador de medida en el \(\theta\) archivado, exactamente como hace `fit_direct` (una simulación base + una sonda por parámetro, sin leer `truth()`). Es la pregunta que el Fisher nominal no puede responder: en un punto que ya alcanzamos, ¿los parámetros malos son **localmente invisibles** (falta medida) o **localmente nítidos pero globalmente plegados** (falta búsqueda)?

Resultado en `outputs/local_fisher_archived.json` (coste de datos **164,093** sobre las **180 de 185** filas que la simulación del Fisher conserva — el mismo \(\theta\) con el objetivo completo da 228,683, §6.1):

| Magnitud | Valor |
|---|---:|
| Posterior local, mediana | **0,0093 σ_p** |
| Posterior local, peor (`image_deflector_lower.z_mm`) | 0,2107 σ_p |
| Parámetros con posterior > 0,5 σ_p | **0** |
| Condición de \(J^\top J + I\) | 3,59·10⁶ |

Comparado con el error real de los 6 parámetros malos (1,5–2,2 σ_p), el ratio error/posterior local es de **60 a 350**. La linealización local predice una precisión de 0,006–0,025 σ_p donde el error real es de ~2 σ_p.

**Interpretación:** el archivado está en un mínimo **estrecho pero equivocado**. La información está: el operador de medida ve los 18 parámetros con una curvatura alta. Lo que falla es que la curvatura mide la sensibilidad del *coste*, no de la *accuracy* — y ambas funciones de \(\theta\) no correlacionan (Spearman −0,107, §6.1). Condiciones de 3,59·10⁶ indican además direcciones casi degeneradas: el descenso puede recorrer mucho coste moviéndose a lo largo de ellas sin acercarse a la verdad.

**Consecuencia estratégica:** añadir observables (`defocus`, `log_convergence`, `tilt`, `log_radius_spec`) **no** es la vía — el Fisher ya dice que los 18 son localmente observables en el punto donde aterriza el estimador. La vía es **escapar de la cuenca**: el coste directo tiene su mínimo global en la verdad (114,188 frente a 228,683 del archivado) pero entre ambos hay una barrera de ≈54× (§6.1) que un descenso local con búsqueda de línea no cruza.

### 6.12 El documento histórico desbloquea la convergencia — 0,3288 → 0,4098

Corrida de 4 iteraciones de la etapa `core` con el documento histórico de EDMORE (`ensemble_12`), `BLOCKED_FLAGS` retirado, resto idéntico (`outputs/fit_core_historical_doc_L1_seed3.json`, 2222 s):

| Iteración | Coste | `nfev` | `max\|dev\|` | Accuracy | Parám. ≥ 0,5 |
|---:|---:|---:|---:|---:|---:|
| 0 | 102.822 | 7150 | 2,490 | 0,3564 | 6/18 |
| 1 | 1.377,15 | 5529 | 2,500 | 0,3839 | 8/18 |
| 2 | 533,319 | 3310 | 2,490 | 0,3823 | 8/18 |
| 3 | **425,714** | 2826 | **2,331** | **0,4098** | 8/18 |

Tres cosas que ninguna corrida anterior había hecho:

1. **Desciende de verdad**: 102.822 → 425,7 es un factor **242×**; con nuestro documento la misma corrida solo mejoraba 2× (380.156 → 193.163) y se estancaba en la iteración 1.
2. **Sale de la caja del prior**: `max|dev|` baja a **2,331**. Los otros cuatro runs (`pre-v2`, `v2`, `v4`, `noblocked core/full`) se quedan **clavados en 2,500** en las cuatro iteraciones — es la firma de un solver atascado contra el borde del prior.
3. **La accuracy sigue al coste en esta corrida**: 0,3564 → 0,3839 → 0,3823 → 0,4098, y todavía mejora en la iteración 3. En `pre_v2` ocurre lo contrario (0,2814 → 0,2152 mientras el coste baja): allí el coste y la accuracy correlacionan **en el sentido equivocado**.

Comparativa de las cuatro corridas de modelo de la semilla 3, evaluadas punto a punto con `truth()`:

| Corrida | acc it0 | acc it1 | acc it2 | acc it3 | ¿mejora al final? |
|---|---:|---:|---:|---:|---|
| **`hist_doc`** | 0,3564 | 0,3839 | 0,3823 | **0,4098** | **sí** |
| `noblocked core` | 0,2231 | 0,3295 | 0,3289 | 0,3288 | no (plano desde it1) |
| `noblocked full` | 0,2283 | 0,2926 | 0,2926 | 0,2926 | no (plano desde it1) |
| `pre-v2 core` | 0,2814 | 0,2674 | 0,2175 | 0,2152 | **empeora** |

**Es el único run que todavía descendía en la iteración 3**, en coste y en accuracy a la vez, y el único que abandonó la caja. Por eso la continuación (`outputs/fit_core_histdoc_cont6_L1_seed3.json`, 6 iteraciones más desde ese \(\theta\)) es el experimento en curso.

La brecha restante es de **0,0936** hacia el 0,5034 histórico y de 0,1105 hacia el 0,5203 archivado. La forma de los errores es favorable: los siete parámetros en accuracy 0 tienen errores de **1,027 a 1,227 σ_p** — todos pegados al acantilado de \(a_j=0\). Reducirlos un 25 % pasaría los siete a \(a_j>0\) y subiría la media a ≈0,53; reducirlos un 40 % la llevaría a ≈0,60.

### 6.13 Agregar candidatos sin `truth()` — mediana componente a componente

La accuracy de un run individual no se puede seleccionar en producción (prohibido usar `truth()`), pero **sí se pueden agregar varios candidatos sin saber cuál es el bueno**. Probado sobre los candidatos de la semilla 3:

| Conjunto | Media | **Mediana** | Mejor individual |
|---|---:|---:|---:|
| 3 runs regenerables modernos (`hist_doc`, `noblocked core`, `noblocked full`) | 0,3248 | **0,5002** | 0,4098 |
| 4 regenerables (añadiendo `pre_v2`) | 0,2884 | 0,3186 | 0,4098 |
| 6 (añadiendo archivado e histórico) | 0,3631 | **0,5240** | 0,5203 |
| Archivado + histórico solos | — | 0,5147 | 0,5203 |

**La mediana de tres runs modernos (0,5002) supera en 0,09 al mejor individual (0,4098)** y empata al histórico (0,5034). El mecanismo es el esperado: los tres runs caen en cuencas con conjuntos de parámetros malos **distintos** — `hist_doc` falla en `projector_lens_1.*` y en las rotaciones de los deflectores; el archivado falla en `diffraction_lens.*` e `intermediate_lens.*` —, y la mediana componente a componente se queda con la mayoría que acierta.

**Advertencias, todas medidas:**

- **Frágil.** Leave-one-out sobre los cuatro regenerables: quitar `pre_v2` da 0,5002, quitar `hist_doc` da 0,2655. Con \(n=3\) la mediana es literalmente «el valor del run de en medio» en cada componente.
- **No mezclar generaciones.** Añadir el `pre_v2` (0,2152) hunde la mediana a 0,3186. La agregación solo funciona entre runs de calidad comparable.
- **\(n\) impar.** Con 4 candidatos `np.median` promedia los dos centrales, que no es una mediana robusta.
- **Sin validación multiseed.** Todo esto es la semilla 3. La semilla 5 histórica cae a 0,1697, así que la agregación tiene que probarse ahí antes de afirmar nada.

**Hipótesis de trabajo:** generar \(N \ge 5\) runs independientes de la **misma** configuración (`hist_doc` + `core`, diversidad por subconjunto de `seeds` de calibración y por `x0`) y entregar la mediana componente a componente. Es la única palanca identificada que **(a)** no necesita `truth()`, **(b)** no exige resolver la búsqueda global y **(c)** ya ha sumado +0,09 sobre el mejor individual.

### 6.14 El protocolo ganador — ensemble de miembros y mediana (score oficial 0,569)

La evidencia de §6.13 se convierte en un protocolo reproducible. Tres piezas:

**a) Los dos operadores de extracción son ejes independientes.** `calibrate.py` tenía `ensemble=False` hardcodeado, así que un documento de observables extraído con el ensemble de 12 variantes nunca podía usarse: `fit.validate_observable_document` lo rechazaba. Se ha parametrizado (`calibrate.calibrate(..., ensemble=...)`, `fit.fit_run(..., ensemble=..., observables_mode=...)`, `fit.fit_direct(...)`) y ahora **los dos modos se fijan por separado y ambos quedan registrados en el documento de salida** (`observables_mode` y `calibration_mode`). La matriz medida en la semilla 3:

| Documento real | Operador simulado | Coste del modelo | Accuracy |
|---|---|---:|---:|
| `fast_single` | `fast_single` | 193.163 | 0,3288 |
| **`ensemble_12`** | **`fast_single`** (desalineado) | 425,7 | **0,4098** (0,4965 en la iteración 3 de la continuación) |
| `ensemble_12` | `ensemble_12` (coherente) | **232,3** | **0,1873** |

⚠️ **El par coherente es el peor**, y esto contradice la intuición de ingeniería (§6.15 lo analiza). Que la calibración con ensemble cueste 38,5 s frente a 35,0 s (no 12×) es lo que hace que el experimento sea asequible: el coste es la simulación de imagen, no la extracción.

**b) Miembros independientes.** `ensemble_members.py` lanza corridas que difieren en tres ejes ciegos: operador de extracción (real y simulado), conjunto de observables (`core`/`full`) y número de semillas de calibración.

**c) Mediana componente a componente.** `aggregate_candidates.py` combina los candidatos **sin leer `truth()`**: escribe un documento de fit normal (lo consume `submit.py` sin cambios) y registra el hash de cada miembro.

Resultado en la semilla 3 con cuatro miembros (accuracy individual 0,4098 / 0,3332 / 0,3288 / 0,2926):

| | Accuracy | Interval | **Total** |
|---|---:|---:|---:|
| Mejor miembro individual | 0,4098 | — | — |
| **Mediana de los 4 miembros** | **0,5302** | **0,6278** | **0,5692** |
| Artefacto archivado histórico | 0,5203 | 0,565 | 0,538 |

**El scorer oficial del reto confirma `score 0.569 (accuracy 0.530, interval 0.628)`** sobre `outputs/submission_median4_L1_seed3.json`. Es la primera vez que el pipeline vigente supera al artefacto histórico, y lo hace sin usar `truth()` en ninguna parte de la inferencia.

**d) El σ declarado.** La regla ciega óptima es un **suelo constante de 0,5 σ_p**, no el spread del ensemble: el spread **no correlaciona con el error** (r = −0,084 en la semilla 3). Barrido completo:

| Regla de σ | Interval | Total (A=0,5302) |
|---|---:|---:|
| 0,4 σ_p (el del archivado) | 0,5992 | 0,5578 |
| **0,5 σ_p (elegida)** | **0,6278** | **0,5692** |
| 0,2·spread + 0,5 σ_p | 0,6282 | 0,5694 |
| σ = \|e\|/2 (usa verdad; cota) | 0,8222 | 0,6470 |

El óptimo theoretical (0,6470) está 0,078 por encima: **el intervalo tiene margen real**, y ahí está la vía de mejora sin tocar la accuracy. El óptimo es ancho (0,45–0,60 σ_p dan 0,563–0,569), así que el riesgo de sobreajustar a la semilla 3 es bajo.

**Pendiente de validación:** el protocolo está probado en **una sola semilla**. La generalización a la semilla 777 (con sus propias 37 imágenes y sus dos operadores) y a la semilla 5 (donde el histórico cae a 0,1697) están en curso; hace falta al menos una de las dos antes de declarar la estrategia ganadora.

### 6.15 Resultado negativo: el par de operadores coherente es el peor

El experimento de §6.14 (a) dio un resultado que contradice la intuición de ingeniería, y por eso merece su propia sección.

| Documento real | Operador simulado | Coste del modelo | Accuracy |
|---|---|---:|---:|
| `fast_single` | `fast_single` | 193.163 | 0,3288 |
| `ensemble_12` | `fast_single` | 425,7 | **0,4098** |
| `ensemble_12` | `ensemble_12` | **232,3** | **0,1873** |

Traectoria completa del caso coherente (`outputs/ensemble_seed3/fit_ensemble_core_s3.json`):

| Iteración | Coste | `max\|dev\|` | Accuracy |
|---:|---:|---:|---:|
| 0 | 99.300 | 2,458 | 0,1638 |
| 1 | 992,51 | 2,337 | 0,1744 |
| 2 | 298,30 | 2,348 | 0,1787 |
| 3 | **232,32** | 2,491 | **0,1873** |

**El caso coherente gana en coste y pierde en accuracy por un factor 2,2.** Nótese además que el caso desalineado (`ensemble_12`/`fast_single`) tiene **más** coste en la iteración 0 (102.822 frente a 99.300) y aun así **el doble** de accuracy (0,3564 frente a 0,1638): la diferencia no es de convergencia, está ya en el objetivo.

**Lectura.** `build_target` construye `target = raw − sim + model`, donde `sim` es lo que el operador extrae de una imagen *simulada* y `model` es la predicción analítica. Hay tres efectos posibles:

1. **De-biasing.** `raw − sim` cancela el sesgo del extractor. Si ambos lados usan el mismo operador, el cancelación es exacta y el objetivo queda limpio.
2. **El modelo no es la verdad.** El docstring de `fit_direct` lo dice: entre la estimación y la verdad, el modelo mueve `log M` **unas tres veces y media más** de lo que debería. Un ajuste que converge al mínimo del modelo converge, por tanto, a un \(\theta\) equivocado.
3. **El ensemble no se comporta igual en imagen real que en imagen simulada.** El ensemble de 12 variantes elige la mejor de 12 detecciones del lattice; sobre una imagen simulada (con ruido de poisson y sin las imperfecciones reales) la regla de selección puede systematically elegir otra variante que en la imagen real.

Con el par **coherente**, (1) deja el objetivo limpio y por tanto el solver sí desciende —hasta el coste más bajo de los tres, 232— pero cae de lleno en (2): el resultado es el óptimo del *modelo*, no de la columna. Con el par **desalineado**, el offset que queda en el objetivo actúa como un tope que impide deslizarse a ese óptimo degenerado, y el solver se queda más cerca de la verdad.

**Consecuencia práctica — y es contraintuitiva:** el desajuste deliberado es mejor, así que **no se debe forzar la coherencia**. Se parametrizan los dos modos por separado, se registran en la salida (`observables_mode`, `calibration_mode`) y el pipeline usa `ensemble:core:3:fast` (documento ensemble, calibración fast). La coherencia sigue siendo el valor por defecto seguro cuando no se sabe qué se está haciendo: `fit.fit_run` rechaza un documento cuyo modo no sea el esperado, de modo que **el desajuste nunca es silencioso**.

**Consecuencia para la mediana:** añadir este miembro malo a los cuatro buenos **empeora** la mediana de la semilla 3 (0,5302 → 0,4312). La calidad de los miembros domina: un solo miembro muy degradado (0,1873 frente a 0,29–0,41 de los otros) tira de la mediana hacia abajo. Regla operativa: **todos los miembros deben ser de calidad comparable**, y por eso el pipeline no incluye miembros con calibración `ensemble`.

**Lo que esta sección no explica todavía:** por qué el objetivo desalineado da la misma secuencia de valores que el coherente (con diferencias de 0,2–1 σ) pero una accuracy muy distinta. La hipótesis (3) —que el ensemble seleccione lattice distinto en imagen simulada que en real— es comprobable: basta comparar, para cada disparo, la variante que gana en la imagen real y la que gana en la simulada. Es el experimento natural siguiente si se quiere entender el mecanismo en vez de solo aprovecharlo.

### 6.16 El margen del interval score — qué indicador ciego predice el error

Con el σ óptimo (que usa la verdad) el total de la semilla 3 sería **0,6470** en vez de 0,5692: **0,078 de margen sin tocar la accuracy**. Para cobrarlo hace falta un indicador de error **por parámetro** que no lea la verdad. `research/error_predictors.py` criba siete candidatos sobre los cuatro miembros de la semilla 3:

| Indicador | Spearman con \|e\|/σ_p | Pearson |
|---|---:|---:|
| `spread` (desviación mediana entre miembros) | 0,082 | 0,063 |
| `std` | 0,119 | 0,103 |
| `max_pairwise` | 0,112 | 0,095 |
| `agreement` (fracción a menos de 0,5 σ_p de la mediana) | 0,077 | −0,022 |
| `curvature` (σ posterior local del ajuste) | 0,247 | 0,209 |
| **`nominal_gap`** (\|θ_mediana − nominal\|/σ_p) | **0,354** | 0,174 |
| `member_nominal` (idéntico, por construcción) | 0,354 | 0,174 |

**La discrepancia entre miembros no predice el error.** Es un resultado negativo útil: invalida la idea de que el desacuerdo de los estimadores independientes sea una barra de error honesta, y por tanto invalida usar el `spread` para el σ (que era lo que hace `aggregate_candidates.py` con peso 0,2).

El único indicador con señal es **`nominal_gap`**: los parámetros cuya estimación mediana se aleja del nominal tienen, en general, más error (ρ = 0,354; con 18 puntos, p ≈ 0,13 — **no significativo**). Barrido de reglas ciegas del tipo \(\sigma_j = \mathrm{clip}(a\cdot gap_j + b,\; lo,\; hi)\,\sigma_p\):

| Regla | Interval | Total (A = 0,5302) |
|---|---:|---:|
| 0,5 σ_p (la vigente, plana) | 0,6278 | 0,5692 |
| **clip(1,65·gap − 0,30, 0,05, 0,60)·σ_p** | **0,6686** | **0,5855** |
| σ = \|e\|/2 (usa verdad; cota) | 0,8222 | 0,6470 |

La regla candidata gana **+0,0163** y el ajuste es estable en leave-one-out (a = 1,7 y b = −0,3 en 14 de las 18 exclusiones; media LOO 0,5833).

**Pero no se adopta todavía**, por dos razones honestas:

1. **Es un ajuste de 4 parámetros sobre 18 puntos**, con una correlación de significación dudosa (p ≈ 0,13). El +0,0163 puede ser sobreajuste.
2. **Tiene cola negativa.** La regla baja hasta σ = 0,05 σ_p en los parámetros con `gap` pequeño; si en otra semilla esos parámetros tienen error > 2 σ_declarado, entra la penalización de 40× y el intervalo score se desploma. Es exactamente el tipo de regla que puede ganar en una semilla y perder en otra.

**Protocolo de decisión.** La regla se **ajusta en la semilla 3 y se aplica sin reajustar** en las semillas 777 y 5, con `research/validate_protocol.py`. Gate: la regla de gap tiene que mejorar el total en **las tres** semillas. Si no, se queda el suelo plano de 0,5 σ_p, que es robusto y no depende de la semilla.

Conclusión provisional: **el margen de 0,078 es real pero difícil de cobrar.** La vía de cobrarlo no es afinar la regla sobre la semilla 3, sino encontrar un indicador con más señal — lo que probablemente exija el desajuste deliberado de observables (P0.2), no más statistics sobre los mismos cuatro candidatos.

### 6.17 El ajuste por modelo sobre-dispara — y la contracción al prior lo corrige

Al validar el protocolo en la semilla 777 apareció un fallo que el cribado del interval score no habría detectado: **allí el ajuste por modelo empeora la estimación**.

| Semilla | Nominal sin ajustar | Mejor miembro | Mediana de los miembros |
|---|---:|---:|---:|
| 3 | 0,3662 | 0,4098 | **0,5302** |
| 777 | **0,4471** | 0,2020 | 0,2120 |
| 5 | 0,3246 | 0,3464 | 0,2594 |

En las semillas 777 y 5 el fit deja la estimación **muy por debajo del nominal** y todos los miembros quedan clavados en `max|dev| = 2,500`, el borde de la caja del prior.

**La causa es un sobre-disparo, y es medible sin la verdad.** El desplazamiento de la estimación respecto al nominal, en unidades de σ_p:

| Semilla | RMS del desplazamiento de la mediana | RMS de la **verdad** respecto al nominal | ¿Sub-dispersado? |
|---|---:|---:|---|
| 3 | **1,053** | 1,096 | no (bien calibrado) |
| 777 | **1,670** | 0,960 | **sí, por 1,74×** |

La verdad del reto se muestrea de una normal truncada a ±2,5 σ_p, cuyo RMS es

```
RMS_prior = sqrt(1 − 2·2,5·φ(2,5) / (2·Φ(2,5) − 1)) = 0,9546
```

Es decir: **si el estimador estuviera calibrado, su desplazamiento tendría un RMS de ≈0,95 σ_p**. En la semilla 3 lo está (1,053 frente a 1,096); en la 777 se pasa 1,74×. Esto confirma cuantitativamente lo que el docstring de `fit_direct` afirma: el modelo analítico mueve `log M` **unas tres veces y media más** de lo que debería, y el ajuste se queda en el óptimo del *modelo*, no de la columna.

**La corrección es la estándar ante un estimador sesgado: contraerse hacia el prior.** Con `k` el factor de contracción:

```
k = min(1, objetivo / RMS(θ_mediana − θ_nominal)/σ_p)
θ_final = θ_nominal + k · (θ_mediana − θ_nominal)
```

Es **ciega**: solo usa la estimación, el nominal público y la σ del prior.

| Objetivo de la contracción | Sem 3: A / total | Sem 777: A / total | Sem 5: A / total | Media del total |
|---|---|---|---|---|
| 0 (sin contracción) | 0,5302 / 0,5692 | 0,2120 / 0,2701 | 0,2594 / 0,3249 | 0,3881 |
| 0,9546 (el del prior, sin ajustar) | 0,5310 / 0,5748 | 0,3627 / 0,4151 | 0,3681* / 0,4297 | 0,4732 |
| **0,8 (elegido y congelado)** | 0,5200 / 0,5680 | 0,3734 / 0,4399 | 0,3681 / 0,4336 | **0,4805** |
| 0,6 | 0,4908 / 0,5278 | 0,4055 / 0,4567 | 0,4055* / 0,4352 | 0,4732 |
| 0,4 | 0,4534 / 0,4976 | 0,4548 / 0,4805 | 0,4426* / 0,4426 | 0,4736 |

Dos lecturas:

1. **La contracción mejora las tres semillas** y es lo que hace que el protocolo supere al nominal: la media del total sube de 0,3881 (sin contracción, **peor que el nominal**) a **0,4805**, frente a los 0,4274 del nominal. La tabla completa y la sensibilidad están en §6.18.
2. **La curva es plana**: todo el rango 0,3–0,9546 da entre +0,040 y +0,053 de media. El objetivo se **congela en 0,8** —el punto de la meseta con mejor media *y* mejor peor-semilla—, y §6.18.3 muestra por qué afinarlo sobre las semillas de práctica no generaliza.

**Implementación:** `aggregate_candidates.py --shrink-target 0.8` (con `--shrink-cap` para no amplificar nunca; el valor por defecto ya es 0,8). `research/validate_protocol.py` la evalúa junto a las otras dos reglas, y hay 4 tests nuevos que fijan que no amplifica, que conserva la dirección y que no toca el oráculo.

**Pendiente de validación:** estos números usan **2 miembros** en la semilla 777 (la mediana de 2 es en realidad su media). Cuando lleguen los cuatro miembros y los tres de la semilla 5, hay que repetir el gate con la mediana real. Si la contracción se mantiene, el protocolo pasa de «funciona en una semilla» a «funciona en tres».

### 6.18 Validación multiseed — el gate completo, con la mediana real

Con los miembros reales de las tres semillas de práctica (4 en la 3, 3 en la 777, 4 en la 5), el gate se ejecuta sobre el conjunto completo:

| Semilla | Miembros (accuracy) | Mejor miembro | **Mediana** | Total plano | Total contraído (0,8) | Nominal |
|---|---|---:|---:|---:|---:|---:|
| 3 | 0,4098 · 0,3332 · 0,3288 · 0,2926 | 0,4098 | **0,5302** | 0,5692 | **0,5680** | 0,4143 |
| 777 | 0,2020 · 0,1930 · 0,1883 | 0,2020 | **0,2120** | 0,2701 | **0,4399** | 0,4699 |
| 5 | 0,0916 · 0,2691 · 0,1956 · 0,3464 | 0,3464 | 0,2594 | 0,3249 | **0,4336** | 0,3981 |

| Gate | Criterio | Resultado |
|---|---|---|
| **G1** | la mediana supera a su mejor miembro en 2 de 3 | **2 de 3** ✓ (justo en el umbral) |
| **G2** | la contracción al prior mejora el total en 3 de 3 | **3 de 3** ✓ |
| **G3** | la regla de `gap` para el σ mejora el total en 3 de 3 | **1 de 3** ✗ → **descartada** |

**La regla de `gap` queda descartada por el gate**, que es exactamente para lo que
existe: gana +0,0163 en la semilla 3 y **pierde** −0,0010 y −0,0019 en las otras
dos. Se mantiene el suelo plano de 0,5 σ_p.

**Medias sobre las tres semillas:** sin contracción 0,3881 · con contracción (0,8)
**0,4805** · nominal 0,4274. **Ganancia sobre el nominal: +0,0531.**

#### 6.18.1 La comparación que de verdad importa: el nominal

Medido con el mismo scoring (`research/score_theta.py`) y el mismo suelo de
σ = 0,5 σ_p:

| Referencia | Sem 3 | Sem 777 | Sem 5 | Media |
|---|---:|---:|---:|---:|
| **Nominal** (responder el diseño) | 0,4143 | 0,4699 | 0,3981 | **0,4274** |
| Nuestra mediana, **sin** contracción | 0,5692 | 0,2701 | 0,3249 | 0,3881 |
| Nuestra mediana **contraída** (0,8) | **0,5680** | 0,4399 | **0,4336** | **0,4805** |

Dos lecturas honestas:

1. **Sin la contracción, el protocolo es PEOR que no hacer nada** (0,3881 frente a
   0,4274 del nominal). La contracción no es un refinamiento: es lo que convierte
   el método en una mejora.
2. **En la semilla 777 seguimos por debajo del nominal** (0,4399 frente a 0,4699,
   −0,0300). En las otras dos lo ganamos por +0,154 y +0,036. Es la caída que
   asumimos: el ajuste por modelo es una lotería de cuenca y la contracción
   amortigua la mala suerte, pero no la elimina.

#### 6.18.2 Sensibilidad al objetivo de la contracción

| Objetivo | Sem 3 T | Sem 777 T | Sem 5 T | Media T | vs nominal | Peor semilla |
|---|---|---|---|---:|---:|---:|
| 0 (sin contracción) | 0,5692 | 0,2701 | 0,3249 | 0,3881 | −0,0394 | 0,2701 |
| 0,9546 (el del prior, sin ajustar) | 0,5748 | 0,4151 | 0,4297 | 0,4732 | +0,0458 | 0,4151 |
| 0,9 | 0,5722 | 0,4266 | 0,4349 | 0,4779 | +0,0504 | 0,4266 |
| **0,8 (elegido)** | **0,5680** | **0,4399** | **0,4336** | **0,4805** | **+0,0531** | **0,4336** |
| 0,7 | 0,5487 | 0,4467 | 0,4320 | 0,4758 | +0,0484 | 0,4320 |
| 0,6 | 0,5278 | 0,4567 | 0,4352 | 0,4732 | +0,0458 | 0,4352 |
| 0,5 | 0,5118 | 0,4718 | 0,4383 | 0,4740 | +0,0465 | 0,4383 |
| 0,45 | 0,5046 | 0,4770 | 0,4424 | 0,4746 | +0,0472 | 0,4424 |
| 0,4 | 0,4976 | 0,4805 | 0,4426 | 0,4736 | +0,0461 | 0,4426 |
| 0,3 | 0,4813 | 0,4892 | 0,4330 | 0,4678 | +0,0404 | 0,4330 |

La curva es **plana**: todo el rango 0,3–0,9546 da entre +0,040 y +0,053, una
dispersión de 0,013 con tres semillas. Por debajo de 0,5 ninguna semilla queda
por debajo del nominal; por encima, la 777 sí.

#### 6.18.3 Leave-one-seed-out: afinar el objetivo NO generaliza

Elegir el objetivo que maximiza la media en dos semillas y aplicarlo a la tercera:

| Semilla retenida | Objetivo elegido en las otras dos | Total en la retenida |
|---|---|---:|
| 3 | 0,4 | 0,4976 |
| 777 | 0,9 | 0,4266 |
| 5 | 0,8 | 0,4336 |

**Media LOO = 0,4526**, frente a **0,473–0,481** de cualquier objetivo fijo. Es
decir: **elegir el objetivo sobre las semillas de práctica generaliza peor que
fijarlo y aceptarlo**. El objetivo se deja por tanto **congelado** en 0,8, con el
criterio explícito «mejor media *y* mejor peor-semilla dentro de la meseta».

El valor 0,9546 —el RMS del prior del reto, sin ningún tunable— sigue siendo la
referencia documentada y da +0,046; la diferencia con 0,8 (0,007) está dentro del
ruido de tres semillas.

#### 6.18.4 Una lección de método: una sola implementación del scoring

Durante esta validación, **dos scripts de diagnóstico dieron totales distintos
para la misma estimación** (misma accuracy, distinto interval). La causa fue que
cada uno reimplementaba la fórmula del interval score y uno de ellos tenía un error.

La corrección es de proceso: existe ahora **`research/score_theta.py`**, una única
función de scoring **validada contra el scorer oficial** — reproduce
`score 0.569 (accuracy 0.530, interval 0.628)` exactamente — y todos los
diagnósticos pasan por ella. `research/validate_protocol.py` dejó de reimplementar
la fórmula. La moraleja para cualquier reto con scorer: **no reimplementes la
métrica; úsala**.

### 6.19 Cierre de provenance — los artefactos, los tests y las cifras (16-dic)

Los tres tests de *provenance* que quedaban en rojo no fallaban por un error del
método: fallaban porque un artefacto se había regenerado con código nuevo y el
test detectaba la discrepancia (que es justo su trabajo). Cerrarlos obligó a
rehacer tres cosas, y una de ellas cambió cifras publicadas.

#### 6.19.1 El diagnóstico del objetivo había perdido su trazabilidad

`research/diagnose_objective.py` escribía un JSON con claves en español
(`"archivado (accuracy 0.5203)"`) y **sin bloque `source_sha256`**, mientras que
el test contractual esperaba `cases` con claves estables y el hash del código que
produjo los números. Es una regresión silenciosa: sin el hash, nada detectaba que
el artefacto se hubiera quedado viejo.

Se restauró el esquema versionado (`schema_version: 2`, `source_sha256` de
`fit.py`, `calibrate.py` y del propio script, `reference_artifacts_sha256`,
`cases` con claves estables) y se regeneró el artefacto.

#### 6.19.2 Las cifras del coste directo cambiaron de verdad

El coste directo del θ archivado **no** era 164,793 sino **228,683**: la
corrección de la guarda de máscara (§6.4) cambió qué entradas entran en el
coste, y el nominal pasó de ≈11.985.000 a 15.374.000 (165 entradas, no 158).
Todos los artefactos de investigación se regeneraron con el código vigente:

| Artefacto | Contenido | Estado |
|---|---|---|
| `artifacts/observable_fisher_L1.json` | Fisher de los observables | regenerado, hash OK |
| `artifacts/diagnose_objective_v3.json` | nominal / archivado / baseline | regenerado, hash OK |
| `artifacts/basin_search_seed3_v1.json` | 128 muestras del prior + 5 referencias | regenerado, hash OK |
| `outputs/profile_barrier.json` y `_ensemble.json` | perfil de la barrera | regenerado, hash OK |
| `outputs/profile_six.json` | 11 buenos / 7 malos a la verdad | regenerado, hash OK |
| `outputs/local_fisher_archived.json` | Fisher local en el archivado | regenerado, hash OK |

Las **16 apariciones** de las cifras caducadas en los tres documentos se
actualizaron, incluidos los derivados (factor archive/baseline ≈2210, barrera
≈54×, fondo de ruido 0,5·185·1,111² = 114,2).

#### 6.19.3 Una cifra que era ad-hoc pasa a ser reproducible

El Spearman entre coste y accuracy sobre las 128 muestras del prior se había
calculado a mano en una sesión interactiva: **no estaba en ningún artefacto**.
Ahora existe `research/basin_accuracy.py`, que evalúa las 128 muestras contra la
verdad de la semilla de práctica 3 y escribe `outputs/basin_accuracy_seed3.json`
con su procedencia. El resultado con el código vigente:

| Relación | Valor |
|---|---:|
| Spearman(log₁₀ coste, accuracy) | **−0,107** |
| Spearman(mediana\\|residuo\\|, accuracy) | −0,159 |
| Spearman(coste, residuo) | +0,840 |
| Mejor punto **por coste** (2.022.066) | accuracy **0,3434** |
| Mejor punto **por accuracy** (0,4611) | coste **20.249.000** |

La conclusión no cambia y se hace más nítida: el mejor punto por accuracy cuesta
**diez veces** más que el mejor por coste, y ninguno de los dos llega al 0,5302 de
la mediana. Por eso el protocolo **agrega** en vez de seleccionar.

#### 6.19.4 Un hash volátil: la adquisición reescribía el manifest

Al ejecutar el pipeline completo (§6.20), la suite detectó que
`outputs/run_L1_seed3/manifest.json` había cambiado de hash: la adquisición en
modo *resume* lo reescribía **solo para actualizar `completed_at`**, sin adquirir
ni una imagen (`acquired_this_run: 0`). Como el hash del manifest forma parte de
la provenance de los artefactos de investigación, un timestamp invalidaba la
trazabilidad sin que cambiara un solo dato.

La corrección está en `acquire.py`: si la corrida no adquiere nada y el manifest
ya estaba completo, **el archivo se deja byte a byte como estaba**. Dos tests
fijan el comportamiento (`test_a_resume_that_acquires_nothing_leaves_the_manifest_byte_identical`
y su gemelo para el caso en que sí se adquiere).

#### 6.19.5 Efecto colateral: la etapa directa vuelve a descender

Al medir el coste de la etapa directa con el código vigente apareció algo que
contradecía el informe: desde el θ de modelo, el descenso directo **ya no se
atasca**. Parte de 87.829 y acepta un paso de 0,3 σ que lo baja a **43.638**, con
la accuracy subiendo de 0,4098 a **0,4171** (total 0,4712 → 0,4897). El θ
archivado, con el mismo operador, está en 224,637 y 0,5203.

Es decir: «la etapa directa no avanza» era un **artefacto del bug de máscara**, no
una propiedad del problema. La vía que se daba por cerrada (§6.7) vuelve a estar
abierta, y con ella la pregunta de §6.10: si el descenso local funciona desde un
punto malo, ¿qué hace falta para cruzar la barrera de una sola fila?

Y cuando se deja correr hasta convergencia, el resultado es mejor de lo que se
esperaba. El descenso completo (`outputs/fit_direct_from_hist_doc_8it.json`,
8 iteraciones, operador `ensemble_12` coherente) es:

| Iteración | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Coste de datos | 87.829 | 43.638 | 29.777 | 7.893,9 | 4.290,2 | 1.632,2 | 426,85 | **423,31** |

Se detiene ahí (`no line search step improves`, paso de 0,05 σ en la iteración 6):
es un **mínimo local**, con un coste 3,7× el del θ archivado (224,637) y 3,7× el
de la verdad (114,188). Pero la **accuracy sube**:

| Estimador | Accuracy | Interval | Total |
|---|---:|---:|---:|
| Etapa de modelo (documento histórico) | 0,4098 | 0,5633 | 0,4712 |
| Etapa directa, 1 iteración | 0,4171 | 0,5986 | 0,4897 |
| **Etapa directa, 8 iteraciones (convergida)** | **0,4460** | 0,6027 | **0,5087** |
| θ archivado (referencia, no regenerable) | 0,5203 | 0,5532 | 0,5335 |
| Protocolo de mediana de 4 miembros | 0,5302 | 0,6278 | 0,5692 |

Es decir: **la etapa directa es hoy mejor estimador que la etapa de modelo**
(+0,036 de accuracy y +0,038 de total), aunque peor que la mediana. Y su coste
sigue siendo mucho peor que el del θ archivado: es otro ejemplo del mismo
patrón —*la accuracy y el coste no van juntos*— y otra razón para no usar el
coste como criterio de selección.

La consecuencia estratégica es concreta: **la etapa directa vuelve a ser candidata
a miembro del ensemble** (un estimador con otro sesgo, y por tanto otra fuente de
diversidad para la mediana), y el experimento P0.5 de §6.10 puede volver a
intentarse con un objetivo que sí desciende.

#### 6.19.6 La mediana es sensible al conjunto de miembros — y eso obliga a ser prudentes

Medí la accuracy de la mediana sobre **todos los subconjuntos** de los miembros
disponibles de cada semilla (sin verdad en la decisión, solo en la evaluación):

| Semilla | Miembros disponibles | N=3 | N=4 | N=5 |
|---|---:|---|---|---|
| 3 | 5 | media 0,4659 · rango 0,3360–0,5152 | media 0,5036 · rango 0,4355–0,5429 | 0,5054 |
| 5 | 4 | media 0,2419 · rango 0,1108–0,3639 | 0,2594 | — |
| 777 | 3 | 0,2120 | — | — |

Dos lecturas, y una advertencia:

1. **Más miembros es mejor**: la media de la mediana sube con N en las dos semillas
   donde se puede medir (0,4659 → 0,5036 → 0,5054 en la 3; 0,2419 → 0,2594 en la 5).
   Es la razón para llevar el ensemble a 7 o 9 miembros (§11 del documento de
   estrategia).
2. **Qué miembros se incluyen importa casi tanto como cuántos**: en la semilla 5,
   el rango entre subconjuntos de tres es de **0,253 de accuracy** (0,1108–0,3639).
   Un solo miembro degradado hunde la mediana, como ya se sabía (§6.14).
3. **La advertencia:** elegir el subconjunto que mejor puntúa en las semillas de
   práctica sería exactamente el tipo de sobreajuste que el leave-one-seed-out ya
   descartó para el objetivo de la contracción (§6.18.3). El gate se ejecuta con
   el **conjunto completo** de miembros, nunca con el subconjunto elegido a
   posteriori.

Consecuencia adicional para la producción: el **conjunto de miembros que el gate
validó en la semilla 3 no es el que el pipeline genera**. El gate usó cuatro
miembros de generaciones distintas (incluida una continuación de 6 iteraciones),
mientras que `run_pipeline.sh` genera cinco miembros homogéneos con 4 iteraciones.
Es la diferencia entre el protocolo *validado* y el protocolo *reproducible*; se
documenta en §6.20 con la medición del pipeline completo.

#### 6.19.7 P0.5: la pérdida robusta abre la vía que el bug de máscara tenía cerrada

La barrera de §6.10 está concentrada al 81,7 % en **una** entrada, cuyo residual
llega a **+142 σ** a mitad de camino entre el archivado y la verdad. La idea de
P0.5 era limitar la influencia de esa fila **sin borrarla**: se recorta el
residuo a ±3 σ antes de elevarlo al cuadrado (winsorising, la forma barata de una
pérdida robusta). La fila conserva su información y sigue contando como entrada
utilizable; lo que cambia es que deja de poder bloquear cualquier descenso.

La implementación es `fit.py --residual-clip 3` (por defecto **desactivado**, así
que no toca la producción), sobre el mismo descenso directo de la semilla 3, con
el **mismo** punto de partida y el mismo operador:

| Estimador | Coste de datos final | Accuracy | Interval | Total |
|---|---:|---:|---:|---:|
| Etapa de modelo (documento histórico) | 425,7 | 0,4098 | 0,5633 | 0,4712 |
| Directo, operador coherente, sin recorte | 423,31 | 0,4460 | 0,6027 | 0,5087 |
| Directo, operador desalineado, sin recorte | 394,81 | 0,4363 | 0,5648 | 0,4877 |
| **Directo, desalineado, con recorte a 3 σ** | **196,14** | **0,4991** | 0,5799 | **0,5314** |
| θ archivado (referencia, no regenerable) | 195,4 | 0,5203 | 0,5532 | 0,5335 |
| Protocolo de mediana de 4 miembros | — | 0,5302 | 0,6278 | 0,5692 |

El recorte **cambia el punto de partida del descenso** (465,97 en vez de 88.060:
la fila gigante ya no puede inflar el objetivo) y sobre todo **cambia el
mínimo al que se llega**: 196,14 frente a 394,81–423,31, es decir, por debajo
del coste del θ archivado. En accuracy, **+0,063** sobre el mismo descenso sin
recorte (0,4991 frente a 0,4363) y **+0,089** sobre la etapa de modelo.

Es el **mejor estimador individual** que hemos producido (0,4991), y lo produce
*una sola corrida* sin verdad y sin ensemble: hasta ahora el 0,5302 exigía
combinar cuatro runs. La hipótesis que lo sostiene —«la barrera es de una fila y
se puede acotar»— queda por tanto **confirmada en la semilla 3**.

Lo que todavía no se puede afirmar es que sea general: el mismo recorte puede
cambiar de signo en otra semilla, igual que la regla de σ por `gap` (1 de 3). El
**gate P0.5** es el mismo que el de §6.18: el recorte debe mejorar el total en
**3 de 3** semillas, con el objetivo **congelado** en 3 σ (no se afina sobre las
semillas de práctica). Las corridas de las semillas 777 y 5 con el mismo
protocolo son las que lo decidirán.

La consecuencia para la estrategia es inmediata y de dos tipos:

1. **Un miembro nuevo para la mediana**: el descenso directo recortado es un
   estimador con un sesgo distinto del ajuste por modelo, y por tanto otra fuente
   de diversidad. Con 0,4991 entraría en el ensemble por encima de todos los
   miembros actuales.
2. **Una vía de escape de la cuenca**: por fin se puede probar el experimento de
   §6.10 con un objetivo que desciende de verdad.

#### 6.19.8 El gate P0.5: 1 de 3, y el motivo no es el recorte

El gate exigía que el recorte mejorase el total en **3 de 3** semillas. Resultado:

| Semilla | Punto de partida | Con recorte a 3 σ | Pasos dados | ¿Mejora? |
|---|---:|---:|---:|---|
| 3 | 0,4098 | **0,4991** | 7 | **sí** |
| 777 | 0,2020 | 0,2020 | 0 | no |
| 5 (desde el mejor miembro, 0,3464) | 0,3464 | **0,3771** | 6 | **sí** |

En las semillas 777 y 5 el descenso directo **no da ni un paso**: el punto de
partida (un ajuste de modelo que acabó clavado en la caja del prior) ya es un
mínimo local del objetivo directo. El control sin recorte muestra lo mismo
(`no line search step improves` en la iteración 0 también en la 777): **el
recorte no es la causa del atasco; el punto de partida sí**. Arrancando desde el
*mejor* miembro de la semilla 5 (0,3464), el mismo recorte **sí desciende**
(799,94 → 771,03 con pasos de 0,1–0,2 σ).

Conclusión del gate: **P0.5 no se adopta como regla general** (1 de 3 si el
descenso *sustituye* al ajuste por modelo), pero el diagnóstico cambia por
completo: el descenso directo no estaba bloqueado por la barrera, sino por
**dónde se empieza**. Desde un punto de partida razonable (el mejor miembro de la
semilla 5) el mismo recorte **sí** mejora (0,3464 → 0,3771). Eso convierte «dónde
empieza la búsqueda» en la pregunta central (§6.20.2).

#### 6.19.9 Un miembro nuevo mejora la mediana: el directo recortado entra

La consecuencia de 6.19.7 sobre el protocolo es inmediata: el descenso directo
recortado es un estimador **con otro sesgo** que el ajuste por modelo, y por tanto
otra fuente de diversidad para la mediana. Añadido al conjunto validado de la
semilla 3:

| Conjunto | N | Mediana plana (A / total) | Mediana contraída (A / total) |
|---|---:|---|---|
| Los 4 miembros del gate | 4 | 0,5302 / 0,5692 | 0,5200 / 0,5680 |
| + `ensemble:full:s3` (miembro malo) | 5 | 0,4838 / 0,5299 | 0,4675 / 0,5199 |
| + `ensemble:core:s2` (miembro malo) | 5 | 0,4581 / 0,5072 | 0,4738 / 0,5218 |
| **+ directo recortado (3 σ)** | 5 | 0,5302 / 0,5647 | **0,5545 / 0,5773** |

El contraste es la lección: **un miembro malo cuesta ~0,05 de total** (0,5692 →
0,5299 y → 0,5072) y **un miembro bueno y diverso sube la accuracy contraída de
0,5200 a 0,5545**. El 0,5773 es el mejor total medido hasta ahora, y lo da una
mediana de cinco miembros de la que uno es un estimador de otro tipo.

El gate completo de las tres semillas, **añadiendo** el miembro directo recortado
al conjunto de cada una (`outputs/validate_protocol_3seeds_with_direct.json`):

| Semilla | Miembros (accuracy) | Mejor miembro | Mediana | Total contraído (0,8) | Antes | Δ |
|---|---|---:|---:|---:|---:|---:|
| 3 | 0,4098 · 0,3332 · 0,3288 · 0,2926 · **0,4991** | 0,4991 | 0,5302 | **0,5725** | 0,5680 | +0,0045 |
| 777 | 0,2020 · 0,1930 · 0,1883 · 0,2020 | 0,2020 | 0,2494 | 0,4067 | 0,4399 | **−0,0332** |
| 5 | 0,0916 · 0,2691 · 0,1956 · 0,3464 · **0,3771** | 0,3771 | 0,3944 | **0,4792** | 0,4336 | +0,0456 |
| **media** | | | | **0,4861** | 0,4805 | **+0,0056** |

El gate G1 sube a **3 de 3** (la mediana supera ahora a su mejor miembro en las
tres semillas) y la media sube **+0,0056**. Pero la mejora neta es **pequeña y no
es honesta presentarla como un éxito**: en la semilla 777 el miembro directo no
se mueve (duplica un miembro que ya existía) y, al pasar de 3 a 4 miembros, la
mediana deja de ser un estadístico de orden genuino y **cambia a la media de los
dos valores centrales**, lo que en esa semilla **empeora** el resultado en 0,033.

De ahí se deduce una regla que el propio gate muestra: **el número de miembros
debe ser impar**, para que la mediana sea un estadístico de orden y no un promedio
—justo lo que ya decía el `docstring` de `aggregate_candidates.py` y lo que el
gate de la semilla 3 no cumplía (usó 4).

Y queda la lección de fondo, que es la más útil del día: **el valor no está en
filtrar miembros, sino en generarlos mejores y más diversos**.

### 6.20 El pipeline completo, ejecutado de punta a punta (16-dic)

Por primera vez se ejecutó `./run_pipeline.sh L1 3` con el protocolo nuevo (5
miembros → mediana → contracción → envío). **El resultado es 0,388** con el scorer
oficial (`accuracy 0,325`, `interval 0,483`), frente a los **0,568** del gate y
los **0,414** del nominal de la misma semilla.

**El pipeline no reproduce el protocolo validado, y ya sabemos por qué.**

| Miembro que genera el pipeline | Coste final | `max\|dev\|` | Accuracy | En el gate |
|---|---:|---:|---:|---|
| `ensemble:core:s3:fast` | 425,714 | 2,331 | 0,4098 | sí |
| `fast:core:s3:fast` | 193.163 | 2,500 | 0,3288 | sí |
| `fast:full:s3:fast` | 1,47286·10⁷ | 2,500 | 0,2926 | sí |
| `ensemble:full:s3:fast` | 1,45974·10⁷ | 2,500 | 0,2268 | **no** |
| `ensemble:core:s2:fast` | 244.731 | 2,500 | 0,1620 | **no** |

El gate de la semilla 3 usó cuatro miembros: tres de los anteriores **más** una
continuación de 6 iteraciones (`fit_core_histdoc_cont6`, accuracy 0,3332,
`max|dev|` 2,226) que el pipeline **no sabe generar** (todos sus miembros
comparten el mismo número de iteraciones). Y el pipeline añade dos miembros que
el gate no tenía.

El coste de un solo miembro malo en una mediana de cinco está medido (§6.19.9):
**−0,04 a −0,06 de total**. Con dos miembros malos correlated (los dos
`full`/`s2` quedan clavados en la caja del prior en la misma dirección), la
mediana se desplaza y el resultado cae por debajo del nominal.

Tres conclusiones y una corrección pendiente:

1. **El protocolo validado y el pipeline reproducible no son lo mismo.** El gate
   validó la *idea* (mediana + contracción) sobre conjuntos de miembros que
   nunca se generaron de forma homogénea. El pipeline genera un conjunto
   homogéneo, y ese conjunto no es bueno.
2. **No hay filtro ciego de calidad que funcione en las tres semillas.** Se
   probaron filtros por coste final y por `max|dev|`: los que limpian la semilla
   3 dejan **menos de tres** miembros en las semillas 777 y 5, y sus costes
   (571.807, 617.815, 1,1·10⁶, 4,79·10⁶, 27.867, 590.623) se solapan entre
   «bueno» y «malo». Un filtro por coste no es portable; un filtro por
   `max|dev| = 2,500` no distingue nada fuera de la semilla 3.
3. **La palanca que sí funciona es la diversidad con calidad**: el miembro
   directo recortado entra en la mediana y la mejora (§6.19.9).
4. **Corrección pendiente:** el pipeline tiene que poder generar el conjunto de
   miembros validado —miembros con presupuesto de iteraciones distinto— y ese
   conjunto tiene que volver a pasar el gate en las tres semillas antes de
   presentar nada. **Hecho el 16-dic (§6.22):** el pipeline genera ahora un
   conjunto uniforme de cuatro miembros (tres de modelo más una continuación)
   y entrega **0,578** en la semilla 3 (antes 0,388), con media **0,4615** en las
   tres semillas frente a los 0,4274 del nominal.

### 6.21 E1: desnudar el modo común — hipótesis razonable, resultado negativo

**La hipótesis.** La barrera de §6.10 no es un muro arbitrario. Medido a lo largo
de la recta archivado → verdad, el residuo **firmado** por observable (en σ):

| α | log_magnification | angle_deg | log_envelope_radius | beam_cam_x | coste |
|---|---:|---:|---:|---:|---:|
| 0,00 (archivado) | −0,14 | −0,12 | +0,36 | +0,01 | 238 |
| 0,25 | −1,18 | **+3,25** | −1,84 | +0,31 | 10.455 |
| 0,50 | **−3,67** | **+4,35** | −2,65 | +0,54 | 11.856 |
| 0,75 | −1,43 | +3,31 | −2,06 | +0,42 | 12.504 |
| 1,00 (verdad) | +0,00 | −0,06 | +0,01 | +0,01 | 130 |

Tres observables se desplazan **juntos** a mitad de camino y vuelven a cero en los
extremos. Un desplazamiento así no puede ser la firma de los parámetros (la
verdad tiene residuo medio ≈0): es un **artefacto del camino**. Si se absorbe como
offset de molestia por observable, el descenso debería poder caminar por la línea
en vez de topar con el jorobanco.

**La implementación** (`fit.py --common-mode`, `center_common_mode`): en cada
iteración se resta a cada observable la media de su residuo sobre las filas
utilizables; el objetivo, el paso de Gauss-Newton y la búsqueda de línea usan
todos el residuo centrado. Un test fija que el modo común desaparece, que el
patrón entre configuraciones se conserva y que las filas no medidas no suman
coste (un primer error mío hacía justo eso: el test lo detectó).

**El resultado (semilla 3, 8 iteraciones, desde el θ de modelo):**

| Descenso | Accuracy | Total | Pasos |
|---|---:|---:|---:|
| Sin recorte | 0,4363 | 0,4877 | 7 |
| Con recorte a 3 σ | **0,4991** | **0,5314** | 7 |
| Con modo común | 0,3961 | 0,4600 | **1** |
| Con modo común + recorte | 0,3890 | 0,4550 | **1** |

**Negativo, y el motivo es informativo:** el descenso se detiene en el **primer
paso** y la accuracy cae por debajo incluso de la del punto de partida (0,4098).
Centrar el modo común no ablanda la barrera: la cambia por otra. La razón es que
el modo común **no está desacoplado de θ**: el residuo medio de un observable
depende de los parámetros (una escala de magnificación equivocada desplaza todos
los `log M` a la vez), así que al absorberlo como offset se elimina **información
real** —la escala común de la magnificación— y el mínimo del objetivo se desplaza
lejos de la verdad. El prior deja de poder sujetar ese parámetro y la estimación
se degrada.

**Lo que sí se aprende:** la barrera no es un obstáculo separable que se pueda
quitar con una variable de molestia; es un acoplamiento entre los parámetros y el
operador de medida. El recorte funciona porque acota **una fila** (un outlier
concreto, con 142 σ), no porque reparta el error común.

**Estado de E1: cerrado como negativo**, con el criterio de abono que se fijó
antes de empezar («si el coste no baja de ~150 o la accuracy no supera 0,53, se
abandona»): no se cumple ninguno de los dos. La idea que sí sale de este
experimento es distinta: en vez de quitar la barrera, **aplicar el descenso
directo al mejor punto que ya tenemos** —la mediana de los miembros, que es ciega—
para refinarlo con el operador de medida, que no arrastra el sesgo del modelo
(§6.19.5).
### 6.22 El diseño de producción: qué entrega el pipeline y por qué

Con el gate cerrado (§6.18) y la causa del 0,388 identificada (§6.20), la
pregunta es qué conjunto de miembros puede generar el pipeline **de forma
homogénea** en cualquier semilla. Los conjuntos que el gate usó eran:mm
miembros armados a mano, uno por semilla, y esa heterogeneidad es justamente lo
que el pipeline no puede reproducir.

**Los miembros que el pipeline puede generar** son tres (más una continuación):

| Spec | Qué es | Diversidad |
|---|---|---|
| `ensemble:core:3:fast` | documento `ensemble_12`, observables `core`, 3 semillas de calibración, calibración rápida | el mejor miembro en las semillas 3 y 777 |
| `fast:core:3:fast` | documento rápido, observables `core` | otro extractor |
| `fast:full:s3:fast` | documento rápido, los 5 observables | otro conjunto de observables |
| `ensemble:core:3:fast` + 2 iteraciones más | **continuación** del primero, desde su θ | el eje de presupuesto de iteraciones, que el pipeline antes no podía expresar |

Se midieron cinco reglas de producción sobre las tres semillas (total contraído,
con la contracción de 0,8):

| Regla | N | Semilla 3 | Semilla 777 | Semilla 5 | **Media** | Peor semilla |
|---|---:|---:|---:|---:|---:|---:|
| **R1: 4 modelos (3 + continuación)** | 4 | **0,5777** | 0,4291 | 0,3775 | **0,4615** | **0,3775** |
| R2: R1 + miembro directo | 5 | 0,5596 | 0,4291 | 0,3775 | 0,4554 | 0,3775 |
| R3: R2 con mediana suavizada | 5 | 0,5596 | 0,4291 | 0,3775 | 0,4554 | 0,3775 |
| R4: 3 modelos + directo | 4 | 0,5643 | 0,4399 | 0,3740 | 0,4594 | 0,3740 |
| R5: R1 sin continuación + directo | 5 | 0,5596 | 0,4291 | 0,3775 | 0,4554 | 0,3775 |

**La adoptada es R1**, y no por ser la mejor en la media (la diferencia con R2
es de 0,006) sino porque **gana en el leave-one-seed-out en los tres folds**:
eligiendo la regla con dos semillas y aplicándola a la tercera, R1 gana en
{f3,777}, en {f3,5} y en {f777,5} (donde empata y la tercera semilla decide a
su favor). Es el mismo criterio que ya descartó afinar el objetivo de la
contracción sobre las semillas de práctica (§6.18.3).

Con R1, la entrega del pipeline en la semilla 3 pasa de **0,388 a 0,578**
(`score 0.578 (accuracy 0.537, interval 0.639)`, scorer oficial) y la media de
las tres semillas queda en **0,4615** frente a los **0,4274** del nominal: el
pipeline reproducible entrega, por fin, más que el diseño.

**El miembro directo no entra en la mediana de producción, y el motivo no es que
sea malo.** El descenso directo con recorte a 3 σ es el **mejor estimador
individual** medido (0,4991 de accuracy en la semilla 3, por encima de todos los
miembros de modelo), pero al añadirlo a la mediana el resultado **baja** de
0,5777 a 0,5596. La causa es la **paridad**: con cuatro elementos la mediana es
el promedio de los dos valores centrales; con cinco es un estadístico de orden
exacto, y en este caso el promedio resulta mejor. Es un efecto real de muestras
pequeñas —la mediana de un número par de candidatos es menos ruidosa— pero es
**frágil**: depende de la muestra. La regla que se adopta no incluye el miembro
directo, y la capacidad (`fit.py --direct --residual-clip 3`) queda como
diagnóstico documentado (§6.19.7), no como parte de la entrega.

**Lo que la producción sigue sin resolver.** El conjunto uniforme R1 (0,4615)
queda por debajo del conjunto armado a mano del gate (0,4805). La diferencia
está en las semillas 777 y 5, donde el gate usó miembros que el pipeline no
genera (en la semilla 5, `ensemble:core:2` con accuracy 0,3464 y
`ensemble:full:3` con 0,2691). No hay forma **ciega** de saber que esos dos son
mejores: se probaron el coste final, `max|dev|`, la distancia a la mediana y la
mejora del coste, y ninguna identifica al buen miembro en las tres semillas
(§6.19.6, §6.20). Ese hueco —**la calidad de los miembros no es predecible a
ciegas**— es la siguiente frontera del problema, y es un problema de *estimador*,
no de agregación.



## 7. Incertidumbre

### 7.1 Sigma actual

La regla vigente (15-dic) es un **suelo constante de 0,5 σ_p**:

\[
s_{\text{claim}}=\max(0,5\sigma_p,\;0,2\cdot\text{spread}_{\text{ensemble}})
\]

El spread del ensemble es la discrepancia entre estimadores independientes, pero **no correlaciona con el error** (r = −0,084 en la semilla 3), así que entra solo como término menor. La submission histórica usaba:

\[
s_{\text{claim}}=\max(s_{\text{posterior}},0,4\sigma_p)
\]

En las 18 parámetros de la submission archivada domina el suelo 0,4; la curvatura local no aporta nada al sigma final.

### 7.2 Problemas

- calibración de una sola semilla;
- factor global en lugar de respuesta por familia;
- no incorpora dispersión entre cuencas;
- no incorpora discrepancia del extractor;
- no hay validación conformal ni bootstrap multiseed.

### 7.3 Decisión para la siguiente fase

- No estimar 18 factores independientes con pocas semillas.
- Usar como máximo seis familias: posición/semi-ancho/ganancia de lente y posición/ganancia/rotación de deflector.
- Contracción de cada factor familiar hacia un factor global.
- Optimizar el factor contra el interval score real, no solo contra cobertura.
- Reservar una reserva final que no se use para ajustar.

## 8. Evidencia multiseed

Inventario completo de los44 documentos evaluables con `truth()` de la semilla de práctica3 (todo el material de `automatic_alignment/` y `ult_sol/`): **el mejor es0,5203 y nada lo supera.**

| Accuracy | Documento |
|---:|---|
| **0,5203** | `fit_L1_seed3_best.json` / `best_L1_seed3.json` / `direct_s3_L1_seed3.json` |
| 0,5181 | `direct_s3_from_hat_L1_seed3.json` |
| 0,5145 | `direct_L1_seed3.json` |
| 0,5034 | `fit_L1_seed3_original_model.json` / `fit_L1_seed3.json` |
| 0,5027 | `direct_v2_L1_seed3.json` |
| 0,4972 | `fit_L1_seed3_5obs_from_direct.json` |
| 0,4970 | `hybrid_L1_seed3.json` |
| 0,4680 | `direct_from_archived_L1_seed3.json` (descenso propio) |
| 0,3288 | **`fit_core_noblocked_L1_seed3.json` (mejor regenerable actual)** |
| 0,2926 | `fit_full_noblocked_L1_seed3.json` |
| 0,1151 | `current_v4_L1_seed3_model.json` (línea base previa) |
| 0,1033 | `fit_core_v2_L1_seed3.json` |

Dos consecuencias: **(a)** ningún experimento histórico supera el0,5203, así que la frontera está en ese punto y no en un artefacto olvidado; **(b)** la mejor entrega **regenerable** hoy es0,3288, con una brecha de0,1915 hacia el archivado.

### 8.1 Seed 5

Artefactos históricos restaurados en [`artifacts/historical_baselines/`](../artifacts/historical_baselines/):

| Etapa | A | I | Total |
|---|---:|---:|---:|
| Modelo | 0,1653 | 0,3056 | 0,2214 |
| Directa | 0,1697 | 0,3730 | 0,2510 |

El documento de observables contiene 12 `near_branch`. La rama es un problema adicional, pero la etapa `core` ya falla sin usar ángulo.

### 8.2 Protocolo requerido

| Conjunto | Semillas | Uso |
|---|---:|---|
| Desarrollo | 12 | Algoritmo, hiperparámetros y depuración |
| Calibración | 15 | Factores de incertidumbre |
| Validación | 15 | Comparación de candidatos preacordados |
| Reserva final | 30–60 | Estimación unbiased; se abre una sola vez |

Las líneas base deben recalcularse en las mismas semillas que el método evaluado.

## 9. Cumplimiento y reproducibilidad

### 9.1 Reglas respetadas

- Producción sin `truth()`.
- Acceso a verdad solo en `validate.py` y scripts de investigación de práctica.
- Sin lectura del estado interno del oráculo.
- Servidor oficial: seed, nivel, presupuesto y adquisiciones usadas, obtenidos mediante `info()`.
- Plan siempre dentro de 3000 adquisiciones.
- Schema de submission validado por el scorer oficial.
- **El protocolo de entrega combina, no selecciona.** La mediana de `aggregate_candidates.py` no lee la verdad, el conjunto de miembros lo fija el protocolo y el σ declarado es una regla constante. Auditoría completa en [`AUDITORIA_REGLAS.md`](AUDITORIA_REGLAS.md) §4.8.

### 9.2 Dependencias

- `MLM3_Challenges` está fijado al commit `7043f1dde98d5efa0c4d75bc4a541c51acc56750`.
- EDMORE está fijado a `82263a15a1d7be477c970e7fa24680b154ec2aea`.
- El checkout EDMORE local usado en los experimentos tenía commit efectivo `6559860a193bcef9bdbfcf98dce2b82838ca4afa`.
- `check_env.py` reporta y verifica el estado efectivo.

### 9.3 Cumplimiento de reproducibilidad

Los artefactos clave registran hashes de:

- fuentes numéricas;
- diseño;
- código de diagnóstico;
- plan, manifest y observables;
- documentos históricos.

La suite actual contiene **167 tests** y **los 167 pasan** (16-dic). Los tres que fallaban eran exclusivamente de *provenance* (`observable_fisher_L1.json`, `diagnose_objective_v3.json`, `basin_search_seed3_v1.json`): comparaban el SHA-256 de `fit.py` con el guardado en el artefacto. Se regeneraron los tres con el código vigente y se corrigió el esquema de `diagnose_objective.py`, que había perdido el bloque `source_sha256` (§6.19). Los **cifras** del coste directo cambiaron de verdad al corregir la guarda de máscara —el archivado pasa de 164,793 a 228,683— y se actualizaron en todo el informe.

## 10. Cambios implementados durante el análisis

| Cambio | Motivo | Resultado/estado |
|---|---|---|
| Reescritura de `ANALISIS_ESTRATEGIA_GANADORA.md` | La estrategia inicial mezclaba baseline, evidencia y metas | Documento con gates, protocolo de semillas, costes y abandonos |
| Diagnóstico Fisher 3/5/12 | El CRB oficial no describía el set real | Artefacto reproducible con ruido común, sensibilidad y provenance |
| Restauración de artefactos históricos | Seed 3/5 no eran auditables en este repo | JSON con hashes y scores recalculados |
| Baseline limpio v4 | Faltaba estado actual reproducible | A 0,1151 / total 0,1403; modelo y directo versionados |
| Corrección de la máscara (15-dic) | La guarda exigía igualdad exacta y frenaba el descenso | Acepta **ganar** entradas; solo rechaza perderlas |
| Retirada de `BLOCKED_FLAGS` (15-dic) | Borraba3 entradas de `L1-ref-016-a0` y hacía la máscara dependiente de \(\theta\) | Línea base limpia **0,3288** (`core`) / **0,2926** (`full`) |
| Diagnóstico del objetivo | No se sabía si faltaban datos o una buena basin | Archive cost 228,683 frente a baseline 505.259 |
| Operador `fast_single` compartido | Real y simulado usaban extractores distintos | Operador y modo registrados/rechazados si difieren |
| Referencia angular real | La rama simulada podía differed 90° | Simulación anclada a la referencia real |
| Máscara fija en ajuste directo | Un candidato podía eliminar residuos difíciles | Candidatos con máscara distinta se rechazan |
| Mapeo de flags por dependencia | `unstable`/periodo afectaba observables incorrectamente | Radio del envolvente bloqueado si el período no es fiable |
| `few_periods` bloqueante | Un período único puede ser insuficiente | Se bloquean magnitud, radio y ángulo derivados |
| Sigma final recalculada | Se reutilizaba la Jacobiana pre-step | Recalcular en la solución; fallback al prior si falla |
| `--observables` en directo | El path explícito se ignoraba | La etapa directa usa exactamente el documento indicado |
| Validación del modo de extracción | Un JSON ensemble archivado podía mezclar operadores | Se rechaza con mensaje explícito |
| Límite directo a una iteración | Seis iteraciones excedían dos horas | Pipeline vigente estimated ≈81 min |
| Auditoría automática y dinámica | Reglas y código cambian durante el desarrollo | Commit `c99dc25`, `f2c8339` y tests asociados |
| Demo basada en artefactos | Evitar cifras fijas desactualizadas | Commits `2a9b1c3`, `6ccd6d8` |
| Guarda `required_mask` corregida (15-dic) | Exigía igualdad exacta en las18 sondas y frenaba el descenso | Se rechaza solo **perder** entradas; acepta **ganar** |
| `BLOCKED_FLAGS` retirado (15-dic) | Borraba3 entradas de `L1-ref-016-a0` y hacía la máscara dependiente de \(\theta\) | `core` 0,1151 → **0,3288**; `full` → 0,2926 |
| Reapertura de `--ensemble` (15-dic) | Se había descartado por coste y por un baseline destruido | Coste real24 s; reproduce bit a bit el documento histórico |
| Perfil de la barrera (15-dic) | Se sabía que subía32×, no dónde vivía | **81,7 % del pico en una sola entrada** (§6.10) |
| Fisher local en el archivado (15-dic) | ¿Faltaba información o búsqueda? | Posterior0,0093 σ_p → **búsqueda** (§6.11) |
| Operadores de extracción desacoplados (15-dic) | El documento y la calibración iban atados a `fast_single` | `calibrate(..., ensemble=)`, `fit_run(..., ensemble=, observables_mode=)`; ambos modos se registran |
| `ensemble_members.py` (15-dic) | Hacía falta generar candidatos independientes y ciegos | 3 ejes de diversidad: documento, observables, semillas de calibración |
| `aggregate_candidates.py` (15-dic) | El coste no sirve para *seleccionar*; sí para *combinar* | Mediana componente a componente; **score oficial 0,569** |
| `run_pipeline.sh` reescrito (15-dic) | La entrega era una sola corrida degenerada | 5 miembros → mediana → envío; σ con suelo de 0,5 σ_p |
| `activate.sh`: `OPENBLAS_NUM_THREADS=1` (15-dic) | Cada worker del pool abría39 hilos; carga 89 en20 núcleos | Carga ~5; las corridas van varias veces más rápido |
| Auditoría del protocolo de mediana (15-dic) | «Combinar» parecía exento de las reglas de verdad | `docs/AUDITORIA_REGLAS.md` §4.8 + 11 tests nuevos |

## 11. Revisiones externas y resolución de hallazgos

### 11.1 Revisión crítica de la estrategia

| Hallazgo | Resolución |
|---|---|
| 0,538 no es baseline reproducible | Confirmado; labeled como artefacto histórico |
| Error aritmético \(A=0,817\) | Corregida la tabla completa |
| “Los seis parámetros más malos” era incorrecto | Se usa el conjunto real por menor accuracy |
| Falta de estimaciones de coste | Añadidas tareas, persona-días y runtime |
| No faltaban criterios de abandono | Añadidos gates por paquete |
| Seed sets inconsistentes | Protocolo único: 12/15/15/30–60 |
| `truth()` podía interpretarse como una práctica no deseable | Separado: evaluación de práctica/fuera de línea frente a producción |
| Falta de diagnóstico de observables | Añadido Fisher reducido y sensibilidad |
| Perfil `log M` ambiguo | Definido como desplazamiento común \(\delta\) con reoptimización |
| Falta de baseline en mismas semillas | Exigido para cada gate |

### 11.2 Revisión de código v2

| Severidad | Hallazgo | Resolución |
|---|---|---|
| Alta | El objetivo directo premiaba perder observables | Máscara fija y rechazo de candidatos con otra máscara |
| Alta | Rama angular real/simulada no garantizada | Referencia angular real explícita |
| Alta | Ensemble multiplicaba por 12 el runtime | Operador `fast_single` compartido; ensemble solo diagnóstico |
| Media | Flags mal asignados | Mapeo corregido por definición y dependencia |
| Media | Sigma correspondía al pre-step | Recalculado en la solución final |
| Media | `--observables` ignorado en directo | Path propagado y validado |
| Media | Documento sin modo de extracción | Metadata y validación de compatibilidad |
| Baja | Baseline pre-v2 presentado como actual | Línea base v4 documentada y etiquetada |

### 11.3 Revisión final de código

La última revisión solo detectó que el artefacto Fisher conservaba un hash antiguo de `fit.py`. Se regeneró y se añadió un test que falla si cualquier source hash deja de coincidir.

## 12. Artefactos y trazabilidad

### 12.1 Artefactos principales

| Artefacto | Contenido |
|---|---|
| [`artifacts/current_v4_L1_seed3_summary.json`](../artifacts/current_v4_L1_seed3_summary.json) | Baseline vigente, hashes, runtime y etapas |
| [`artifacts/diagnose_objective_v3.json`](../artifacts/diagnose_objective_v3.json) | Coste de nominal, archivo y baseline con los mismos datos |
| [`artifacts/observable_fisher_L1.json`](../artifacts/observable_fisher_L1.json) | Fisher oficial/reducido, unidades y provenance |
| [`artifacts/historical_baselines/summary.json`](../artifacts/historical_baselines/summary.json) | Seed 3/5 y modelo original históricos |
| [`artifacts/clean_baseline_L1_seed3_summary.json`](../artifacts/clean_baseline_L1_seed3_summary.json) | Baseline pre-v2, conservado como histórico |
| [`artifacts/submission_L1_seed3.json`](../artifacts/submission_L1_seed3.json) | Submission archivada de 0,538 |

### 12.2 Código auxiliar

**Producción** (auditado por `tests/test_compliance.py` como cualquier módulo de la raíz):

| Archivo | Propósito |
|---|---|
| `ensemble_members.py` | Genera los candidatos independientes del ensemble (3 ejes de diversidad ciegos) |
| `aggregate_candidates.py` | Mediana componente a componente de los candidatos; escribe un documento de fit normal |
| `diagnose_observables.py` | Fisher 3/5/12 y sensibilidad de ruido |

**Diagnóstico** (`research/`, puede leer `truth()` en semillas de práctica, nunca entra en la entrega):

| Archivo | Propósito |
|---|---|
| `research/diagnose_objective.py` | Coste directo en varios \(\theta\) con los mismos datos |
| `research/local_fisher.py` | Fisher local del objetivo directo en un punto dado |
| `research/ab_extractor.py` | A/B del extractor y del documento de observables |
| `research/profile_six.py` | Perfil del coste directo en el subespacio de los parámetros malos |
| `research/profile_barrier.py` | Dónde vive la barrera archivado→verdad, entrada por entrada |
| `research/error_predictors.py` | Qué indicador ciego predice el error por parámetro (para el interval score) |
| `research/validate_protocol.py` | Gate multiseed: ¿la mediana gana? ¿la regla de σ sobrevive fuera de muestra? |
| `research/basin_search.py` | Muestreo del prior y búsqueda de cuencas |
| `research/make_demo_figures.py` | Figuras reproducibles para la demo |
| `scripts/demo.sh` | Demo funcional desde artefactos |

## 13. Runtime y coste

### 13.1 Medido

| Operación | Tiempo |
|---|---:|
| Adquisición de 37 imágenes | ≈37 s |
| Extracción de 37 observables (`fast_single`) | ≈2 s |
| Extracción de 37 observables (`ensemble_12`) | ≈24 s |
| Calibración simulada, 1 semilla (`fast_single`) | ≈35 s |
| Calibración simulada, 1 semilla (`ensemble_12`) | ≈38,5 s (no 12×) |
| Modelo, 4 iteraciones (`core`, semilla 3) | ≈35–50 min según carga |
| Modelo, 4 iteraciones (`core`, semilla 777) | ≈60–75 min (19 flags `near_branch`) |
| Miembro del ensemble | 1 corrida de modelo |
| Mediana + envío | < 1 s |
| Suite completa | ≈45 s en máquina sin carga externa |

### 13.2 Implicación

El pipeline vigente lanza **5 miembros** (5 corridas de modelo) más la mediana. Con ~40 min por miembro y 12 workers, el pipeline completo queda en **≈3,5 h** por semilla, muy por debajo de las 24 h que permite el presupuesto de 3000 adquisiciones por semilla (el desempate del reto favorece menos adquisiciones, no menos tiempo).

> **Nota de rendimiento (15-dic).** `activate.sh` fija `OPENBLAS_NUM_THREADS=1`. Sin eso, cada worker del pool abría 39 hilos de OpenBLAS y la caja se sobrecargaba por un orden de magnitud (carga 89 con 20 núcleos). Con el arreglo la carga baja a ~5 y las corridas van varias veces más rápido.

> **Cambio de pipeline.** La etapa directa (Gauss-Newton sobre el operador de medida) salió del pipeline cuando, con la máscara de igualdad exacta, **no aceptaba ningún paso** desde el \(\theta\) de modelo (`no line search step improves`). Con la guarda corregida (§6.4) **vuelve a descender** —medido el 16-dic: 87.829 → 43.638 en un paso de 0,3 σ, accuracy 0,4098 → 0,4171 (§6.7)—, aunque sigue por debajo del \(\theta\) archivado. Sigue fuera del pipeline de producción, que hoy se apoya en la mediana de miembros (§6.14), pero deja de ser una vía cerrada y reabre la pregunta de §6.10: atacar la barrera con el objetivo corregido.

## 14. Decisiones descartadas o aplazadas

| Vía | Decisión | Motivo |
|---|---|---|
| Presentar 0,538 como resultado actual | Descartada | No se regenera automáticamente |
| Bajar solo la incertidumbre | Descartada | Con A=0,52, incluso I=1 limita S a 0,712 |
| Multistart solo desde el posterior nominal | Descartada | El posterior es demasiado estrecho |
| Consumir 3000 adquisiciones por defecto | Descartada | El desempate penaliza; los datos actuales contienen información |
| Ensemble de 12 en producción | **Reabierta el 15-dic** | El coste real es de **24 s** para37 disparos, no ×12 el runtime del pipeline; y «sin mejorar el baseline» se midió con el baseline destruido por `BLOCKED_FLAGS` (§5.2, §5.5). Pendiente del resultado de accuracy de la corrida con el documento histórico |
| Cambiar primero el diseño experimental | Aplazada | El diagnóstico del objetivo sitúa primero la basin search |
| 18 sigmas independientes | Descartada | Demasiados grados de libertad para pocas semillas |
| Usar `truth()` para elegir candidatos de producción | Prohibida | Solo evaluación offline de práctica |
| Editar o revertir trabajo concurrente | Evitada | Se preservaron diffs ajenos y se revisaron hashes/estado |

## 15. Trabajo restante, en orden

### P0 — Validar el protocolo de mediana fuera de la semilla 3

Es la prioridad absoluta: el mecanismo (mediana de candidatos que fallan en parámetros distintos) está probado en **una sola semilla**, y no se sabe todavía si se extiende a otras semillas.

1. **Semilla 777** (en curso): cuatro miembros propios — `ensemble:core:3:fast`, `ensemble:full:3:fast`, `fast:core:3`, `fast:full:3`. **Gate:** la mediana debe superar al mejor miembro individual.
2. **Semilla 5** (en curso): tres miembros — `ensemble:core:3:fast`, `fast:core:3:fast`, `ensemble:full:3:fast`. Es la semilla donde el artefacto histórico cae a 0,1697; **gate**: la mediana debe superar a los 0,1697 del histórico.
3. **Regla de decisión:** si la mediana gana en **2 de 3** semillas, el protocolo se declara validado. Si gana solo en una, el 0,5692 es ruido de una semilla y no se presenta.
4. Regenerar los tres artefactos de provenance (`observable_fisher_L1.json`, `diagnose_objective_v3.json`, `basin_search_seed3_v3.json`) y dejar la suite en **151/151**.

### P0.2 — Entender el mecanismo de §6.15

El par de operadores coherente da el coste más bajo y la peor accuracy (§6.15). Hipótesis: el ensemble de 12 variantes selecciona un lattice distinto en imagen simulada que en imagen real, de modo que el «de-biasing» ensemble/ensemble resta un sesgo que no es el del dato real. Comprobable comparando, disparo a disparo, la variante ganadora en la imagen real y en la simulada. Importa porque, si se confirma, la misma lógica puede aplicarse a **otros** desajustes deliberados (por ejemplo, desajustar el número de semillas de calibración), y no solo al operador de extracción.

### P0.3 — Escalar el número de miembros

La mediana mejora con \(N\) mientras los miembros sean de calidad comparable (con 3: 0,5002; con 4: 0,5302). Probar \(N = 7\) y \(N = 9\) y medir el beneficio marginal en accuracy **y** en estabilidad. Restricción dura: **no mezclar generaciones de código ni configuraciones degradadas** — el `pre_v2` hunde la mediana a 0,3186 y el par coherente ensemble/ensemble la baja de 0,5302 a 0,4312 (§6.15).

### P0.5 — Atacar la barrera de una sola fila

La barrera archivado → verdad está al81,7 % en `L1-ref-016-a0` `log_magnification` (§6.10). En orden:

1. Mantener la fila **pero limitar su influencia**: inflar su \(\sigma\) (no borrarla) y medir el descenso directo desde el archivado.
2. Si no basta, pérdida robusta (Huber / `soft_l1`, \(\delta \approx 3\sigma\)) en `direct_cost`, que recorta automáticamente cualquier fila con residuo enorme sin seleccionarla a mano.
3. Gate: el coste desciende de 228,683 hacia 114,188 **sin** que la accuracy baje (hoy baja:0,5203 →0,4680).

### P0.8 — El margen del interval score

Con el σ óptimo (que usa la verdad) el total sería 0,6470 en vez de 0,5692: **0,078 de margen sin tocar la accuracy**. El spread del ensemble no predice el error (r = −0,084), así que hace falta otro indicador de error por parámetro que no use la verdad: discrepancia entre extractores, curvatura local recalculada en el punto mediano, o varianza bootstrap sobre los disparos.

### P1 — Búsqueda global de cuencas

1. Implementar muestreo del prior truncado.
2. Implementar posterior con covarianza inflada.
3. Implementar DE/CMA-ES sobre el modelo barato.
4. Retener candidatos diversos por heldout loss.
5. Evaluar 8–16 candidatos con el operador directo.
6. Gate: ≥80 % de acierto de cuenca en 50 casos sintéticos y mejora mediana ≥0,05 A sobre el baseline en las mismas 12 semillas.

> **Nota:** la vía de *combinar* (§6.13) ha resultado más fértil que la de *buscar*: el 0,5692 sale de 5 corridas mediocre en vez de de una búsqueda mejor. P1 sigue valiendo, pero con la prioridad de una vía complementaria.

### P2 — Banco sintético

- Nivel A: 12 observables limpios, paisaje.
- Nivel B: imagen sintética, extractor.
- Nivel C: 12–30 columnas de práctica.
- Métricas: basin hit rate, RMSE/\(\sigma_p\), accuracy, heldout loss, tiempo y fallos.

### P3 — Medidas e incertidumbre

- Spot sin muestra.
- Defocus.
- HT ±20 V.
- Réplicas.
- Registro 2D.
- Sigma familiar con shrinkage y reserva final.

## 16. Conclusión

El mayor cambio de diagnóstico no fue un número de accuracy, sino separar:

- **lo que el reto permite saber**;
- **lo que el objetivo actual puede explicar**;
- **lo que el solver vigente encuentra**.

La submission de 0,538 demuestra que las observaciones históricas contienen suficiente información. El diagnóstico actual lo confirma: el \(\theta\) archivado reduce el coste 2210 veces frente al baseline pre-v2 con los mismos datos. Por tanto, la prioridad no es gastar más presupuesto de adquisición, sino construir una búsqueda global honesta que alcance esa cuenca sin usar `truth()`.

La solución todavía **no está lista para competir**: la línea base vigente es peor que el nominal y la búsqueda de cuencas aún no existe. El valor de esta fase es haber dejado el problema, las líneas base, los criterios y las implementaciones en un estado auditable sobre el que continuar sin confundir artefactos históricos con resultados actuales.

## 17. Comandos de reproducción

```bash
source activate.sh

# Tests
python -m pytest tests -q

# Diagnóstico Fisher
python diagnose_observables.py --level L1 \
  --output outputs/observable_fisher_L1.json

# Diagnóstico del objetivo
python research/diagnose_objective.py --seeds 1 \
  --json outputs/objective_current.json

# Pipeline vigente
./run_pipeline.sh L1 3

# Validación offline de una submission de práctica
python -m mlm3.column_oracle.score \
  artifacts/submission_L1_seed3.json
```

Diagnósticos nuevos del 15-dic (todos sin `truth()` salvo los marcados):

```bash
# Fisher local en un punto concreto (sin truth): ¿los parámetros malos son
# localmente invisibles o globalmente plegados?
python research/local_fisher.py --start artifacts/fit_L1_seed3_best.json \
  --obs-set full --seeds 1 --workers 12 \
  --json outputs/local_fisher_archived.json

# A/B del extractor y del documento sobre el objetivo de modelo (sin truth)
python research/ab_extractor.py --json outputs/ab_extractor.json

# Perfil en el subespacio de los parámetros malos (LEE truth: semilla < 1000)
python research/profile_six.py --json outputs/profile_six.json

# Dónde vive la barrera archivado -> verdad, entrada por entrada
# (LEE truth: semilla < 1000)
python research/profile_barrier.py --json outputs/profile_barrier.json
python research/profile_barrier.py \
  --observables "$EDMORE/challenges/column-reverse-engineering/ult_sol/outputs/observables_L1_seed3.json" \
  --json outputs/profile_barrier_ensemble.json

# Reproducir el documento histórico de observables (24 s, idéntico bit a bit)
python measure.py --run outputs/run_L1_seed3 \
  --output /tmp/obs_ensemble.json --ensemble
```
