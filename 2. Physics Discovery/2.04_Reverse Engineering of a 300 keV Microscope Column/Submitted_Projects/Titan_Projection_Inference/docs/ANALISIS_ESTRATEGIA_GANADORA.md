# Estrategia revisada para competir — Titan Column L1

> **Versión 2 — 15 de diciembre de 2026.** Este documento sustituye la estrategia inicial. Incorpora la revisión crítica, corrige la aritmética del score y separa los hechos verificados de las hipótesis todavía no probadas.
>
> La evidencia, cronología, revisiones y decisiones están consolidadas en [`INFORME_ANALISIS_Y_HALLAZGOS.md`](INFORME_ANALISIS_Y_HALLAZGOS.md).

## 0. Conclusión ejecutiva

La revisión inicial separó tres capas: suficiencia de observables, multimodalidad del problema inverso y discrepancia del extractor. **El diagnóstico `4f5dee9`, repetido con el objetivo vigente en `artifacts/diagnose_objective_v3.json`, cambia la prioridad:** con los mismos observables, el \(\theta\) archivado tiene coste directo ≈165 frente a ≈3,9·10⁵ del baseline pre-v2 y ≈1,2·10⁷ del nominal. El \(\theta\) archivado está prácticamente en el óptimo del objetivo actual. Por tanto, los datos contienen la información necesaria y el cuello de botella dominante es el **solver y su punto de partida**, no el número de adquisiciones.

Las capas siguen siendo relevantes, pero en este orden:

1. **Forma del problema inverso.** El ajuste local cae en una cuenca incorrecta. Un multistart muestreado alrededor del posterior lineal nominal no explora la otra cuenca, porque ese posterior es muy estrecho.
2. **Discrepancia del extractor y calibración.** Cuando se conoce la geometría oculta, el estimador de imágenes introduce sesgos y saltos; el operador v3 reduce esta discrepancia, pero no explica por sí solo el factor ≈2400 de coste observado.
3. **Suficiencia de observables.** La desviación posterior oficial usa 12 observables y el solver 3 o 5. Mejorar observables puede elevar el techo, pero ya no es la primera palanca: el \(\theta\) histórico demuestra que las observables actuales contienen información suficiente para alcanzar accuracy 0,52.

La prioridad defendible es, por tanto:

- **P0:** fijar una línea base reproducible y auditable, sin presentar el artefacto 0,538 como resultado del pipeline actual.
- **P1:** construir un banco sintético que separe paisaje de optimización, información de observables y error de extractor.
- **P2:** probar búsqueda global sobre el modelo barato con inicializaciones diversas; no con el posterior local estrecho. Esta es ahora la vía crítica.
- **P3:** rediseñar observables y medidas de forma dirigida, en paralelo pero sin gastar el presupuesto antes de corregir la cuenca.
- **P4:** calibrar incertidumbre por familia usando la dispersión multimodal y validación retenida.
- **P5:** congelar, evaluar en semillas no vistas y preparar la entrega.

No se debe afirmar que el reto “ya está resuelto” por el CRB/desviación posterior. Tampoco se deben fijar objetivos de accuracy 0,85–0,92 sin evidencia: son metas, no predicciones.

## 1. Hechos verificados del reto

| Hecho | Consecuencia para la estrategia |
|---|---|
| La puntuación es \(S=0,6A+0,4I\), con \(A\) la accuracy media e \(I\) el interval score medio. | La exactitud domina: con \(A=0,5203\), incluso \(I=1\) da \(S=0,7121\). |
| \(a_j=\max(0,1-|e_j|/\sigma_{p,j})\). | La accuracy solo depende del valor estimado y del error absoluto. |
| El scorer usa \(IS=4s+40\max(0,|e|-2s)\) e \(I_j=1/(1+IS/(4\sigma_p))\). | El sigma declarado óptimo para un error conocido es aproximadamente \(|e|/2\). |
| La desviación oculta se muestrea de una normal truncada a \(2,5\sigma\), por parámetro. | La caja \(\pm2,5\sigma\) es una restricción legítima y fuerte del prior. |
| `truth()` existe para semillas de práctica (`seed < 1000`) y el oráculo la rechaza en semillas secretas. | Se puede puntuar y calibrar fuera de línea; no puede formar parte de la inferencia de producción. |
| El presupuesto previsto es de 3000 adquisiciones por semilla y el desempate favorece menos adquisiciones. | 3000 es un límite, no un objetivo. |
| El diseño oficial de 37 estados declara los 18 parámetros `well` en un análisis idealizado de 12 observables por estado. | La identificabilidad es posible bajo ese modelo; algunas observables requieren condiciones adicionales que el plan actual de una imagen por estado no adquiere. |
| Las reglas prohíben leer estado interno del oráculo. | Solo se usan las llamadas públicas de control y adquisición. |

### 1.1 Evidencia nueva: el objetivo contiene la solución

El diagnóstico reproducible `research/diagnose_objective.py` evalúa el objetivo vigente sobre los mismos observables en varios puntos; su salida versionada está en `artifacts/diagnose_objective_v3.json`:

| Punto | Coste de datos directo | Residuo mediano |
|---|---:|---:|
| Nominal | ≈1,20·10⁷ | 99–319 σ |
| \(\theta\) archivado (accuracy 0,5203) | ≈165 | 0,33–1,1 σ |
| Baseline limpio pre-v2 | ≈3,90·10⁵ | 8–48 σ |

El factor ≈2210 entre el baseline y el punto archivado, usando los mismos datos y el objetivo vigente, demuestra que el solver pre-v2 se queda en una región mucho peor. La comparación principal usa las mismas 185 entradas en ambos casos; el nominal solo produce 165 porque su calibración simulada pierde más ajustes, por lo que su coste no es una comparación de máscara completamente homogénea. La prioridad es, por tanto, recuperar una inicialización y una búsqueda de cuencas correcta antes de añadir imágenes.

### 1.2 Aritmética corregida del objetivo

La igualdad \(S=0,85,\ I=0,85\) exige \(A=0,85\), no \(0,817\). La tabla completa es:

| Total objetivo \(S\) | \(I=0,85\) | \(I=0,90\) | \(I=0,95\) |
|---:|---:|---:|---:|
| 0,80 | \(A=0,767\) | \(A=0,733\) | \(A=0,700\) |
| 0,85 | \(A=0,850\) | \(A=0,817\) | \(A=0,783\) |
| 0,90 | \(A=0,933\) | \(A=0,900\) | \(A=0,867\) |

Un objetivo de 0,85 solo es alcanzable con una accuracy cercana a 0,85, salvo que también se alcance un interval score superior a 0,85.

## 2. Estado honesto y línea base

### 2.1 Resultados que no deben confundirse

| Resultado | Accuracy | Interval | Total | Interpretación |
|---|---:|---:|---:|---|
| Nominal, sigma uniforme \(0,4\sigma_p\), semilla 3 | 0,3662 | 0,4697 | 0,4076 | Baseline de la semilla 3. |
| Artefacto archivado de la semilla 3 | 0,5203 | 0,565 | 0,538 | Mejor resultado histórico; no lo regenera el pipeline actual. |
| **Línea base vigente, etapa de modelo `core`** | **0,3288** | — | — | `outputs/fit_core_noblocked_L1_seed3.json`; mejor resultado de una sola corrida. |
| **Línea base vigente, etapa de modelo `full`** | **0,2926** | — | — | `outputs/fit_full_noblocked_L1_seed3.json`; supera a su referencia histórica (0,2700). |
| **Modelo con documento histórico** | **0,4098** | — | — | `outputs/fit_core_historical_doc_L1_seed3.json`; 0,4965 en la iteración 3 de la continuación. |
| **Protocolo de mediana (4 miembros)** | **0,5302** | **0,6278** | **0,5692** | `outputs/fit_median4_L1_seed3.json`; **scorer oficial: score 0.569**. Regenerable y ciego. |
| **Pipeline vigente v4**, etapa de modelo | **0,1151** | 0,1781 | 0,1403 | Estado anterior, con `BLOCKED_FLAGS`; las cuatro iteraciones tocaban la caja del prior. **Retirado el 15-dic** (§5.5 del informe). |
| **Pipeline vigente v4**, una iteración directa | 0,1151 | 0,2039 | 0,1506 | 27,6 min; ningún paso de búsqueda de línea mejora el objetivo de máscara fija y \(\theta\) no cambia. |
| Línea base limpia **pre-v2**, etapa de modelo | 0,2152 | 0,2952 | 0,2472 | Resultado histórico anterior al operador rápido y la máscara fija. |
| Línea base limpia **pre-v2**, una iteración directa | 0,2137 | 0,3065 | 0,2508 | La etapa directa prevista de 6 iteraciones excedió el límite de 2 h; esta ejecución de una iteración sí terminó. |
| Solver original, etapa de modelo | 0,5034 | 0,5809 | 0,5344 | Artefacto histórico (`artifacts/historical_baselines/fit_L1_seed3_original_model.json`). |
| Etapa de modelo histórica reconstruida | 0,3928 | 0,4595 | 0,4195 | Artefacto reconstruido (`artifacts/historical_baselines/fit_core_big3_L1_seed3.json`); no es una ejecución limpia desde el nominal. |
| Etapa directa histórica | 0,4258 | 0,4979 | 0,4547 | Artefacto reconstruido (`artifacts/historical_baselines/direct_s3_big2_L1_seed3.json`); usa una entrada de modelo histórica. |
| Seed 5 histórica | 0,1697 | 0,3730 | 0,2510 | La etapa `core`, que no usa ángulo, ya cae a accuracy 0,1653; el documento de observables añade 12 flags `near_branch`. |

El 0,538 se produjo a partir de un punto inicial que el código actual no regenera. La bitácora documenta que la entrega histórica se seleccionó con `validate.py`; por ello es una selección fuera de línea válida para diagnóstico de práctica, pero no demuestra el comportamiento de un estimador automático en semillas secretas. Se han restaurado cinco adaptaciones históricas y el documento de observables de la semilla 5, con sus hashes, en `artifacts/historical_baselines/`; siguen siendo resultados reconstruidos, no una ejecución limpia actual. La etapa de modelo limpia y el cierre del intento se resumen en `artifacts/clean_baseline_L1_seed3_summary.json`.

**Regla:** la mejor línea base regenerable es el **protocolo de mediana sobre cinco miembros, con contracción al prior**, validado en **tres semillas de práctica** (gate cerrado el 16-dic: §6.18 del informe):

| Semilla | Miembros | Accuracy de la mediana | Total contraído (0,8) | Nominal | Δ |
|---|---:|---:|---:|---:|---:|
| 3 | 4 | 0,5302 | **0,5680** | 0,4143 | +0,154 |
| 777 | 3 | 0,2120 | **0,4399** | 0,4699 | −0,030 |
| 5 | 4 | 0,2594 | **0,4336** | 0,3981 | +0,036 |
| **media** | | | **0,4805** | 0,4274 | **+0,053** |

En la semilla 3 el score oficial del reto confirma **0,569** para la mediana sin contracción. Una sola corrida del solver da 0,3288 (`core`) o 0,4098 (con el documento de observables extraído con el ensemble de 12 variantes). El 0,5203 archivado **no lo regenera** una sola corrida, pero **sí lo supera la mediana de cuatro**. El 0,2152 / 0,2472 pre-v2 se conserva como histórico, no como estado actual. El 0,4258 es el mejor artefacto histórico directo, pero usa una entrada de modelo que el pipeline actual no regenera.

El mecanismo, en dos frases: **el coste directo no es un proxy utilizable de la accuracy, así que los candidatos no se seleccionan, se combinan** (mediana componente a componente: runs independientes caen en cuencas distintas y fallan en parámetros distintos, y la mediana cancela los atípicos); y **el ajuste por modelo sobre-dispara**, de modo que la estimación termina más lejos del nominal que la columna real, lo que se corrige contrayéndola al prior.

**Lo que queda validado y lo que no:** el protocolo está probado en **tres** semillas (3, 777 y 5), con el gate cerrado: la mediana supera a su mejor miembro en **2 de 3** (justo el umbral), la contracción mejora en **3 de 3**, y la regla de σ por `gap` queda **descartada** (1 de 3). El objetivo de la contracción (0,8) está **congelado**: afinarlo sobre las semillas de práctica generaliza peor (leave-one-seed-out: 0,4526) que cualquier valor fijo (0,473–0,481). Lo que **no** está validado es la semilla secreta: el gate mide la robustez del protocolo, no el resultado final.

Dos palancas secundarias, ambas documentadas en [`INFORME_ANALISIS_Y_HALLAZGOS.md`](INFORME_ANALISIS_Y_HALLAZGOS.md):

1. **La barrera archivado→verdad.** Está concentrada al **81,7 % en una sola entrada** (`log_magnification` de `L1-ref-016-a0`, +142 σ en el punto intermedio), que es a la vez la única información de `projector_lens_2`. No se puede quitar ni se puede dejar con peso completo: la vía es limitar su influencia (σ inflado o pérdida robusta) y medir si el descenso cruza sin que baje la accuracy.
2. **El margen del interval score.** Con el σ óptimo (que usa la verdad) el total sería 0,6470 en vez de 0,5692: 0,078 de margen sin tocar la accuracy. El spread del ensemble no sirve para predecir el error (r = −0,084), así que hace falta otro indicador de error por parámetro.

### 2.2 Dónde se pierde la accuracy

En el artefacto archivado, el déficit total es:

\[
18(1-0,5203)\approx 8,635.
\]

Los seis parámetros con menor accuracy aportan aproximadamente 5,67 puntos de ese déficit:

| Parámetro | Error | \(\sigma_p\) | Accuracy individual |
|---|---:|---:|---:|
| `diffraction_lens.z_mm` | -2,911 mm | 2,0 mm | 0,000 |
| `intermediate_lens.z_mm` | -2,348 mm | 2,0 mm | 0,000 |
| `intermediate_lens.gain` | -0,110 | 0,05 | 0,000 |
| `projector_lens_2.z_mm` | -4,338 mm | 2,0 mm | 0,000 |
| `diffraction_lens.gain` | +0,0425 | 0,05 | 0,150 |
| `intermediate_lens.half_width_mm` | 0,617 mm | 0,75 mm | 0,178 |

Los otros 12 parámetros tienen una accuracy media de aproximadamente **0,753**. Si solo los seis anteriores mejoraran a 0,90, la media total subiría únicamente a:

\[
\frac{12(0,753)+6(0,90)}{18}\approx0,802.
\]

Para alcanzar \(A=0,85\) con los otros 12 intactos, los seis necesitarían una accuracy media superior a 1,04: es imposible. Por tanto, **arreglar solo la cuenca de los seis parámetros más malos no basta**; el resto del error también debe reducirse.

### 2.3 La desviación posterior oficial no es la del pipeline actual

El análisis oficial usa 12 observables por configuración:

- posición y tilt del haz en la muestra;
- posición del haz en la cámara;
- radios y convergencia;
- magnificación, rotación y defocus.

El código actual extrae del grating un subconjunto de cinco: centro, magnificación, radio del envolvente y rotación. El diagnóstico reproducible `diagnose_observables.py`, usando el modelo nominal y los pasos finitos oficiales, produce:

| Conjunto y pesos de ruido | \(SD_{\text{posterior}}/\sigma_p\) medio | máximo | Veredictos |
|---|---:|---:|---|
| 12 observables oficiales, ruido oficial | 0,00233 | 0,0197 | 18 `well` |
| 3 actuales (`core`), pesos de `fit.py` | 0,0965 | 0,5597 | 14 `well`, 3 `coarse`, 1 `not` |
| 5 actuales (`full`), pesos de `fit.py` | 0,0599 | 0,4309 | 16 `well`, 2 `coarse` |
| 5 actuales, ruido oficial en esas coordenadas | 0,0887 | 0,4472 | 14 `well`, 4 `coarse` |
| 5 actuales, sensibilidad de centro/ángulo del extractor | 0,0949 | 0,6006 | 14 `well`, 3 `coarse`, 1 `not` |

La cuarta fila es la comparación más homogénea: mantiene el ruido oficial y solo reduce el conjunto de observables. La quinta es una **sensibilidad híbrida**: sustituye el sigma de centro por 5,6 µm y el ángulo por su suelo de 0,2°, pero conserva los pesos de `fit.py` para magnificación y radio.

Hay tres límites que impiden interpretar estas cifras como una promesa de score:

1. El análisis oficial de 12 observables es **idealizado y multicondición**: algunas coordenadas requieren muestra fuera, difracción o series de defocus; no significa que las 37 imágenes actuales contengan toda esa información.
2. El mapeo del radio del envolvente de la imagen al radio del spot del modelo es aproximado.
3. La coordenada de posición del modelo es el rayo jefe, mientras el extractor mide el centroide de intensidad de la imagen; compartir el mismo sigma no elimina esa diferencia de Jacobiano.
4. El diagnóstico lineal no modela la canonicalización angular módulo 90° ni los errores de rama; es un diagnóstico nominal del paisaje, no el Fisher exacto del extractor.

Aun así, la desviación posterior oficial no puede usarse como justificación directa de la accuracy actual: el conjunto reducido multiplica por unas 22 veces el ratio máximo, incluso bajo los pesos configurados más favorables del ajuste.

### 2.4 Inconsistencias concretas del operador de medida

La inspección del código revela dos problemas que deben corregirse antes de atribuir el fallo exclusivamente al optimizador:

1. **Medición real y calibración simulada no usan el mismo extractor.**
   - Antes de v3, `measure.measure_run()` usaba por defecto el ensemble de 12 variantes y `calibrate.image_observables()` una sola.
   - v3 usa la misma variante rápida y determinista en ambos lados; el ensemble queda disponible solo como diagnóstico.
   - La convergencia operatoria anterior estimaba, por tanto, el sesgo de otro extractor.
2. **La continuidad angular solo se aplica a las observaciones reales.**
   - `measure_run()` desenvuelve los ángulos respecto a la primera imagen.
   - La calibración simulada no aplicaba `unwrap_angles()` antes de la corrección v2.
   - El documento histórico de la semilla 5 tiene 12 filas `near_branch`. Esto añade un fallo en la etapa directa, pero **no explica el colapso principal**: la etapa `core`, que no consume ángulo, ya obtiene accuracy 0,1653.

Además:

- en producción rápida se registran `near_nyquist`, `no_second_order`, `few_periods` y `few_variants`; `unstable` solo puede emitirse en el modo ensemble, porque requiere comparar variantes;
- cuando el período no es fiable, el radio del envolvente también se invalida porque su filtro se deriva de `period_px`;
- el sigma local directo usa fallback al prior si no puede recalcularse en la solución final;
- el setup ya fija commits exactos, pero no modifica un checkout existente: hay que verificar y reportar el commit EDMORE efectivo, que puede diferir del pin publicado.

La corrección debe usar una única función de extracción para imágenes reales y simuladas, compartir la convención angular, aplicar los flags de calidad y fallar de forma explícita ante sigmas no finitas. En el árbol de trabajo v2/v3, producción usa una variante rápida y determinista en ambos lados; el ensemble de 12 variantes queda como modo diagnóstico, porque multiplicaba por 12 el coste del ajuste directo. La rama simulada se ancla a la primera referencia angular real incluso si esa configuración simulada falla. El ajuste directo usa una máscara fija y recalcula la sigma en la solución final; `run_pipeline.sh` limita la etapa directa a una iteración para no repetir el overrun de dos horas; una iteración directa v4 tarda 27,6 min y actualmente no acepta pasos. Falta medir el efecto multiseed. Este trabajo tiene prioridad P0/P1 y es más barato que una campaña de adquisiciones.

## 3. Prioridades revisadas

### P0 — Baseline reproducible, servidor correcto y cumplimiento auditable

**Estado parcial (15 de diciembre de 2026):** los commits `c99dc25` y `f2c8339` ya incorporan la auditoría de cumplimiento, la cobertura dinámica de producción, la identidad pública del servidor, el control de presupuesto, la reorganización de prototipos y el pin de dependencias. El árbol de trabajo v2/v3 añade un operador de extracción rápido de una variante compartido por datos reales y simulados, una referencia angular real común, una máscara fija para el ajuste directo, el enmascaramiento por flags de calidad, una sigma recalculada en la solución final y un fallback finito. Quedan pendientes medir su impacto multiseed, completar la regresión end-to-end del pipeline vigente y corregir la selección de cuenca.

**Objetivo:** que una persona pueda ejecutar el pipeline desde cero y obtener métricas auditables en una semilla de práctica, sin selección manual.

**Trabajo:**

1. Ejecutar desde un directorio limpio el diseño, adquisición, observables, ajuste y submission.
2. Registrar por semilla:
   - digest del plan;
   - número y estado de adquisiciones;
   - identificador y seed obtenidos de la API pública;
   - observables disponibles y flags;
   - coste y tiempo de cada etapa;
   - número de evaluaciones del modelo y de imágenes;
   - \(\theta\), sigma local, accuracy y total fuera de producción.
3. Conservar la submission archivada como regresión histórica, pero marcarla como artefacto no regenerado por el pipeline actual.
4. Auditar estáticamente que el código de producción no llama `truth()`, no importa `validate.py` y no toca atributos internos del oráculo.
5. Probar el camino `--backend server`, incluyendo:
   - lectura de nivel, seed, presupuesto y adquisiciones ya usadas mediante `info()`;
   - rechazo de un plan que exceda 3000;
   - coincidencia entre seed del manifest, documento de ajuste y submission.
6. Unificar la extracción real y simulada:
   - misma variante de extracción rápida;
   - misma continuidad angular;
   - invalidación correcta de caché;
   - misma política de flags.
7. Añadir regresiones para el cruce angular de \(-45^\circ\), para una calibración independiente y para sigma local no finita.
8. Verificar y registrar los commits efectivos de `MLM3_Challenges` y EDMORE; el pin ya está definido, pero un checkout preexistente puede conservar otra versión.

**Puerta de salida:**

- El pipeline limpio de la semilla 3 termina sin intervención manual.
- El score de línea base coincide con el registrado, dentro de una tolerancia definida.
- Una repetición produce los mismos observables y el mismo ajuste.
- Un test automático cubre el camino de servidor y el presupuesto.
- El código de producción no puede leer la verdad.

**Costo estimado:** 1–2 persona-días, una vez la disponibilidad de EDMORE y el harness estén estables.

### P1 — Banco sintético para separar las tres capas

El banco evita gastar una imagen completa por cada hipótesis y permite ejecutar decenas o cientos de casos.

#### Nivel A — Modelo y paisaje

1. Muestrear \(\theta\) desde la misma normal truncada a \(2,5\sigma\).
2. Generar los 12 observables limpios con `NominalModel`.
3. Ajustar desde el nominal usando, por separado:
   - los 12 observables;
   - el conjunto actual de 5;
   - el conjunto `core` de 3.
4. Repetir para al menos 50 casos sintéticos.

Este nivel responde: ¿el fallo es realmente no encontrar la cuenca correcta, o el conjunto de observables no identifica \(\theta\) cerca del nominal?

#### Nivel B — Extractor sobre imágenes sintéticas

1. Fijar \theta en un modelo público, sin usar una columna oculta.
2. Simular las 37 imágenes y extraer los observables con `measure.py`.
3. Comparar esos observables con los del modelo y cuantificar sesgo, varianza y saltos por configuración.
4. Repetir con varias realizaciones de ruido.

Este nivel responde: ¿cuánto pierde el estimador por su propia discretización, umbrales y FFT?

#### Nivel C — Columnas de práctica

1. Ejecutar el pipeline actual sobre 12 semillas de desarrollo.
2. Medir el mismo conjunto de métricas que en A y B.
3. Conservar las semillas restantes para validación.

#### Métricas obligatorias

- tasa de acierto de cuenca;
- RMSE normalizado por \(\sigma_p\);
- accuracy individual y media;
- coste de entrenamiento y de validación retenida;
- número de evaluaciones, tiempo y fallos;
- discrepancia observable–modelo por configuración;
- modificación del resultado al excluir configuraciones defectuosas.

**Puerta de salida:**

- El banco identifica de forma reproducible cuál de las tres capas explica la mayor parte de la brecha.
- Existe una métrica objetiva para comparar algoritmos sin consultar `truth()` en producción.
- Las semillas de desarrollo quedan congeladas antes de calibrar incertidumbre.

**Costo estimado:** 2–4 persona-días, incluido un banco de al menos 50 casos de Nivel A.

### P2 — Búsqueda global sobre el modelo barato

El punto de partida local sigue siendo útil, pero no debe ser el único. La búsqueda global debe generar cuencas distintas de forma explícita.

#### 2.1 Candidatos iniciales

Ejecutar, en este orden:

1. **MAP lineal desde el nominal**, como referencia y diagnóstico.
2. **Muestreo del prior completo**: por ejemplo, 512–2048 puntos de la prior truncada.
3. **Posterior con varianza inflada**: se infla la covarianza local con escalas 2, 4 y 8; no solo escala 1.
4. **Puntos dentro de la restricción de caja**: muestreo latino hipercúbico o Sobol dentro de \(\pm2,5\sigma\).
5. **Perfil de un desplazamiento común de `log M`**: introducir una variable latente \(\delta\), añadirla a todos los `log M` predichos y, para cada valor de \(\delta\), reoptimizar los otros parámetros. No es un escaneo 1D sin reoptimización ni un único valor común de `log M` para todos los estados.

Retener entre 16 y 64 candidatos diversos por el coste del modelo barato y por distancia en espacio normalizado.

#### 2.2 Optimizadores globales

Comparar al menos dos familias:

- Differential evolution con bounds;
- CMA-ES o una variante disponible de evolución diferencial;
- salto entre cuencas (*basin hopping*) como tercera opción si el tiempo lo permite.

Presupuesto inicial por semilla:

- máximo 5.000–10.000 evaluaciones del modelo barato;
- población de 64–128;
- terminación por convergencia, presupuesto alcanzado o estancamiento.

Una evaluación del modelo público cuesta aproximadamente 0,21 s en la máquina de referencia; 10.000 evaluaciones son unos 35 min en serie y menos con paralelismo.

#### 2.3 Selección de candidatos sin verdad

1. Dividir las 37 configuraciones en ajuste y validación, o usar validación cruzada.
2. Ajustar cada candidato en el subconjunto de ajuste.
3. Clasificarlo por pérdida robusta en el subconjunto retenido más el prior.
4. Llevar solo 8–16 candidatos al operador de imagen directo.
5. Refit final con todas las configuraciones tras elegir el método, no el artefacto afortunado de una semilla.

No se elige el candidato final por `truth()`. En una semilla de práctica, la verdad solo mide el resultado después de que el criterio automático haya congelado su orden.

#### 2.4 Criterios de cierre y abandono

- La búsqueda encuentra la cuenca correcta en al menos 80 % de 50 casos sintéticos del Nivel A.
- Antes de comparar, ejecutar el baseline actual en las mismas 12 semillas de desarrollo; la nueva búsqueda debe mejorar su accuracy mediana al menos 0,05.
- La mejora persiste en validación retenida.
- Si dos métodos distintos y un total de 20.000 evaluaciones por semilla no superan el 80 %, se abandona el refinamiento del optimizador y se pasa al rediseño de observables y medidas.

**Costo estimado:** 3–5 persona-días de implementación y una campaña de al menos 12 semillas.

### P3 — Rediseño de observables y medidas dirigidas

Esta vía debe ejecutarse en paralelo conceptual con P2 porque—aunque se encuentre la cuenca correcta—los cinco observables actuales pueden seguir limitando la exactitud.

#### 3.1 Calcular primero el Fisher del conjunto real de observables

Antes de añadir imágenes:

1. Calcular el Fisher del conjunto de 3, 5 y 12 observables.
2. Calcular el SVD de los Jacobianos para identificar direcciones casi no observables.
3. Comparar esos modos con las direcciones de error de la semilla 3 y con el modo común de `log M`.
4. Elegir estados y observables por reducción real de la covarianza, no por intuición.

#### 3.2 Candidatos de medida

| Medida | Observable esperado | Uso |
|---|---|---|
| Spot sin muestra | Posición, radio y forma del spot; deriva y centro de cámara. | Romper ambigüedades de posición y ganancia. |
| Serie de defocus | Matriz de transferencia, defocus y magnificación más estable. | Separar posiciones y foci de ganancias. |
| HT \(\pm20\) V | Respuesta cromática. | Separar escala, ganancia y deriva de magnificación. |
| Replicación de estados sensibles | Varianza real del extractor. | Estimar ruido y detectar `flips`. |
| Registro 2D de la red | Periodo, fase, rotación y anisotropría subpíxel. | Reducir sesgo de FFT y de par de picos. |
| Deflectores en varios campos | Desplazamiento, ganancia y rotación. | Romper correlaciones de los deflectores. |

#### 3.3 Diseño incremental

No añadir las 3000 imágenes. Empezar con:

- 37 estados base;
- spot sin muestra en un subconjunto de 8–12 estados de alta información;
- serie de defocus en 5–8 estados;
- HT \(\pm20\) V en 3–5 estados;
- réplicas de la configuración frágil y de 4–6 estados representativos;
- registro 2D sin adquisiciones adicionales.

Esto mantiene un presupuesto típico de 60–120 adquisiciones. Solo pasar a 100–300 si la curva score/adquisiciones lo justifica.

#### 3.4 Puerta de salida

- Cada observable nuevo tiene sigma empírico y sesgo residual medidos.
- El Fisher del conjunto real mejora de forma material.
- En al menos 10 semillas, la mediana de accuracy mejora al menos 0,03–0,05 sin sobreajustar el conjunto de ajuste.
- Si una medida no mejora score ni validación en 10 semillas, se elimina.

### P4 — Incertidumbre calibrada y multimodal

#### 4.1 Qué debe representar el sigma

La curvatura local mide solo el error estadístico bajo un modelo correcto. La sigma declarada debe combinar al menos:

1. **sigma local**: covarianza del ajuste o bootstrap de la verosimilitud;
2. **discrepancia de modelo/extractor**: error sistemático por configuración;
3. **dispersión entre cuencas**: desacuerdo entre candidatos válidos;
4. **sigma de familia**: factor compartido por tipos de parámetro.

Si el estimador no puede distinguir dos cuencas, la sigma de los parámetros afectados debe ampliarse aunque la curvatura local sea pequeña. Declarar una sigma estrecha en una semilla mal resuelta es una de las formas más rápidas de perder el 40 % del score.

En la submission archivada, el suelo uniforme `0.4 × prior_sigma` domina las 18 sigmas declaradas: la curvatura local no aporta ningún valor al sigma final. Esto confirma que el sigma actual es una calibración global de una sola semilla, no una incertidumbre multifuente.

#### 4.2 Calibración por familia con contracción

Con 15 semillas de calibración y 15 de validación no es seguro estimar 18 factores independientes. Usar como máximo seis familias:

- posición de lente;
- semi-ancho de lente;
- ganancia de lente;
- posición de deflector;
- ganancia de deflector;
- rotación de deflector.

Cada factor familiar se contrae hacia un factor global. El factor se optimiza directamente contra el interval score real, no solo contra cobertura nominal.

#### 4.3 Protocolo de validación

1. Seleccionar el factor familiar en el conjunto de calibración (15 semillas).
2. Evaluar cobertura e interval score en el conjunto de validación (15 semillas); si se usa para elegir entre candidatos, deja de ser un conjunto de generalización.
3. Congelar factores y método y repetir una sola vez en la reserva final (30–60 semillas).
4. Si un factor familiar no mejora el interval score retenido, usar el factor global.

**Puerta de salida:**

- El intervalo retenido mejora o iguala al suelo global actual.
- La cobertura se acerca a la nominal sin anchos innecesarios.
- La sigma de los parámetros multimodales es mayor que la de los unimodales.
- No se modifica la calibración después de mirar el conjunto de reserva.

### P5 — Validación final y entrega

1. Congelar código, plan, hiperparámetros y calibración.
2. Evaluar 30–60 semillas de práctica nunca usadas para ajustar.
3. Reportar media, mediana, desviación, percentiles y peor semilla.
4. Recalcular el mapa de identificabilidad con el Fisher del diseño y observables realmente usados.
5. Ejecutar el camino de servidor con un servidor de prueba secreto simulado.
6. Documentar:
   - resultado archivado frente a pipeline limpio;
   - ablación nominal/modelo/directo/observables/medidas;
   - coste en tiempo y adquisiciones;
   - fallos y casos multimodales;
   - límites de generalización.
7. Reservar tiempo acotado para informe y demo; no mezclarlos con la fase técnica.

## 4. Matriz de experimentos

| ID | Hipótesis | Experimento | Métrica principal | Puerta |
|---|---|---|---|---|
| E0 | El pipeline actual es reproducible | Ejecución limpia y repetición | score, \(\theta\), tiempo | Igualdad dentro de tolerancia |
| E1 | El fallo principal es el paisaje | Banco A con 12 observables | tasa de cuenca | ≥80 % en 50 casos |
| E2 | Los 5 observables son insuficientes | Banco A con 3/5/12 | Fisher y tasa de cuenca | Mejora clara de 5→12 |
| E3 | El extractor limita la exactitud | Banco B | sesgo y varianza por observable | Error cuantificado |
| E4 | El prior encuentra otra cuenca | DE/CMA-ES + inicios desde el prior | score de validación retenida | +0,05 A en 12 semillas |
| E5 | `log M` separa modos | Perfil con reoptimización | tasa de acierto de cuenca | ≥80 % o abandono |
| E6 | Spot/HT/defocus rompen la degeneración | Diseño dirigido | accuracy y Fisher | +0,03–0,05 A |
| E7 | El extractor 2D reduce sesgo | Registro subpíxel | error de periodo/ángulo | Mejora en configuración frágil |
| E8 | Sigma familiar mejora el intervalo | Calibración contra scorer | interval retenido | Mejora sobre global |
| E9 | El resultado generaliza | Reserva de 30–60 semillas | media y percentiles | Intervalo de confianza y varianza reportadas |

## 5. Protocolo de semillas

Para evitar sobreajuste accidental:

| Conjunto | Semillas sugeridas | Uso |
|---|---:|---|
| Desarrollo | 12 | Corrección de código, elección de algoritmo e hiperparámetros. |
| Calibración | 15 | Ajuste de los factores de incertidumbre; no se eligen aquí nuevos modelos. |
| Validación | 15 | Comprobación de la calibración y decisión final entre candidatos preacordados. |
| Reserva | 30 | Estimación final del score esperado; no se modifica nada tras abrirlo. |
| Expansión opcional de la reserva | Hasta 60 | Si la varianza o el intervalo de confianza son demasiado amplios. |

No se debe reportar la media de las 12 semillas de desarrollo como rendimiento esperado. Toda configuración que se haya observado al ajustar un resultado debe quedar fuera de la reserva. El protocolo mínimo son 72 semillas: 12 de desarrollo + 15 de calibración + 15 de validación + 30 de reserva. Las 15 de calibración no sustituyen a la reserva. Con el ajuste directo v2, el protocolo completo exige decenas de horas de cómputo; debe paralelizarse por semilla sin compartir del todo la memoria.

## 6. Coste y capacidad

Valores medidos en la máquina de referencia; deben reconfirmarse en CI y en la máquina final:

| Operación | Coste aproximado |
|---|---:|
| Adquisición de 37 imágenes | ≈37 s |
| Extracción de 37 observables | ≈8,5 s |
| 1 calibración con 1 imagen simulada, operador rápido v2 | ≈45 s |
| 1 calibración con 3 imágenes simuladas, operador rápido v2 | ≈134 s |
| 1 evaluación del modelo público | ≈0,21 s |
| 1 Jacobiano del modelo | ≈7,7 s en serie |
| 1 iteración del ajuste por modelo | ≈2–17 min según paralelismo |
| 1 iteración del ajuste directo | ≈15–30 min con 3 semillas, operador rápido v2 y carga compartida |

Estimación de trabajo:

| Paquete | Persona-días |
|---|---:|
| P0 reproducibilidad y servidor | 1–2 |
| P1 banco sintético | 2–4 |
| P2 búsqueda global | 3–5 |
| P3 observables y medidas | 3–6 |
| P4 incertidumbre | 2–4 |
| P5 validación, informe y demo | 2–3 |
| **Total aproximado** | **13–24** |

La búsqueda y el rediseño de medidas pueden solaparse si hay más de una persona. Con una sola persona, P1 decide primero qué paquete ofrece más impacto.

## 7. Criterios de cierre y abandono

### 7.1 Gates técnicos

| Gate | Criterio |
|---|---|
| Reproducibilidad | Pipeline limpio y repetido con métricas iguales dentro de tolerancia. |
| Identificabilidad real | Fisher del conjunto usado, no solo del diseño oficial de 12 observables. |
| Cuenca | ≥80 % de aciertos en 50 casos sintéticos y mejora en 12 semillas reales. |
| Medición | Mejora de accuracy y de validación retenida; no solo menor coste de entrenamiento. |
| Generalización | Reserva de 30 o más semillas sin ajustes posteriores. |
| Cumplimiento | Producción sin `truth()`, sin estado interno y dentro del presupuesto. |

### 7.2 Criterios de abandono

- **Búsqueda global:** si dos métodos y 20.000 evaluaciones por semilla no alcanzan 80 % de acierto de cuenca, no añadir más variantes del mismo optimizador.
- **Medidas dirigidas:** si una medida no mejora ni el Fisher ni la accuracy retenida en 10 semillas, eliminarla.
- **Más adquisiciones:** no pasar de 300 sin una mejora de al menos 0,02 en el total o una reducción clara de sigma.
- **Calibración familiar:** si no mejora el interval score en validación, conservar un factor global.
- **Informe/demo:** no deben desplazar los gates técnicos; se asignan al final y con alcance fijo.

## 8. Objetivos internos, expresados como gates

El leaderboard y el número de semillas secretas no se conocen. Por ello los objetivos son puertas de ingeniería, no predicciones:

### Candidato liberable

- Pipeline reproducible y sin acceso a la verdad en producción.
- En la reserva, mejora clara frente a las líneas base calculadas **en esas mismas 30–60 semillas**; el 0,538 y el 0,4076 de la semilla 3 son referencias históricas, no comparadores multisemilla.
- Score medio de reserva de al menos 0,65–0,70.
- Ningún componente del score depende de selección manual por verdad.

### Candidato competitivo interno

- \(A\gtrsim0,78\) e \(I\gtrsim0,83\), lo que da \(S\gtrsim0,80\).
- Resultado estable en al menos 30 semillas reservadas.
- Adquisiciones por debajo de 300 salvo justificación experimental.

### Objetivo stretch

- \(A\gtrsim0,85\) e \(I\gtrsim0,85\), es decir \(S\gtrsim0,85\).
- Solo se declara si la reserva lo demuestra; no se planifica como si el CRB lo garantizara.

## 9. Riesgos y mitigaciones

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Sobreajuste a la semilla 3 | Score real inferior | 12 de desarrollo + 15 de calibración + 30 de reserva; reserva congelada. |
| Seleccionar en la cuenca equivocada | Accuracy baja | Banco sintético, inicios desde el prior y validación retenida. |
| Usar solo un observable set insuficiente | Techo de accuracy bajo | Fisher del set real y observables adicionales. |
| Sesgo o `flips` del extractor | Errores no gaussianos | Banco B, replicaciones, registro 2D y pérdidas robustas. |
| Confundir CRB con score | Expectativas erróneas | Tratar el CRB como diagnóstico local, nunca como garantía. |
| Sigma estrecha en modo ambiguo | Interval score bajo | Dispersión entre cuencas y sigma familiar. |
| Gastar 3000 adquisiciones | Peor desempate | Diseño incremental y curva score/adquisiciones. |
| Usar `truth()` para elegir candidatos | Solución no transferible | La verdad solo puntúa después de congelar el criterio automático. |
| Cambios concurrentes en el código | Regresiones o conflictos | Revisar diffs, tests y no sobrescribir trabajo ajeno. |
| Dependencia del estado local de EDMORE | Pipeline no portable | Bootstrap oficial, versiones fijadas y CI. |

## 10. Lo que no debe hacerse

- No presentar 0,538 como si `run_pipeline.sh` lo regenerara hoy.
- No usar el CRB de 12 observables para justificar el set actual de 5 sin recalcularlo.
- No muestrear multistart únicamente del posterior lineal nominal.
- No añadir cientos de imágenes antes de separar paisaje, observables y extractor.
- No seleccionar el candidato final de producción con `truth()`.
- No estimar 18 sigmas independientes con solo 20–30 semillas.
- No ajustar nada después de abrir el conjunto de reserva.
- No interpretar una menor pérdida de entrenamiento como mejor accuracy.
- No añadir complejidad sin una ablación y una puerta de abandono.

## 11. Próximas acciones concretas

Ordenado por lo que la evidencia del 16-dic dice que más puede mover el score. Los
puntos 1, 2 y 5 **están cerrados** y se dejan como registro del gate, no como
tarea pendiente.

0. **P0.1 — Que el pipeline reproducible dé lo que da el protocolo validado.**
   El pipeline completo, ejecutado de punta a punta el 16-dic, da **0,388** frente
   a los **0,568** del gate: dos de sus cinco miembros son malos y un solo miembro
   malo le cuesta ~0,05 de total a la mediana (§6.20 del informe). **Gate:** el
   pipeline completo debe dar ≥ 0,568 en la semilla 3 y no empeorar la media de
   las tres semillas. **Herramientas ya listas:** `ensemble_members.py` admite
   ahora un presupuesto de iteraciones por miembro (`op:obs:nseeds[:calib[:iters]]`),
   que es el eje de diversidad que el gate usó y el pipeline no podía expresar;
   `fit.py --residual-clip` permite el descenso directo con pérdida robusta; y el
   número de miembros debe ser **impar** para que la mediana sea un estadístico de
   orden genuino.
1. ~~**Validar el protocolo de mediana fuera de la semilla 3.**~~ **CERRADO
   (16-dic):** gate de tres semillas con miembros reales. La mediana supera a su
   mejor miembro en **2 de 3** (semillas 3 y 777; en la 5, con cuatro miembros muy
   repartidos, no) — justo el umbral fijado. En la 777 gana la mediana por
   +0,0277 sobre el mejor miembro (0,2120 frente a 0,2020). La media del total
   con contracción es **0,4805** frente a **0,4274** del nominal.
2. ~~**Validar la contracción al prior fuera de muestra.**~~ **CERRADO (16-dic):**
   mejora el total en **3 de 3** semillas. El objetivo se **congela en 0,8**: el
   leave-one-seed-out da 0,4526 (peor que cualquier valor fijo, 0,473–0,481), así
   que afinarlo sobre semillas de práctica generaliza peor que fijarlo.
3. **Mantener la calidad de los miembros.** Es la restricción más dura del protocolo: un solo miembro degradado hunde la mediana (el `pre_v2` la baja a 0,3186; el par de operadores coherente ensemble/ensemble la baja de 0,5302 a 0,4312). Regla operativa: **todos los miembros deben salir de la misma configuración de solver** y con calidad comparable; la configuración que se usa es documento `ensemble_12` con calibración `fast_single` (§6.15 del informe consolidado).
4. **Escalar el número de miembros** una vez validado: \(N = 7\) y \(N = 9\), midiendo el beneficio marginal en accuracy **y** en estabilidad. La mediana mejora con \(N\) (3 → 0,5002; 4 → 0,5302).
5. ~~**Atacar el margen del interval score (0,078).**~~ **CERRADO por el gate:** la
   regla `gap` se midió en las tres semillas y **solo mejoró en 1 de 3**
   (+0,0163 en la semilla 3; −0,0010 y −0,0019 en las otras dos). Se **descarta** y
   se mantiene el suelo plano de **0,5 σ_p**. La búsqueda de un indicador ciego
   del error sigue abierta (el cribado de siete indicadores dio negativo: la
   discrepancia entre miembros no predice el error), pero no bloquea: el margen
   del interval score es de 0,078 y el de la accuracy es mucho mayor.
6. **Entender por qué el par de operadores coherente es el peor** (§6.15): comparar, disparo a disparo, la variante de lattice ganadora en la imagen real y en la simulada. Si el ensemble se comporta distinto en imagen simulada, el mismo tipo de desajuste deliberado podría aplicarse a otros ejes (p. ej. el número de semillas de calibración).
7. **Atacar la barrera de una sola fila** (§6.10 del informe) — **parcialmente
   hecha el 16-dic**. La barrera archivado→verdad está al 81,7 % en
   `log_magnification` de `L1-ref-016-a0`. Limitar su influencia **sin borrarla**
   (recorte del residuo a ±3 σ, `fit.py --residual-clip 3`) hace que el descenso
   directo baje el coste de 88.060 a **196,14** (por debajo del θ archivado) y
   suba la accuracy de 0,4098 a **0,4991**. **Gate:** el recorte debe mejorar el
   total en **3 de 3** semillas con el objetivo **congelado** en 3 σ. Resultado:
   **1 de 3** si el descenso *sustituye* al ajuste por modelo (en las semillas 777
   y 5 no da ni un paso) y **2 de 3, nunca peor**, si se **añade como miembro** de
   la mediana (media del total 0,4861 frente a 0,4805).
8. **P0.6 — Dónde empieza la búsqueda (nuevo, 16-dic).** El control muestra que
   el descenso directo **no está bloqueado por la barrera**, sino por el **punto de
   partida**: desde un ajuste de modelo clavado en la caja del prior (`max|dev|` =
   2,500) no da ni un paso, y desde un punto razonable sí. **Gate:** el descenso
   directo debe dar pasos en **3 de 3** semillas desde el punto de partida que
   elija el pipeline. La hipótesis a probar: arrancar el descenso directo desde
   varios puntos (el mejor miembro, el nominal perturbado, o una muestra del
   prior) en lugar de desde un único ajuste de modelo.
9. **Integrar el diagnóstico de desviación posterior 3/5/12** ya implementado en `diagnose_observables.py`; su resultado con hash de fuentes, diseño y dependencias está en `artifacts/observable_fisher_L1.json`.
10. **Construir el banco sintético de Nivel A** con al menos 50 casos para comparar las búsquedas con métricas de cuenca.
11. En paralelo, medir el impacto de spot sin muestra, defocus y HT sobre el conjunto real de observables.
12. Solo después congelar el modelo de incertidumbre y abrir la reserva.

**Lo que ya está descartado con datos y no debe repetirse:** búsqueda aleatoria desde el prior (128 muestras, 0 por debajo del archivado, Spearman(log₁₀ coste, accuracy) = −0,107); multistart desde el posterior lineal nominal (demasiado estrecho); añadir observables para arreglar la accuracy (Fisher local: posterior 0,0093 σ_p, ninguno > 0,5 σ_p — el fallo es de búsqueda); borrar la fila de `L1-ref-016-a0` (cuesta 18× en la etapa de modelo); usar `truth()` para elegir candidatos de producción (prohibido); **usar el coste como criterio de selección** (Spearman −0,107; la vía es combinar, no seleccionar); **hacer coherentes los dos operadores de extracción** (§6.15: el par coherente da el coste más bajo y la peor accuracy); **afinar el objetivo de la contracción sobre las semillas de práctica** (el leave-one-seed-out lo descarta).

## 12. Definición de “listo para competir”

La solución estará lista cuando:

1. el pipeline se regenera desde cero;
2. el camino de servidor conserva seed, presupuesto y número de adquisiciones;
3. la producción no puede leer `truth()` ni estado interno;
4. el Fisher se calcula sobre los observables realmente usados;
5. la búsqueda global supera sus puertas en el banco sintético y en 12 semillas;
6. el estimador se evalúa en una reserva de al menos 30 semillas no usadas para ajustar;
7. la incertidumbre se calibra y valida fuera de la muestra;
8. las adquisiciones se justifican con una curva de beneficio;
9. el mapa de identificabilidad refleja el diseño final;
10. informe, ablación, demo y código reproducible están cerrados.

## Conclusión

La revisión crítica es válida en lo esencial: el 0,538 es un artefacto histórico, no la línea base actual; el posterior local no ofrece una búsqueda global seria; y mejorar solo seis parámetros no puede producir por sí solo un score de 0,85.

La corrección principal es de enfoque: el diagnóstico `4f5dee9` sitúa la búsqueda global y el punto de partida como vía crítica. El banco sintético debe usarse para comparar esas búsquedas con rigor; el rediseño de medidas queda como vía secundaria, porque los datos actuales ya contienen información suficiente. La incertidumbre se trata como una parte central —no como un ajuste final— de la solución.
