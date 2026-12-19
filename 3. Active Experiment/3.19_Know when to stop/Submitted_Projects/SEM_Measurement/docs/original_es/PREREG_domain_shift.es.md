# Pre-registro · Extensión "cambio de dominio" con teselas de 512

Fijado el 2026-12-15 ~23:00 (Madrid), **antes de cualquier inferencia de test en este escenario**. Las únicas predicciones calculadas a esa hora son las cross-fit, sobre especímenes de entrenamiento.

## 0. Jerarquía de resultados
1. **Resultado principal declarado**: la evaluación estándar del starter (12 regiones, recortes de 1024, Helios NanoLab a 10 kV, 3 folds por espécimen, tolerancia de 5 pp). Ya está obtenido con `subset_v1`: MAE de 2.37 pp con bse_low. Se reportará también `full_v1` en esa misma evaluación.
2. **Extensión (este documento)**: el cambio de dominio de instrumento, en teselas de 512. Se presenta como extensión y nunca sustituye al punto 1. Se decidió **después** de ver que, en el escenario estándar, bse_low ya basta. Esa motivación post hoc se declara tal cual.

## 1. Split (`eval/ds_manifest.py` → `results/domain_shift/manifest.json`)
- Folds por espécimen, igual que el starter: se excluyen del entrenamiento y del ajuste **todas** las imágenes del espécimen held-out, en todas las condiciones.
- Episodio = (región, condición de instrumento SEM × kV, tesela). Las teselas salen del recorte central de 1024 (el mismo del starter) partido en 4 teselas de 512.
- Las vistas disponibles en un episodio son las adquisiciones registradas de esa condición, entre {bse, se, inlens} × {low, high}; ABS queda excluido. Todo episodio empieza con `bse_low`, así que solo entran las condiciones que la tienen: 136 de 143.
- El coste es el dwell real de la imagen (µs) × 512². Unidad de coste C = una vista de 10 µs en 512² = 2 621 440.
- Estratos:
  - `in_domain`: Helios NanoLab a 10 kV (48 episodios), con todas sus vistas, InLens incluido.
  - `starter_tiles`: los mismos 48 episodios restringidos a las 4 vistas del starter. Es la **opción 4** aplicada a la evaluación estándar.
  - `shifted`: el resto de condiciones (496 episodios).
  - `llm_subset`: un episodio shifted por (región, tesela), con la condición elegida al azar con semilla 0 (48 episodios). Es el conjunto del agente LLM, y todas las políticas se reportan también sobre él.
- **Dependencia**: 4 teselas por región y hasta 12 condiciones por región, con solo 3 especímenes. Los episodios están muy correlacionados, así que no se harán tests de significación por episodio. Se reporta la macro-media por espécimen y el detalle por espécimen.

## 2. Segmentadores
- `subset_v1` (ya entrenado): solo Helios NanoLab a 10 kV, subset del starter. Para él, `shifted` es un **cambio de instrumento real**. Es el **análisis principal de la extensión**.
- `full_v1` (entrenándose): todas las adquisiciones de los especímenes de entrenamiento. Para él, `shifted` solo cambia de espécimen, porque sí ha visto los instrumentos en otros especímenes. Es la **mitigación**. Mismos hiperparámetros (`seg/configs/full_v1.json`, congelado antes de entrenar).
- Inferencia: ensemble de 5 × TTA 8 sobre la tesela sola, normalizada por sus propios percentiles 1/99. Las 8 transformaciones van en un único lote; la diferencia con el bucle es ≤ 5e-4 en prob.

## 3. Objetivo (idéntico al estándar)
Utilidad por episodio: +1 si se acepta con |err| ≤ 5 pp, −2 si es un wrong stop y 0 si se abstiene, menos λ·coste/C, con λ ∈ {0, 0.05, 0.1, 0.25, 0.5}. Métricas: MAE de los aceptados (pp), cobertura, wrong stops (sobre el total y sobre los aceptados), coste medio y utilidad media, con macro-media por espécimen.

## 4. Políticas sin LLM (`eval/ds_policies.py`)
Todas se calibran por fold **solo** con predicciones cross-fit: el ensemble de un espécimen de entrenamiento sobre los episodios del otro, en todas las condiciones, sin incluir `starter_tiles`.
- **calibrated_rule@λ (la regla fuerte)**:
  - Una regresión logística (StandardScaler, C = 1) estima P(|err| ≤ 5 | señales). Las señales son: log de la std del ensemble, píxeles inciertos, fracción, |Δf| respecto a bse_low, detector, dwell, kV y SEM.
  - Acepta la vista de mayor P si P ≥ 2/3, que es el equilibrio de +1/−2; si no, se abstiene.
  - Pide la vista v que maximiza max(V0, 3·p_v − 2) − λ·c_v/C, solo si supera V0 = max(0, 3·P* − 2). Aquí p_v es la tasa de acierto cross-fit de v en esa (SEM, kV), con Laplace; si hay menos de 8 casos, se usa la tasa global de v.
  - No tiene hiperparámetros ajustados aparte de la logística.
- **rule_policy@λ**: la familia de reglas de umbral del escenario estándar, generalizada. El orden de vistas se aprende en cross-fit (por tasa de acierto, o "low primero"), con max_views 1-4, t_std, t_agree, fallback y combine. Rejilla de 960 combinaciones. Gana la de mayor utilidad cross-fit para cada λ.
- **Controles**: always_low, always_high (bse_high), random_up@0.5 (semillas 0-19), random_matched@λ (mismo coste extra total por estrato y fold que calibrated_rule@λ, vistas al azar, se acepta la vista de menor std; semillas 0-19), training_mean y oracle_view (la mejor vista a posteriori: cota superior no factible).
- **Limitación declarada**: la calibración usa modelos de un solo espécimen, más débiles que los de dos que se usan en test. Las probabilidades estarán sesgadas a la baja y la regla tenderá a ser conservadora (más abstenciones o más vistas). Se mantiene así porque es la única forma de calibrar sin tocar el held-out.

## 5. Agente LLM (pendiente: aún no hay clave de API en el entorno)
- Conjunto: `llm_subset` (48 episodios shifted). Si el presupuesto lo permite, también los 48 de `in_domain`.
- Segmentador: `subset_v1` como principal y `full_v1` como secundario.
- **λ principal = 0.1**; λ = 0 si el presupuesto lo permite.
- Herramientas: `request_view`, `segment`, `compare_views`, `look` (miniatura y mapa de incertidumbre), `literature` (Valency, respuestas cacheadas) y `decide`.
- El agente recibe la misma utilidad, los mismos metadatos del episodio (estado, ataque, tipo, SEM, kV, vistas con su dwell y coste) y el P(ok) de la calibrated_rule como señal disponible. **Nunca recibe etiquetas.**
- 3 repeticiones. Ablaciones: sin visión, sin Valency, sin metadatos. Sonnet para iterar sobre episodios **cross-fit**, nunca de test. Opus para la ejecución final.
- **Criterio de éxito**: la utilidad media@0.1 del agente en `llm_subset`, media de las 3 repeticiones y macro por espécimen, tiene que superar a la mejor regla sin LLM (el máximo entre calibrated_rule@0.1 y rule_policy@0.1). Si no la supera, se reporta tal cual.
- El prompt y el código del agente solo se ajustan con episodios cross-fit de especímenes de entrenamiento.

## 6. Qué no se hará
No se cambiarán la tolerancia, el objetivo, la rejilla, las semillas, el estrato ni el conjunto LLM después de ver resultados de test. Cualquier cambio posterior se reportará como análisis post hoc separado.

## 7. Adenda · Congelación del agente (2026-12-16 ~16:30, antes de cualquier llamada del agente sobre test)
- El prompt se iteró **solo en dev**: 24 episodios shifted de especímenes de entrenamiento, con modelos de un solo espécimen, Sonnet 5.5, ×1. Hubo 3 iteraciones, con un máximo de 3 fijado de antemano. Utilidad@0.1 en dev: +0.11 → +0.30 → +0.43. Controles en dev: always_high −0.24, mejor vista según el prior cross-fit +0.02.
- Archivos congelados (sha256):
  - `agent/agent.py` 42fd8002a4137149e4fa71905335f2d936946134348bc24510a82c654e8f6852
  - `agent/context.py` 2335c65e004598e3f93ad6e5d437c9a69cbe3cd8bd47039b138d9888177488cb
  - `agent/literature_cache.json` 748b86d7f293be7001b6c9de09783a6d84aa43bde8c0d1e34aed2955d8f59499
  - `eval/run_agent.py` aeed25088ffdfad90253ddfc7a8c3023917bc0df48a3bcb01e60d5cd5de8cd8b
- Ejecución de test: `python eval/run_campaign.py --optional --max-usd 100`.
  - Principal: subset_v1 con Opus 5.5 (effort medium, λ = 0.1, 3 repeticiones), con full, no_vision, no_literature y no_metadata.
  - Secundarios: full_v1 con Opus full ×3 y subset_v1 con Sonnet full ×3.
- Comparaciones que se reportarán, todas en llm_subset @0.1 y macro por espécimen:
  - (a) **criterio pre-registrado**: máx(calibrated_rule, rule_policy) = +0.34 (subset_v1) / +0.28 (full_v1);
  - (b) always_high: +0.44 / +0.51;
  - (c) high_gate@2/3, **POST HOC, diseñada tras ver test**: +0.49 / +0.53.
- El resultado se reporta tal cual salga. No se retoca el prompt tras ver test.

## 8. Adenda · Ronda 2 (2026-12-16 ~17:00, antes de cualquier evaluación sobre `round2_subset`)
**Jerarquía:** la ronda 1 (§7, agente en `llm_subset`) sigue siendo el resultado declarado de la extensión, y la evaluación estándar del starter (§0) sigue siendo el principal. La ronda 2 es una confirmación secundaria sobre episodios nuevos y no sustituye a nada.

### 8.1 Conjunto
- `round2_subset` (`eval/ds_manifest.py`): por cada (región, tesela), UNA condición shifted distinta de la del `llm_subset`, elegida al azar con **semilla 2**. Son 48 episodios, 16 por espécimen, sin solapamiento con `llm_subset`. El resto del manifiesto queda idéntico (comprobado campo a campo).
- Distribución por condición: PFIB 5/10/20 kV = 2/3/5; NanoLab 5/20 kV = 3/8; VEGA3 5/10/20 kV = 4/4/5; Zeiss 5/10/20 kV = 5/5/4.
- Segmentador: solo `subset_v1` (cambio de instrumento real). `full_v1` no entra en la ronda 2. λ = 0.1, macro por espécimen, tolerancia de 5 pp, utilidad +1/−2/0.

### 8.2 Lo que ya se ha visto (declarado)
1. **Agregados de las políticas sin LLM sobre todo `shifted`** (496 episodios, incluidos estos 48), del §4/§7 y sus figuras; también los agregados de `high_gate` en `shifted`. No se han mirado nunca los resultados restringidos a estos 48 episodios.
2. **Segmentaciones de test** (`seg_test.csv`, sin etiquetas) de todos los episodios, calculadas para las reglas. El análisis de errores no miró ninguno de estos 48 episodios (comprobado por ROI).
3. **Quien escribe el arnés (Claude Code en la sesión del proyecto) ha visto los resultados de la ronda 1.** Mitigaciones:
   - la política la diseña Claude **por la API en sesiones limpias**, sin acceso a esta conversación ni a resultados de test;
   - el prompt del diseñador es neutral (no menciona resultados, microscopios problemáticos ni reglas de la ronda 1) y queda congelado por hash;
   - el diseñador solo ve datos de entrenamiento del fold.
   El riesgo residual es que el texto neutral del prompt refleje de forma inconsciente lo aprendido; se declara.
4. `high_gate@2/3` se diseñó tras ver la ronda 1. En la ronda 2 queda **fijada de antemano** (umbral 2/3, logística pre-registrada del fold) y se evalúa como confirmatoria.

### 8.3 Ideas evaluadas
- **Idea 1 · Claude diseña la regla** (`eval/round2/design_policy.py`):
  - Por cada fold, Claude Opus 5.5 (effort medium, thinking adaptativo) recibe solo los episodios cross-fit de los dos especímenes de entrenamiento: modelo de un espécimen → episodios del otro, con referencias.
  - Escribe `fit(train)` y `act(state, episode, observe)` en Python determinista.
  - Herramientas: `analyze` (≤ 8 llamadas), `evaluate_policy` (≤ 6; validación cruzada entre los dos especímenes de entrenamiento, con always_low y always_high de referencia) y `submit_policy`. Máximo de 20 turnos.
  - Si no envía, se usa el último código evaluado; si no hay ninguno, se abstiene siempre. Se reporta.
  - El código se ejecuta en un proceso aparte (`sandbox_runner.py`).
- **Idea 3 · Valency medible**: brazo `lit` (con las notas de literatura de Valency congeladas antes de la ronda 1, `agent/literature_cache.json` sha256 748b86d7…; no se hacen búsquedas nuevas) frente al brazo `nolit` (mismo prompt sin notas). En `lit` el diseñador declara qué notas moldearon qué regla.
- **3 diseños independientes** por brazo y fold (rep 0-2): 18 sesiones. El diseño k de un brazo = sus 3 folds (rep k).
- **Idea 2 (agente híbrido): descartada**, porque nació de ver test.
- **Referencia:** el agente congelado de la ronda 1 (mismos hashes de §7 para `agent/agent.py`, `agent/context.py` y `literature_cache.json`) con Sonnet 5.5 ×3 en `round2_subset` (`python eval/run_agent.py --split round2 --model claude-sonnet-5-5 --reps 3`). `run_agent.py` solo cambia para aceptar `--split round2`.

### 8.4 Hipótesis y criterios (U@0.1 en `round2_subset`, macro por espécimen)
- **H1 (idea 1, principal de la ronda 2):** la media de los 3 diseños `lit` supera a `always_high` **y** a máx(calibrated_rule@0.1, rule_policy@0.1). Se reporta también si el peor de los 3 diseños supera a `always_high` (robustez). Los mismos criterios se reportan para `nolit`.
- **H2 (idea 3, Valency):** diferencia de medias `lit` − `nolit`, con los rangos de ambos brazos. Solo se afirmará que la literatura ayudó a decidir si: (a) la diferencia es > +0.05, (b) el mínimo de `lit` ≥ la media de `nolit`, y (c) los diseños `lit` declaran notas usadas en reglas concretas. Si no, se reporta como "sin evidencia de aporte".
- **H3 (confirmatoria):** `high_gate@2/3` > `always_high`.
- **Referencias:** always_low, oracle_view, training_mean, random_up@0.5 y random_matched@0.1 (semillas 0-19, distribución completa), calibrated_rule@0.1, rule_policy@0.1 y el agente congelado (Sonnet ×3, media [mín, máx]).
- Dependencia: 48 episodios correlacionados y 3 especímenes. Sin tests de significación por episodio.

### 8.5 Orden y presupuesto
1. Este commit congela el conjunto, el arnés, el prompt del diseñador y el evaluador.
2. Se ejecutan los 18 diseños (solo datos de entrenamiento) y el agente congelado. Los diseños se versionan (commit con los `policy.py`) **antes** de ejecutar `eval/round2/eval_round2.py`.
3. Se evalúa una sola vez y se reporta tal cual. No se itera sobre `round2_subset`.
- Presupuesto: estimación de ~0.5-1.5 USD por sesión de diseño (~10-25 USD) más ~2.5 USD del agente Sonnet. Tope de 30 USD para la ronda 2.
- Validación del evaluador (antes de congelar, en la ronda 1, sin tocar `round2_subset`): una política de código "always_high" reproduce exactamente +0.44, y las referencias reproducen la ronda 1 (always_high +0.44, high_gate@2/3 +0.49, agente Sonnet +0.41).

### 8.6 Archivos congelados (sha256)
- `eval/round2/design_policy.py` 30fe831ad79f22eaf1470deaf40dd5553253f01368f059a7d6686f5c01343c2e
- `eval/round2/sandbox_runner.py` 9fc08a1a34bda6518c2940e49aac51722e78b215694ef83344ec7bd958224a19
- `eval/round2/eval_round2.py` 2b37e5534e27a1d7b8da3e0abe9ad4f3f309cd2776328088cce2969dfcef4530
- `eval/ds_manifest.py` ad1c19f96fbfea92f33b163ef6967b32861ec69f5dfc65e053b8797d6c63ce8b
- `eval/run_agent.py` 52e504e5afbb78e587d4a6f851580eecfbd3fd97cc756e2d6137bd2852d01502
- `results/domain_shift/manifest.json` aafa0895ea5031cb220b34168fbd57c83c620d1a6c1dd91f7a55b12cc18c5d05
- `agent/agent.py`, `agent/context.py` y `agent/literature_cache.json`: sin cambios respecto a §7.

### 8.7 Corrección técnica (2026-12-16 ~17:20, sin ninguna llamada a la API hecha)
La primera sesión de diseño falló en el cliente, antes de enviar nada: el SDK exige streaming con `max_tokens=32000`. Se cambió a `max_tokens=16000`, como en el agente. Es el único cambio. Nuevo sha256 de `eval/round2/design_policy.py`: 338abaa8f941da17f37c8075d1d92bfc834fa8c1290db24472d3abe5a5bf4cce.
