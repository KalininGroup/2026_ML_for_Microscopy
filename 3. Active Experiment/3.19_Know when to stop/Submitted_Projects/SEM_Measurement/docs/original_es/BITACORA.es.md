# BITÁCORA · MicHackathon-3.19

Memoria detallada del proyecto para Claude. CLAUDE.md tiene lo esencial; aquí va todo lo demás. **Se añaden entradas al final de "Registro", nunca se borran.**

Datos del hackathon: web https://kaliningroup.github.io/mic_hackathon_3/ · retos https://github.com/KalininGroup/2026_ML_for_Microscopy · Slack #challenge-3-19 · contacto del reto: Bashir Kazimi (FZ Jülich).
Starter del reto: docs clave en starter/docs/ (challenge.md, evaluation.md, baseline-results.md, plan.md) y starter/data/README.md.

Aclaración del organizador por Slack (15 dic): se puede usar el dataset completo para entrenar, excluyendo todas las vistas del espécimen held-out del entrenamiento y del ajuste. Hay que mantener la evaluación estándar del starter, listar las imágenes extra usadas e incluir un resultado entrenado solo con el subset de entrenamiento del starter.

Lo que solo puede hacer Jesús: crear la clave de la API de Claude (créditos del equipo, org "MicroSapiens", llegan en 1-2 días; mientras tanto puede usar una clave personal con 5-10 $), la cuenta de Valency y la configuración de su MCP, y el login de DTMicroscope (descartado).

---
## 1. Veredicto: 3.19 sí

| | 3.19 Saber cuándo parar | 1.21 Aceros (SKKU) |
|---|---|---|
| Datos | 48 imágenes: 12 regiones × 3 especímenes × {SE, BSE} × {low, high dwell}, ~290 MiB, descargador automático (Zenodo 21931379, CC BY). Además, **dataset completo (774 pares) permitido para entrenar** excluyendo el espécimen held-out | 170 pares SEM-máscara (Zenodo 11224127) |
| Starter | Sí, público y funcional. Lo he instalado y ejecutado en modo demo sintético: corre en CPU, sin errores. Los datos reales no los he podido bajar desde aquí (Zenodo bloqueado en mi red); hazlo en tu máquina | No hay starter de código; el enlace a "Instructions" del README apunta a la carpeta 1.22 (roto) |
| Métrica | Muy definida: MAE de fracción (pp), cobertura aceptada, wrong-stop rate, coste acumulado, 3 folds por espécimen, random con 20 semillas | Exige comparar B1 investigador, B2 un LLM, B3 varios LLM + esfuerzo humano. Solo, el B1 te come el tiempo |
| Encaje con el premio de Anthropic | Es un reto de "Active Experiment": el agente decide adquisiciones en un replay del microscopio | Agente de AutoML, menos "instrumento" |
| Margen | Enorme: **la media de entrenamiento (14,3 pp) gana a todos los métodos con imagen** y el quality gate no supera al random. Cualquier segmentador decente ya mejora | Baseline del paper ya fuerte |

Riesgos reales de 3.19, sin maquillar:
- Solo 12 regiones de test y 3 especímenes. Ninguna conclusión estadística fuerte es posible; hay que decirlo y enseñar trazas por región.
- Las máscaras son aproximadas (WEKA + corrección).
- El riesgo que ya conocías: que una regla con umbral sobre la incertidumbre iguale al LLM. El diseño de abajo lo convierte en un experimento explícito en lugar de esconderlo.

## 2. Diseño del agente

### Idea central
El baseline solo decide "subir a BSE high sí/no" en lote. Hay **cuatro vistas** y tres acciones (aceptar, pedir vista, abstenerse). La decisión rica es **qué vista pedir y por qué**, y eso depende de cosas que un umbral no ve: el ataque químico (Nital vs Vilella), el estado del espécimen (bruto de colada, temple 980 °C), el tipo de fallo visible (contraste invertido, ruido, relieve del ataque) y si la fracción es físicamente plausible. Ahí es donde un LLM con herramientas puede aportar.

### Herramientas (tool use de la API de Claude)
1. `segment(view)` → fracción, mapa de incertidumbre y resumen numérico. Modelo: U-Net 2D (o nnU-Net 2D, que dominas) por fold, entrenado con el dataset completo menos el espécimen held-out, con incertidumbre por ensemble de 3-5 semillas o TTA. Devuelve media, desviación de la fracción entre miembros y fracción de píxeles inciertos. Entrenar también la versión "solo subset del starter" (lo exige el organizador).
2. `request_view(view)` → envoltorio del `Replay` del starter: devuelve la imagen, cobra el coste dwell y nunca expone etiquetas.
3. `compare_views()` → acuerdo entre detectores/dwell: diferencia de fracción, IoU entre máscaras predichas de dos vistas.
4. `look(view)` → miniatura de la imagen y del mapa de incertidumbre para que Claude la vea (visión). Útil para "el contraste está invertido" o "el relieve del ataque confunde los bordes".
5. `literature(query)` → Valency (MCP). Uso concreto: priors de fracción de carburos eutécticos en fundición blanca alta en cromo por estado (bruto / templado), contraste BSE de carburos M7C3 ricos en Cr frente a matriz, efecto de Nital vs Vilella en SE. Se cachean las respuestas al principio (una llamada por pregunta, no por región) y se citan en el resumen. Esto es lo que el premio de Valency valora: que la literatura cambie decisiones, no el número de búsquedas.
6. `decide(action, fraction, confidence, rationale)` → final, registra la traza.

Metadatos que recibe el agente: estado del espécimen, ataque, Overview/Detail, coste de cada vista, presupuesto restante. Nunca la máscara.

### Bucle por región (secuencial, no en lote)
`bse_low` gratis → segment → el agente razona → acepta / pide una vista concreta / se abstiene → repetir hasta aceptar, abstenerse o agotar presupuesto. Todo queda en un JSON de trazas (lo que dice el README: "decision trace").

### Evaluación que demuestra (o refuta) el valor del LLM
Mismos folds, mismos presupuestos declarados, misma tolerancia de 5 pp, fijados antes de ver test.
- Controles del starter: training mean, always low, always high, random (semillas 0-19, distribución), quality gate.
- **Baseline fuerte sin LLM (clave)**: la mejor regla con las mismas herramientas numéricas (umbral sobre la desviación del ensemble + desacuerdo entre vistas + orden fijo de vistas), con umbrales ajustados en los especímenes de entrenamiento. Si el agente no supera esto, el LLM es decorativo y hay que decirlo.
- Ablaciones del agente: sin visión, sin Valency, sin metadatos.
- Métricas: MAE (pp), cobertura aceptada, wrong-stop rate, coste, por espécimen y macro-media. Curva error-coste-cobertura con varios presupuestos.
- Más casos de evaluación: recortar cada región 1024² en 4 teselas de 512² → 48 decisiones por presupuesto (correlacionadas, decláralo). Mantener también el resultado estándar de 12.
- Repetir cada ejecución del agente 3 veces (no es determinista) y dar media y rango.

Un resultado honesto tipo "el agente iguala a la regla en error pero elige SE en las regiones Vilella y ahorra X de coste", o incluso "no la supera, y aquí está por qué", es entregable. Lo que no vale es comparar solo contra el random del starter.

### Stretch (solo si el jueves a mediodía todo está hecho)
DTMicroscope por MCP: no lo recomiendo. Requiere login universitario, es otro instrumento y te dispersa. Mejor pulir vídeo y resumen.

## 3. Lo que solo puedes hacer tú
- **Clave API de Claude.** Los créditos del equipo (org "MicroSapiens") tardan 1-2 días. No bloquea: hoy y mañana por la mañana el trabajo es datos, segmentación y evaluación, sin LLM. Si quieres probar el agente antes, crea una clave en tu propia cuenta de Console con 5-10 $ de prepago: una pasada de 12 regiones con Sonnet son céntimos; las 3 repeticiones × ablaciones con visión, unos pocos dólares. Usa Sonnet para iterar y Opus solo para la ejecución final.
- **Valency**: crear cuenta y clave/configuración del MCP.
- **DTMicroscope**: login con email universitario (solo si hicieras el stretch).
- Claude Code con tu Pro sirve para programar todo hoy; ojo con el límite de uso de Pro (ventanas de 5 h). Lánzalo en una carpeta nueva y deja que trabaje mientras das clase.

## 4. Plan hora a hora (Madrid)

**Martes 15**
- Ahora, antes de irte: pega el prompt de la sección 5 en Claude Code y déjalo trabajando.
- 19:00-21:00: revisa lo que haya hecho. Mira las 4 vistas de 2-3 regiones con tus ojos (¿BSE oscuro en carburos? ¿SE engaña con el relieve?). Confirma que los números de los baselines cuadran con docs/baseline-results.md.
- 21:00-24:00: descarga del dataset completo e inventario (qué especímenes, voltajes, detectores). Lanza por la noche el entrenamiento del segmentador por fold en la 3060.

**Miércoles 16**
- 09:00-12:00: resultados del segmentador (subset vs completo). Incertidumbre por ensemble/TTA. Comprobar que la desviación de la fracción se correlaciona con el error en los folds de entrenamiento.
- 12:00-14:00: herramientas (`segment`, `request_view`, `compare_views`, `look`) y la regla fuerte sin LLM.
- 15:00-19:00: bucle del agente con la API (tu clave o la del equipo). Consultas a Valency, cacheadas.
- 19:00-23:00: arnés de evaluación completo, primera tabla. Mándale una duda al organizador por Slack si algo de la evaluación no está claro (hay soporte hasta las 23:00).

**Jueves 17**
- 09:00-13:00: ablaciones, 3 repeticiones, teselas 512. Congelar resultados a las 13:00.
- 13:00-17:00: figuras (curva error-coste-cobertura, 2-3 trazas de decisión: una mejora útil, un error confiado, una abstención correcta).
- 17:00-20:00: resumen de 1-2 páginas con limitaciones.
- 20:00-23:00: vídeo de 2 min, README del repo, entrega. Margen hasta las 05:59 para imprevistos.

## 5. Lo que he comprobado y lo que no
- Comprobado: README de 3.19 y 1.21; starter público, instalado y ejecutado en modo demo (todas las políticas producen salida); API del `Replay` y del benchmark; resultados de baseline publicados.
- No comprobado: descarga de datos reales (Zenodo no es accesible desde mi entorno), ni el dataset de 1.21. Qué es exactamente Valency y cómo se configura su MCP: depende de tu cuenta.

---

## Resultados clave (actualizar aquí la tabla viva)

| Política | Presupuesto | MAE (pp) | Cobertura | Wrong-stop | Coste | Notas |
|---|---|---|---|---|---|---|
| training_mean (starter, publicado) | — | 14,26 | 1,00 | | | baseline-results.md |
| always_low fitted / otsu (publicado) | — | 20,06 / 15,67 | 1,00 | | | |
| always_high fitted / otsu (publicado) | — | 20,97 / 14,41 | 1,00 | | | |
| random seed 17 fitted / otsu (publicado) | 0,5 | 19,48 / 14,43 | 1,00 | | | |
| quality_gate fitted / otsu (publicado) | 0,5 | 22,35 / 15,09 | 1,00 | | | |
| quality_gate fitted / otsu (reproducido) | 0,5 | 22,35 / 15,09 | 1,00 | | 5 662 310 | idéntico al publicado |
| random fitted / otsu, semillas 0-19 (media [min-max]) | 0,5 | 20,34 [19,26-21,77] / 14,97 [14,43-15,62] | 1,00 | | 5 662 310 | la semilla 17 es de las buenas |
| **U-Net subset_v1 · always bse_low** | — | **2,37** | 1,00 | **0,00** | 419 430 | 12/12 dentro de 5 pp |
| U-Net subset_v1 · always bse_high | — | 1,34 | 1,00 | 0,00 | 10 905 190 | 26× coste |
| U-Net · random bse_high (20 semillas) | 0,25 / 0,5 / 0,75 | 2,03 / 1,76 / 1,60 | 1,00 | 0,00 | 3,0 M / 5,7 M / 8,3 M | |
| rule_policy@λ (todos los λ) | — | 2,37 | 1,00 | 0,00 | 515 550 | ≈ always_low |
| **U-Net full_v1 · always bse_low** | — | **1,81** | 1,00 | 0,00 | 419 430 | dataset completo sin el held-out |
| U-Net full_v1 · always bse_high | — | 1,25 | 1,00 | 0,00 | 10 905 190 | |
| rule_policy@0.1 (full_v1) | — | 1,40 | 0,75 | 0,00 | 515 550 | se abstiene sin necesidad |

## Registro

### 2026-12-15 16:45 · Preparación (fuera del repo)
- Se revisaron los README de 3.19 y 1.21 y se eligió 3.19.
- Starter instalado y ejecutado en modo demo sintético en otra máquina: todo correcto. Los datos reales aún no se han descargado.
- Siguiente paso: fase 1 (entorno, datos y reproducir los baselines).

### 2026-12-15 17:05 · Fase 1, pasos 1-2: repo, starter y entorno
- `git init -b main` en la raíz. `.gitignore` excluye `data/`, `*.npy/npz/zip`, pesos (`*.pt/pth/ckpt`, `weights/`, `checkpoints/`), y en `results/` solo pngs/npy/raw/preds/cache (los csv/json pequeños sí se versionan).
- Starter clonado en `starter/` y registrado como **submódulo git** (commit `9521d94`). Así queda importado sin copiar ni modificar su código. Sus datos (`starter/data/raw`, `starter/data/processed`) y `starter/results/` quedan ignorados por el propio `.gitignore` del starter, por lo que el submódulo sigue limpio.
- Entorno conda `mic319` (Python 3.11.18): `pip install -r starter/requirements.txt` (instala `reliable_sem` en modo editable con extras dev), `torch 2.6.0+cu124` / `torchvision 0.21.0+cu124` (índice cu124), `segmentation-models-pytorch 0.6.0` (con timm 1.0.32), `pandas 3.1.2`, `matplotlib 3.11.2`, `numpy 2.4.6`, `scipy 1.17.1`.
- `torch.cuda.is_available()` → **True**, NVIDIA GeForce RTX 3060, driver 610.88, CUDA 12.4.
- Tests del starter: 22 passed.
- `requirements-lock.txt` en la raíz con el `pip freeze` exacto.
- Decisión: submódulo en vez de copiar el starter, porque la regla es "no modificarlo, importarlo" y así queda fijado el commit.

### 2026-12-15 17:25 · Fase 1, paso 3: datos del subset y baselines reproducidos
- `python scripts/download_data.py` (modo HTTP Range) **falló con HTTP 504 de Zenodo** a mitad (7 de 48 imágenes). En vez de reintentar, se usó el zip completo descargado para el paso 6 (`data/hcci_full/HCCI_Dataset.zip`, 4 300 445 667 bytes, **MD5 `ecd4e3bf92ebdf75b201f2ebd1b3e7ee` = el publicado**) con la vía oficial: `python scripts/download_data.py --archive "<ruta>/HCCI_Dataset.zip"` → 98 miembros, "Prepared 12 ROIs / 48 images". La salida es idéntica a la de la vía por rangos (mismo `prepare`).
- Baselines (desde `starter/`):
  - `python scripts/run_baseline.py --data data/processed --output results/public --abstain`
  - `python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain`
- **Coinciden al centésimo con docs/baseline-results.md**:

| Política | fitted (pp) | otsu (pp) |
|---|---:|---:|
| training_mean | 14.26 | 14.26 |
| always_low | 20.06 | 15.67 |
| always_high | 20.97 | 14.41 |
| random_upgrade s17 @0.5 | 19.48 | 14.43 |
| quality_gate @0.5 | 22.35 | 15.09 |
| quality_gate_abstain | 50.90 (cob. 1/12 = 0.08) | 35.33 (cob. 4/12 = 0.33) |

- Coste proxy medio por ROI: low = 419 430 (0.3-0.5 µs × 1024²), low+high = 10 905 190; con fracción 0.5 → 5 662 310.
- Copia en `results/baselines/{fitted,otsu}/` (roi_results.csv + summary.json).
- **Error por vista y ROI (pilot_diagnostics, solo evaluador)**, fitted, pp: ninguna vista domina. BSE low ≤5 pp en 4/12 ROIs. SE high rescata a Q980_0h_WC Vilella (Detail 28→7, Overview 29→3), donde BSE falla. AsCast_Detail_Nital da ~50 pp en ambas BSE (fitted y otsu) y 1-15 pp en SE: **fallo sistemático de BSE en esa región**, no ruido. Otsu-SE es mucho peor que otsu-BSE salvo en AsCast_Detail_Nital (SE high 1.2 pp). Esto sugiere que "qué vista pedir" depende del espécimen y del ataque, como suponía el diseño, pero con 12 regiones es anecdótico.

### 2026-12-15 17:35 · Fase 1, paso 4: distribución de random_upgrade (semillas 0-19)
- Script `eval/random_sweep.py`. Importa `Dataset`, `ThresholdModel`, `QualityGate`, `Replay` y `budget_matched_random` del starter. Ajusta cada fold una sola vez (en lugar de llamar al CLI 60 veces) y pide las imágenes vía `Replay`. **Validación:** la semilla 17 a 0.5 da 19.48 (fitted) y 14.43 (otsu), igual que el starter.
- Comandos: `python eval/random_sweep.py --method fitted` y `--method otsu` → `results/random_sweep/{fitted,otsu}/{random_sweep.csv,summary.json,config.json}`. Figura: `python eval/plot_random_sweep.py` → `figures/random_sweep.png`.
- MAE macro (pp), 20 semillas, media ± sd [min-max]:

| fracción | random fitted | gate fitted | random otsu | gate otsu |
|---|---|---:|---|---:|
| 0.25 | 20.40 ± 0.71 [18.81-21.10] | 20.15 | 15.47 ± 0.41 [14.52-15.71] | 15.34 |
| 0.50 | 20.34 ± 1.00 [19.26-21.77] | 22.35 | 14.97 ± 0.57 [14.43-15.62] | 15.09 |
| 0.75 | 20.86 ± 1.05 [19.93-22.22] | 21.00 | 14.84 ± 0.54 [14.37-15.55] | 14.13 |

- Conclusiones honestas:
  - **La semilla 17 publicada es de las afortunadas**: con fitted a 0.5 da 19.48 frente a una media de 20.34. Hay que comparar siempre con la distribución.
  - Con fitted a 0.5, el quality gate es peor que las 20 semillas. Con otsu está en medio de la distribución, salvo a 0.75 (14.13), donde es el único método con imagen que gana a training_mean (14.26), por solo 0.13 pp.
  - La distribución es discreta, porque con 4 ROIs por fold hay pocos subconjuntos posibles. Con 12 regiones, las diferencias de <1 pp no significan nada.
  - Training mean (14.26) sigue ganando a todo lo demás. **Ese es el listón real para el segmentador.**

### 2026-12-15 17:45 · Fase 1, paso 5: inspección de las 4 vistas
- Script `eval/plot_views.py` → `figures/views_full.png` (recorte 1024 px) y `figures/views_zoom.png` (zoom central de 256 px). Muestra 4 ROIs (AsCast_Detail_Nital, AsCast_Overview_Vilella, Q980_0h_WC_Overview_Vilella y Q980_9h_AC_Detail_Vilella) en las 4 vistas, junto a la máscara. Tabla `results/exploration/view_contrast.csv` con d' = (media carburo − media matriz)/σ combinada, en intensidad normalizada 1-99 %, para las 12 ROIs × 4 vistas.
- **Aviso de fuga:** este análisis usa máscaras de los 3 especímenes, así que es **solo descriptivo**. Ningún umbral, polaridad ni prompt se fija con él. La U-Net aprenderá la polaridad por fold, solo con los especímenes de entrenamiento.
- **Contraste de los carburos por vista:**
  - **BSE (low y high): carburos más oscuros que la matriz en las 12/12 ROIs** (d' de −0.79 a −3.13). Es lo esperable físicamente: el M7C3 rico en Cr (y C) tiene un Z medio menor que la matriz de Fe. BSE high mejora el d' con Nital (media −1.35 → −1.87) pero no con Vilella (−1.38 → −1.42). BSE low tiene ruido de barrido (rayas horizontales) y en Q980_0h_WC parece más borroso que high.
  - **SE: contraste más débil y dependiente del ataque.** Con Nital, los carburos salen algo más oscuros (low −0.68, high −1.20). Con Vilella, el contraste de volumen casi desaparece en AsCast (d' +0.19 / −0.11): SE ve sobre todo los **bordes** (halos brillantes de relieve en la intercara carburo/matriz) y no el interior. SE low es muy ruidoso.
  - **Trampas visibles:**
    1. *AsCast_Detail_Nital* (f = 0.62, el carburo es la fase continua). En BSE, la matriz son islas claras con textura y el carburo es la red gris, rodeada de surcos negros de ataque. Esos surcos negros son lo más oscuro de la imagen, así que un umbral global en BSE confunde surco con carburo y falla unos 50 pp. SE separa mejor (14 pp fitted, 1-4 pp otsu).
    2. *Q980_9h_AC* (9 h de desestabilización): la matriz está llena de **carburos secundarios finos**, brillantes en BSE y SE, que **no** cuentan como eutécticos en la máscara. Son un falso positivo potencial para cualquier segmentador de intensidad, aunque aquí sean brillantes y los eutécticos oscuros.
    3. *Q980_0h_WC*: la matriz templada tiene una textura fina (martensita/austenita) y en BSE low el carburo y la matriz se emborronan. Aquí es donde SE high rescata (Overview Vilella 29 → 3 pp).
    4. *AsCast_Overview_Vilella SE*: hay un **rectángulo más oscuro** (contaminación o carga de un barrido previo) en la esquina inferior derecha de las dos SE. Es un artefacto de adquisición que la vista `look()` del agente podría detectar.
  - Fracciones de referencia: AsCast 0.33-0.62, Q980_0h_WC 0.22-0.42 y Q980_9h_AC 0.19-0.28. Hay un orden por estado, pero dentro de un espécimen las Detail tienen más carburo que las Overview, así que el prior por estado de la literatura tendría que ser ancho.
- Implicaciones para el diseño: (a) un segmentador aprendido tiene que distinguir los surcos de ataque y los secundarios, no solo umbralizar; (b) el valor de SE es específico de cada caso (ayuda en Q980_0h_WC y en AsCast_Detail_Nital y perjudica en Q980_9h_AC). Una regla por espécimen no transfiere, y ahí es donde el agente podría aportar o no.

### 2026-12-15 18:05 · Fase 1, paso 6: dataset HCCI completo descargado e inventariado
- Descarga: `curl -L -C - --retry 10 -o data/hcci_full/HCCI_Dataset.zip "https://zenodo.org/api/records/21931379/files/HCCI%20Dataset%20.zip/content"` (unos 12 min). Son 4 300 445 667 bytes y el **MD5 coincide** con `source.json`. Queda en `data/` (fuera de git) y **sin extraer**: el inventario se lee directamente del zip.
- Scripts: `python -I eval/inventory_full.py data/hcci_full/HCCI_Dataset.zip` → `results/inventory/{full_inventory.csv,summary.md}`; `python -I eval/inventory_regions.py ...` → `results/inventory/full_inventory_regions.csv` (con el hash de la máscara de carburo y la fracción a frame completo para cada imagen).
- Contenido del zip: 777 filas de metadatos, de las que **774 tienen imagen y máscara** (faltan los IDs 10, 20 y 30). También hay 8 ficheros basura `._*.png` de macOS en Images/ y Masks/, además de `__MACOSX/`, que hay que ignorar. Columnas: File Name, SEM, Detector, Gun, Voltage, Magnification, Etching, Sample, Kind, Pixel Size, Beam Current, Dwell Time, Dwell Time cat, Chamber Pressure y Working Distance.
- Inventario (pares):
  - Especímenes: AsCast 260, Q980_0h_WC 258, Q980_9h_AC 256. **Solo hay 3 especímenes**, los mismos del starter.
  - Microscopios: Helios G4 PFIB CXe 212, Helios NanoLab 215, VEGA3 XMH 135 y Zeiss Gemini 212.
  - Voltajes: 5, 10 y 20 kV, unos 86 por espécimen y voltaje.
  - Detectores: BSE 277, SE 283, InLens 212 (solo Helios y Zeiss) y ABS 2 (solo los IDs 443 y 444).
  - Dwell: low de 0.3/0.32/0.5 µs (Zeiss 1.25-1.67 µs) y high de 10 µs (PFIB también 5 µs; Zeiss 9.7-25.7 µs).
  - Ataque y tipo de región equilibrados (unos 130 Nital/Vilella y Detail/Overview por espécimen).
- **Hallazgo clave: el dataset completo son las MISMAS 12 regiones del starter**, cada una adquirida en unas 60-66 condiciones (4 SEM × 3 kV × detectores × 2 dwell). Cada región tiene **una sola máscara de carburo** (`n_mask_variants = 1` en las 12) y un único tamaño de fotograma registrado (por ejemplo, AsCast_Detail_Nital 1920×2515). No hay microestructuras nuevas.
  - Consecuencia 1: entrenar con el dataset completo sobre el fold de un espécimen held-out añade **diversidad de adquisición** (otros SEM, kV y detectores) y **área etiquetada** (el frame completo mide unos 4.3-5.5 Mpx frente al recorte de 1 Mpx), pero siguen siendo **8 geometrías de máscara** por fold. Se aprovecha como un aumento de datos "físico", no como más muestras independientes. Hay que decirlo así en el resumen.
  - Consecuencia 2 (regla 1): excluir el espécimen held-out significa excluir sus 4 regiones completas, es decir, unas 256-260 imágenes en todas las condiciones. Con filtrar por `Sample` basta y es seguro.
  - Consecuencia 3: la fracción a frame completo difiere mucho de la del recorte de 1024. Por ejemplo, AsCast_Detail_Nital da 0.304 a frame completo frente a 0.620 en el recorte. La evaluación se hace sobre el recorte del starter, así que los priors de fracción, de la literatura o del training mean, valen poco a escala de recorte: la variabilidad espacial dentro de un mismo espécimen es enorme.
  - Nota: las regiones de entrenamiento del subset del starter también se pueden usar a frame completo (`--crop 0`) sin tocar el held-out. Esa es una opción intermedia entre "solo el subset del starter" y "todo el dataset".
- No se ha entrenado nada con el dataset completo.

### 2026-12-15 18:45 · Segmentador U-Net (subset del starter): diseño congelado y entrenamiento lanzado
- **Config pre-registrada** `seg/configs/subset_v1.json`, commiteada antes de entrenar (commit "Segmentador U-Net: código y config subset_v1 congelada…"):
  - smp.Unet con encoder resnet34 preentrenado en ImageNet y 1 canal de entrada. Imagen sola, normalizada por sus percentiles 1/99 como el starter, **sin canal de vista**: un único modelo para las 4 vistas.
  - Parches de 384, batch 8, 2500 iteraciones, AdamW (lr 3e-4, wd 1e-4) con coseno y warmup de 100, AMP, pérdida BCE + Dice.
  - Aumentos: diédricos, escala 0.75-1.33, gamma, contraste/brillo, ruido y desenfoque. Los tres últimos simulan dwell y detector.
  - **Ensemble de 5 semillas (0-4) × TTA diédrica 8.** Máscara = prob media > 0.5. Incertidumbre = std de la fracción entre miembros + fracción de píxeles con prob en [0.2, 0.8].
  - Iteraciones fijas, sin early stopping ni validación sobre el held-out.
- **Decisión de diseño: entrenar 6 conjuntos**, las 3 parejas (= folds externos) y los 3 especímenes sueltos. Los modelos de un solo espécimen predicen los otros especímenes (*cross-fit*). En el fold con held-out S, las filas cross-fit entre los dos especímenes de entrenamiento permiten calibrar incertidumbre → error y ajustar la `rule_policy` y los umbrales **sin tocar S**. Es el mismo esquema que el QualityGate del starter, con la limitación de que el modelo interno se entrena con 1 espécimen y no con 2, así que será algo más pesimista que el externo.
- Comando: `python seg/train.py --config subset_v1` → `weights/subset_v1/<set>/seed{0-4}.pt` (fuera de git). Log en `results/seg/train_subset_v1.log`. Unos 115 ms por iteración y ~5 min por modelo, ~2.5 h los 30 modelos. Se puede relanzar: omite los pesos que ya existen.
- Evaluación preparada: `python seg/evaluate.py --config subset_v1` → `results/seg/subset_v1/{predictions.csv,summary.json}`. Pide las imágenes de test **vía Replay** y lee las etiquetas solo para puntuar.
- **Dataset completo extraído** (sin entrenar): `python -I seg/prepare_full.py data/hcci_full/HCCI_Dataset.zip data/full` → 774 `.npy` de imagen a frame completo + 12 etiquetas por región + `data/full/index.csv` (3.7 GB, fuera de git). Todas las PNG son RGBA en escala de grises. Comprobado: el recorte central de 1024 de las etiquetas e imágenes completas es **idéntico** al subset del starter en las 12 regiones (máscara y 4 vistas).

### 2026-12-15 19:30 · rule_policy y entorno secuencial, congelados ANTES de ver test
- `agent/env.py` implementa la sesión por región con las herramientas comunes `request_view`, `segment`, `compare_views` y `decide`, más la traza.
  - `ReplaySession` (test): las imágenes llegan solo vía `Replay` y la segmentación usa el ensemble del fold, con un assert de que el espécimen de la región no está en el conjunto de entrenamiento. La caché de segmentación no contiene etiquetas (`results/seg/<cfg>/cache/`).
  - `TableSession` reproduce la misma interfaz desde predicciones cross-fit de especímenes de entrenamiento, para ajustar umbrales.
- `eval/rule_policy.py` define la **rule_policy**, la mejor regla sin LLM con las señales del agente.
  - Funcionamiento: bse_low → aceptar si la std del ensemble ≤ t_std; si no, pedir la siguiente vista de `order` y aceptar si su std ≤ t_std o si el acuerdo con la vista anterior ≤ t_agree; si se agotan las vistas, abstenerse o aceptar.
  - Rejilla de 2880 combinaciones: order (6 permutaciones), max_views 1-4, t_std {0.5, 1, 2, 3, 5, ∞} pp, t_agree {off, 2, 3, 5, 8} pp, fallback y combine (min_std / mean). Si una vista no cabe en el presupuesto, se salta.
- **Objetivo declarado** (el mismo que se le dará al agente): utilidad = +1 por aceptación con |err| ≤ 5 pp, −2 por wrong stop, 0 por abstención, − λ·coste/C, donde C = coste de una vista de 10 µs en 1024² (10 485 760). λ ∈ {0, 0.05, 0.1, 0.25, 0.5} da los puntos de la curva error-coste-cobertura. Con −2/+1, aceptar solo compensa si P(acierto) > 2/3.
  - Por qué este objetivo: penaliza los wrong stops (el foco del reto), no premia abstenerse por sistema (0 frente a +1) y el coste entra de forma explícita y barrida.
- Ajuste por fold: solo con las filas cross-fit entre los dos especímenes de entrenamiento (8 ROIs). **Es muy poco: la regla puede sobreajustar.** Se dirá en el resumen, pero es la misma información que tendrá el agente.
- `eval/run_policies.py` ejecuta en test: los controles U-Net always_low, always_high y random_up@{0.25, 0.5, 0.75} (semillas 0-19); rule_policy@λ; unet_random_matched@λ (mismo coste extra total por fold que la regla, vistas al azar, semillas 0-19); y training_mean. Puntúa con `summarize` del starter.
- Prueba de humo con datos sintéticos: el ajuste tarda unos 1.5 s por λ y el presupuesto se respeta.

### 2026-12-15 22:10 · Resultados del segmentador U-Net subset_v1 y de la rule_policy (test)
- Los 30 modelos están entrenados (unos 4.8 min cada uno, 2 h 25 min en total; pérdida final entre 0.07 y 0.37 según el batch). Pesos en `weights/subset_v1/`.
- **Control de fuga:** los `train_items` de los 30 checkpoints solo contienen los especímenes de su conjunto de entrenamiento (verificado por script). El ensemble de test es siempre el de la pareja sin el held-out, con un assert en `ReplaySession`.
- `python seg/evaluate.py --config subset_v1` → `results/seg/subset_v1/{predictions.csv,summary.json}`. Figura: `python eval/plot_seg_results.py` → `figures/seg_subset_v1.png`.
- **MAE de test (pp) por vista, macro por espécimen:** bse_low **2.37**, bse_high **1.34**, se_low 5.69 y se_high 2.18.

| vista | AsCast | Q980_0h_WC | Q980_9h_AC | macro | ROIs ≤5 pp | IoU macro |
|---|---:|---:|---:|---:|---:|---:|
| bse_low | 2.76 | 2.22 | 2.12 | 2.37 | 12/12 | 0.869 |
| bse_high | 1.62 | 1.29 | 1.12 | 1.34 | 12/12 | 0.903 |
| se_low | 8.31 | 0.91 | 7.83 | 5.69 | 6/12 | 0.740 |
| se_high | 5.06 | 0.68 | 0.81 | 2.18 | 10/12 | 0.871 |

  - Como referencia, starter bse_low: 20.06 (fitted) y 15.67 (Otsu); training mean: 14.26. **La U-Net entrenada solo con 8 ROIs del starter reduce el error unas 6 veces.** AsCast_Detail_Nital, que fallaba ~50 pp con umbral, queda en 2.4 pp: el modelo aprende a no confundir los surcos de ataque con carburo.
  - El peor caso con bse_low es 4.5 pp (Q980_0h_WC_Overview_Nital), y otras tres ROIs están entre 3.8 y 4.0 pp. Están cerca de la tolerancia, pero todas por debajo.
  - Cross-fit (modelos de 1 espécimen, más débiles): bse_low 3.78 pp con el 83 % de las ROIs dentro de tolerancia, bse_high 1.74 (96 %), se_high 4.51 (71 %) y se_low 8.24 (46 %).
- **La incertidumbre sí informa:** Spearman(std de fracción, |error|) = 0.64 en cross-fit y 0.63 en test; con píxeles inciertos, 0.66 y 0.74. En la figura, con std ≤ ~1 pp casi todo error es < 5 pp. Los errores > 5 pp aparecen con std ≳ 1.5 pp, sobre todo en SE. Hay **un error confiado** claro: una se_low cross-fit con std ≈ 0.02 pp y error ≈ 21 pp. Es un buen ejemplo para el vídeo.
- `python eval/run_policies.py --config subset_v1` → `results/policies/subset_v1/` (roi_results.csv, summary.json, rule_params.json con los parámetros ajustados por fold y λ, traces.jsonl). La rule_policy ajustada en cross-fit acaba siendo casi always_low: acepta bse_low con std ≤ 1-2 pp y, en el fold AsCast, pide se_low pero se queda con bse_low (min_std). En test da 2.37 pp, cobertura 1.0, 0 wrong stops y un coste medio de 515 550. **λ no cambia nada**, porque la precisión domina la utilidad. El comparador aleatorio de igual coste da lo mismo (2.37).

#### Conclusión honesta y decisión abierta (para Jesús)
- **Con la tolerancia pre-registrada de 5 pp y este segmentador, el problema de decisión del subset es casi trivial: aceptar bse_low siempre ya da 0 wrong stops con cobertura 1.0.** Ninguna política, con o sin LLM, puede mejorar en wrong stops ni en cobertura. Solo cabe bajar el MAE pagando vistas caras (always_high: 1.34 pp a 26× coste; random 50 %: 1.76 pp). El LLM no tiene margen para ganar a la rule_policy en el criterio principal. Hay que decirlo así, no esconderlo.
- **No se ha cambiado la tolerancia ni nada tras ver test.** Opciones para que la parte de decisión tenga contenido (hay que elegir antes de seguir; cualquiera se declara como extensión o análisis post hoc, nunca sustituye al resultado pre-registrado):
  1. **Desplazamiento de dominio con el dataset completo** (recomendada). Tomar como "primera vista" adquisiciones del held-out de otros SEM o kV (VEGA3, 5/20 kV), donde el modelo no ha visto ese aspecto, dejando el replay con las vistas registradas. Ahí bse_low probablemente falla y decidir sí importa. Requiere un split o manifest nuevo, que el starter admite como extensión. Encaja con "Know when to stop" y con el premio de Anthropic (decisiones sobre el instrumento).
  2. **Régimen de pocos datos**: usar el ensemble de 1 espécimen (83 % dentro de tolerancia con bse_low) como segmentador del agente. El problema de decisión existe, pero es artificial.
  3. **Tolerancia más estricta (2 pp)** como análisis de sensibilidad declarado post hoc. Es lo más barato, pero el más débil por la regla 4.
  4. **Recortes de 512 (48 casos)**: más casos y errores por tesela mayores, así que habría más decisiones no triviales. Estaba en el plan y es compatible con 1-3.
- Tampoco se ha entrenado full_v1. Con 2.37 pp del subset, su valor principal sería la robustez a otros SEM y kV, es decir, la opción 1.

### 2026-12-15 23:05 · Decisión de Jesús: opción 1 (cambio de dominio) + opción 4 (teselas 512). Pre-registro
- Instrucción: definir el split y las políticas, incluida una regla fuerte sin LLM recalibrada, y hacer commit antes de mirar test. El resultado del starter sigue siendo el principal declarado. Lanzar full_v1.
- **full_v1 lanzado** (`python seg/train.py --config full_v1`, log en `results/seg/train_full_v1.log`). Unos 6 min por modelo compartiendo GPU, ~3 h para los 30.
- **Pre-registro completo en `eval/PREREG_domain_shift.md`.** Commiteado ANTES de cualquier inferencia de test del escenario; a esa hora solo corría la segmentación cross-fit de especímenes de entrenamiento. Resumen:
  - Split `eval/ds_manifest.py` → `results/domain_shift/manifest.json`: 544 episodios (región × SEM × kV × tesela de 512 del recorte central de 1024). Todos empiezan con bse_low, por lo que solo entran 136 de 143 condiciones. Estratos: in_domain (NanoLab a 10 kV, 48), starter_tiles (los mismos 48 con las 4 vistas del starter, que es la opción 4 sobre la evaluación estándar), shifted (496) y llm_subset (48 episodios shifted, uno por región y tesela, elegidos con semilla 0).
  - Segmentadores: `subset_v1` (análisis principal de la extensión: el cambio de instrumento es real) y `full_v1` (mitigación).
  - Objetivo idéntico al estándar (+1/−2/0 − λ·coste/C, con C = una vista de 10 µs en 512²).
  - **Regla fuerte recalibrada `calibrated_rule@λ`**:
    - Una logística, ajustada solo con cross-fit, estima P(|err| ≤ 5) a partir de la std del ensemble, los píxeles inciertos, la fracción, el acuerdo con bse_low, el detector, el dwell, los kV y el SEM.
    - Acepta si P ≥ 2/3, el equilibrio de la utilidad.
    - Pide una vista según el valor esperado myope con priors cross-fit por (SEM, kV, vista).
  - Además: rule_policy@λ generalizada (rejilla de 960, orden aprendido) y los controles always_low/high, random_up@0.5, random_matched@λ, training_mean y oracle_view.
  - Agente LLM pre-registrado: llm_subset, λ = 0.1, 3 repeticiones y ablaciones. Criterio: utilidad@0.1 > máx(calibrated_rule, rule_policy). **No hay `ANTHROPIC_API_KEY` en el entorno**, así que el agente queda pendiente.
- Cambio técnico: `Ensemble.batched` mete las 8 transformaciones de TTA en un solo lote (solo entradas cuadradas). Es unas 2× más rápido y difiere ≤ 5e-4 en prob del bucle. Los resultados ya publicados de subset_v1 en el escenario estándar se calcularon con el bucle y no cambian.
- Pruebas de humo con datos sintéticos: la calibración tarda 0.1 s y la rejilla 13 s por fold. Al subir λ, la regla calibrada reduce el coste.
- Lanzado `python eval/ds_segment.py --config subset_v1 --roles crossfit` (log en `results/domain_shift/seg_crossfit_subset_v1.log`).

### 2026-12-15 23:45 · Agente LLM: código preparado (sin ejecutar contra la API)
- `agent/agent.py` usa un bucle manual de tool use con el SDK oficial (`anthropic` 2.21.0). Elijo bucle manual y no tool runner para controlar la traza, las ablaciones y el cliente simulado.
  - Herramientas: request_view, segment (devuelve fraction, fraction_std, uncertain_px y `p_ok_calibrated`, la misma logística de la calibrated_rule), compare_views, look (imagen PNG de 1152×384 con tesela | contorno de la máscara | std del ensemble) y literature y decide.
  - Prompt de sistema fijo y cacheable, con el objetivo +1/−2/0 − λ·coste/C.
  - Ablaciones: no_vision, no_literature y no_metadata.
  - Modelos: `claude-sonnet-5-5` para iterar y `claude-opus-5-5` para la ejecución final, con effort `medium` por defecto. Activo `fallbacks: "default"` ante rechazos y **registro en la traza qué modelo respondió** (`served_models`), por si un fallback cambia el modelo evaluado.
  - `MockClient` reproduce la calibrated_rule con la misma interfaz de mensajes, para probar sin API.
- `eval/run_agent.py`: `--split dev` usa 24 episodios shifted de especímenes de entrenamiento con el ensemble de un espécimen, para iterar el prompt sin tocar test; dev es optimista y no se reporta. `--split test` usa el llm_subset pre-registrado. Se puede reanudar: omite los episodios ya hechos.
- **Pendiente de Jesús**: (1) `ANTHROPIC_API_KEY`, que no está en el entorno; (2) Valency (cuenta y MCP). Sin caché de literatura, la herramienta `literature` responde "unavailable". **No he inventado notas de literatura**: `agent/literature_cache.json` se rellenará con respuestas reales de Valency y sus citas.

### 2026-12-16 01:40 · Extensión cambio de dominio, subset_v1: resultados de las políticas pre-registradas
- Comandos: `python eval/ds_segment.py --config subset_v1` (cross-fit 5960 vistas + test 3172, label-free) y `python eval/ds_policies.py --config subset_v1` → `results/domain_shift/subset_v1/{episode_results.csv, summary.json, calibration.json, traces.jsonl}`.
- Prueba del agente con el MockClient en 3 episodios dev: la fontanería funciona de principio a fin (request → segment → request → decide), incluida la puntuación. `look()` también funciona. Ejemplo: VEGA3 a 10 kV, bse_low: la imagen es casi ruido puro y el ensemble discrepa mucho.
- **Resultados, utilidad media@λ (macro por espécimen):**

| conjunto | always_low | always_high | random_matched@0.1 | rule_policy@0.1 | **calibrated_rule@0.1** | oracle (cota) |
|---|---:|---:|---:|---:|---:|---:|
| starter_tiles (48, opción 4) | +0.50 (MAE 2.69, ws 17 %) | +0.77 (1.54) | +0.69 | +0.45 | **+0.81** (MAE 1.56, ws 2 %, cob. 1.0) | +0.93 |
| shifted (496) | −0.29 (MAE 12.2, ws 43 %) | **+0.25** (3.99, ws 21 %) | +0.01 | +0.22 | +0.20 (cob. 0.64, ws 11 %) | +0.74 |
| llm_subset (48) | −0.20 | **+0.44** | +0.14 | +0.18 | +0.34 (cob. 0.71, ws 8 %) | +0.80 |

- Lectura honesta:
  1. **Teselas de 512 in-domain (opción 4):** la decisión ya no es trivial, porque bse_low comete un 17 % de wrong stops por tesela. La calibrated_rule gana a todos los controles (+0.81 frente a +0.77 de always_high y +0.69 del aleatorio de igual coste). **El "know when to stop" funciona aquí.**
  2. **Con cambio de instrumento**, bse_low se hunde (12.2 pp de MAE y 43 % de wrong stops). Hay mucho margen: el oráculo llega a +0.74.
  3. **Las dos reglas pre-registradas pierden contra el control trivial always_high** en shifted (+0.20/+0.22 frente a +0.25) y en llm_subset (+0.34 frente a +0.44). Como se anticipó en el pre-registro, la calibración con modelos de un solo espécimen la hace demasiado conservadora: en shifted acepta solo el 64 %.
  4. **Por microscopio (shifted, U@0.1):** en el VEGA3 la calibrated_rule casi siempre se abstiene (cobertura 16-22 %) y saca ≈ 0, frente a −1.49 de always_high a 5 kV. Ahí "sabe parar". En los Helios y en el Zeiss a 20 kV es demasiado prudente: Helios NanoLab a 20 kV da +0.11 frente a +0.65 de always_high, y PFIB a 20 kV da −0.01 frente a +0.49. La rule_policy también falla, pero de otra forma.
- **Para el agente** (criterio pre-registrado: superar a máx(calibrated, rule_policy)@0.1 = +0.34 en llm_subset): debe también superar a always_high (+0.44) para que el resultado signifique algo. Lo diré así aunque el pre-registro solo nombre las reglas. Hay un hueco claro: abstenerse donde la imagen es ruido (VEGA3) y aceptar donde la imagen se ve bien aunque el calibrador pesimista dude.
- **No he cambiado ninguna regla tras ver esto.** Una regla recalibrada post hoc (por ejemplo, con un umbral menor de 2/3 o un calibrador ajustado de otra forma) solo podría reportarse como análisis post hoc separado.

### 2026-12-16 ~04:00 · Literatura vía Valency (MCP conectado en la sesión)
- Valency quedó accesible en esta sesión de Claude Code a través del conector de claude.ai. Hice 4 consultas `semantic_search_papers`; las consultas solo contienen términos científicos, sin datos del proyecto ni personales.
- `agent/literature_cache.json` contiene notas **parafraseadas solo de los abstracts**, cada una con su cita:
  - Contraste BSE frente a kV (Aoyama et al. 2016, doi:10.1093/jmicro/dfv026): a más kV, más contraste Z; a bajo kV dominan la canalización y la topografía.
  - Contraste BSE por densidad de defectos (Sato et al. 2016, doi:10.1093/jmicro/dfv022).
  - **Carburos secundarios en HCCI desestabilizada a 980 °C** (Guitar et al. 2023, Sci. Rep., doi:10.1038/s41598-023-36364-1, del grupo de Mücklich, el mismo que el del dataset; Wiengmoon 2021; Xiong 2024).
  - **Transferencia de segmentadores entre ataques y modalidades** (Goetz et al. 2021, arXiv:2107.13841, también del grupo de Mücklich y Müller): el mIoU cae de 82 % a 61 % y a 50 % sin adaptación de dominio.
  - Solapamiento de niveles de gris entre carburo y matriz (Gercek et al. 2025, arXiv:2511.11485).
  - Para los **rangos de fracción de carburo eutéctico en HCCI no encontré una fuente específica**, así que la caché lo dice explícitamente y no se inventa un prior.
- Decisiones que pueden cambiar, y que medirá la ablación `no_literature`: desconfiar del segmentador en microscopios o kV distintos de los de entrenamiento (Goetz), preferir BSE a kV alto frente a bajo (Aoyama) y sospechar falsos positivos en Q980 (Guitar). Que la literatura ayude a decidir se medirá comparando las decisiones con y sin `literature`, no contando búsquedas.

### 2026-12-16 ~06:00 · full_v1 entrenado y evaluado (estándar y cambio de dominio)
- Pipeline `bash eval/pipeline_full_v1.sh`: los 30 modelos (unos 7-13 min cada uno, compartiendo GPU), después `seg/evaluate.py`, `eval/run_policies.py`, `eval/ds_segment.py` y `eval/ds_policies.py`. Imágenes extra por fold listadas en `results/inventory/extra_images_by_fold.csv` (482-486).
- **Evaluación estándar del starter (resultado principal):** MAE con bse_low **1.81 pp** (subset_v1: 2.37) y con bse_high 1.25 (1.34). Por vista: se_high 2.74 y se_low 4.41. ROIs ≤ 5 pp: 12/12 en BSE y 9/12 en SE. Spearman std-error: 0.58 en cross-fit y 0.55 en test. La rule_policy@0.1 se abstiene en el 25 % sin necesidad (MAE 1.40 en los aceptados, 0 wrong stops), así que en utilidad queda por debajo de always_low.
- **Cambio de dominio (utilidad@0.1, macro):**

| conjunto | always_low | always_high | rule_policy@0.1 | calibrated_rule@0.1 | random_matched@0.1 | oracle |
|---|---:|---:|---:|---:|---:|---:|
| starter_tiles | +0.62 (ws 12 %) | **+0.90** | +0.62 | +0.40 (ws 17 %) | +0.50 | +0.93 |
| shifted | +0.11 (MAE 5.1, ws 29 %) | **+0.38** | +0.35 | +0.13 (cob. 0.89, ws 23 %) | +0.13 | +0.74 |
| llm_subset | −0.01 | **+0.51** | +0.28 | −0.03 | +0.03 | +0.87 |

- Lectura honesta:
  1. **El dataset completo sirve como mitigación del cambio de instrumento:** en shifted, el MAE con bse_low baja de 12.2 a 5.1 pp y los wrong stops del 43 % al 29 %.
  2. **La calibrated_rule no es robusta.** Con subset_v1 es demasiado prudente; con full_v1, demasiado confiada. Su calibrador se ajusta con modelos de un solo espécimen, cuyo error no se parece al del modelo de dos especímenes. Es un hallazgo en sí mismo: **calibrar la confianza entre especímenes con 3 especímenes no transfiere**, que es justo lo que el README del reto pide estudiar.
  3. **always_high es el control más difícil de batir** en casi todos los conjuntos y con los dos segmentadores. Solo la calibrated_rule con subset_v1 en starter_tiles lo supera (+0.81 frente a +0.77).
  4. Para el agente: el listón real es always_high en llm_subset (+0.44 con subset_v1 y +0.51 con full_v1). Hay margen hasta el oráculo (+0.80 / +0.87).
- Figuras: `figures/domain_shift_full_v1.png` y `figures/domain_shift_subset_v1.png`.
- **Pendiente:** ejecutar el agente LLM. Necesita `ANTHROPIC_API_KEY`; el `/login` de Claude Code no crea una clave de API para el SDK.

### 2026-12-16 ~09:30 · ANÁLISIS POST HOC (diseñado después de ver test): regla `high_gate@t`
- Instrucción de Jesús: añadir una regla recalibrada a posteriori **solo como análisis separado**, etiquetada como "diseñada después de ver test". El resultado principal y el pre-registro no cambian.
- Diseño (motivado por lo visto en test): always_high gana en shifted pero se hunde en el VEGA3, donde la calibrated_rule acierta al abstenerse. `high_gate@t` adquiere bse_low y bse_high, y acepta bse_high si P(ok|bse_high) ≥ t según la logística **pre-registrada** del fold (cross-fit, sin held-out). Si no, se abstiene. Barro t ∈ {0, 0.1, …, 2/3} y reporto la curva entera. No elijo t con test.
- Comandos: `python eval/posthoc/posthoc_rule.py --config {subset_v1,full_v1}` → `results/domain_shift/<cfg>/posthoc/summary.json`; `python eval/posthoc/plot_posthoc.py` → `figures/posthoc_high_gate.png` (título en rojo: POST HOC).
- Utilidad@0.1 (macro). t = 0 equivale a always_high; t = 2/3 es el umbral de equilibrio, que no se ajusta:

| conjunto | subset_v1 t=0 | t=0.4 | t=2/3 | full_v1 t=0 | t=0.4 | t=2/3 |
|---|---:|---:|---:|---:|---:|---:|
| starter_tiles | +0.77 | +0.77 | +0.77 | +0.90 | +0.85 | +0.81 |
| shifted | +0.25 | +0.45 | +0.43 | +0.38 | +0.47 | +0.50 |
| llm_subset | +0.44 | +0.55 | +0.49 | +0.51 | +0.57 | +0.53 |

- Lectura: **combinar la vista buena (bse_high) con el calibrador solo como puerta de abstención** gana a always_high y a las reglas pre-registradas en shifted, con los dos segmentadores y en todo el rango 0.2-2/3. Lo que fallaba de la calibrated_rule era sobre todo la elección de vista (priors pesimistas), no la puerta. Con t = 2/3, que no tiene nada ajustado, sigue ganando en shifted. **Pero es post hoc**: la idea salió de mirar test. Si el agente LLM no supera esta curva, la conclusión honesta será que una regla simple de dos pasos basta.
- Para el reporte del agente: se comparará con el criterio pre-registrado (máx de las reglas pre-registradas) y, por separado y con la etiqueta post hoc, con high_gate@2/3.

### 2026-12-16 ~10:30 · Reglas de experto en el prompt + ensayo del prompt sin API (NO es resultado)
- **Reglas de experto de Jesús** añadidas al SYSTEM (`agent/agent.py`) como reglas 1-6, tal cual, traducidas al inglés como el resto del prompt. Avisos honestos:
  - **Regla 2 (VEGA3 = ruido → abstenerse):** el ruido del VEGA3 ya se había visto en dev con el mock (entrada de 01:40), pero la idea de que abstenerse allí paga vino de **mirar resultados de test** (el VEGA3 en shifted). Es una posible contaminación leve del prompt con test. La ablación natural (quitar la regla 2) se puede correr si sobra presupuesto.
  - **Regla 4 (Vilella → no usar SE) contradice los datos cross-fit de este segmentador** (subset_v1, solo especímenes de entrenamiento). Porcentaje dentro de 5 pp: se_high 77 % con Vilella frente a 66 % con Nital. En Q980_0h_WC y Q980_9h_AC, se_high es la **mejor** vista (90 % y 87 %, frente a 82 % y 78 % de bse_high). La regla vale para umbralizar intensidades (ver d' en la entrada de exploración), pero el U-Net aprende de los bordes. **La mantengo, pero añado al prompt que, si una heurística choca con `crossfit_view_accuracy`, prevalece la medida.** Pendiente de que Jesús lo confirme.
  - Regla 6 ("fracción muy distinta de muestras parecidas"): para que sea aplicable, el contexto ahora incluye `similar_training_regions`, las fracciones de referencia de las 4 teselas de regiones con el mismo ataque y tipo en los especímenes de ENTRENAMIENTO del segmentador. Son etiquetas de entrenamiento, y el código asserta que el espécimen del episodio no está entre ellos. Varían mucho entre teselas (0.00-0.71), así que es un prior débil.
- **Nuevo `agent/context.py`**, contexto derivado solo de entrenamiento: `segmenter_training_conditions` (necesario para la regla 1), `similar_training_regions` y `crossfit_view_accuracy` (la tasa cross-fit de acierto por vista en ese SEM y kV, con n). Es **la misma señal que usa la calibrated_rule** para elegir vista, así que la comparación es justa. Con `--no-metadata` no se pasa nada de contexto.
- **Ensayo (`eval/rehearse.py`)**: hice de agente en los episodios dev 0-3, con exactamente el prompt, las herramientas y las imágenes del agente real. La referencia solo se revela después de decidir (`--reveal`).

| ep | condición | mi decisión | resultado |
|---|---|---|---|
| 0 | AsCast Nital Overview, Zeiss 10 kV | bse_low P(ok)=0.57 → pido bse_high (P=0.84, std 1.6 pp) → acepto 0.377 | error 1.35 pp ✓ |
| 1 | Q980_9h_AC Vilella Detail, VEGA3 10 kV | ruido, P=0.09 → me abstengo | ref = 0.00; bse_low (0.03) habría acertado por suerte; bse_high habría fallado (5.3 pp) |
| 2 | Q980_9h_AC Vilella Overview, PFIB 5 kV | P=0.73 pero kV no visto → pido bse_high: coincide (Δ 0.27 pp, IoU 0.92, P=0.88) → acepto 0.205 | **error 7.5 pp ✗: wrong stop confiado** |
| 3 | AsCast Nital Detail, VEGA3 5 kV | ruido, f = 0.95 absurda → me abstengo | ref = 0.67 ✓ (bse_high también falla: 0.91) |

- **Dónde razoné mal o me faltó información, y qué cambié:**
  1. **El contorno rojo de `look` engaña:** con f = 0.95 (ep. 3) dibujaba los *huecos* y parecía una máscara pequeña. No sabía de qué lado estaba el carburo. → Ahora el carburo predicho se tiñe de rojo y el texto da la fracción. Con el relleno, el fallo del ep. 2 se ve: regiones lisas y claras con forma de carburo quedan sin máscara.
  2. **Tomé el acuerdo bse_low/bse_high como confirmación (ep. 2).** Es evidencia débil: mismo mecanismo de contraste y mismo segmentador. → Añadida la regla 7: el acuerdo entre las dos BSE es débil; busca regiones lisas bien delimitadas sin máscara.
  3. **No sabía qué vista suele funcionar en cada microscopio y kV**, y pedí bse_high por costumbre. El mock (la lógica de calibrated_rule) acertó el ep. 2 con se_low (1.8 pp) gracias a esas tasas. → Añadida `crossfit_view_accuracy`.
  4. **Unidades:** `fraction_std` = 0.038 se lee mal (es 3.8 pp). → Unidades explicadas en el prompt.
  5. La regla 1 no se podía aplicar sin saber las condiciones de entrenamiento. → Añadidas al contexto.
- Prueba de humo con el mock: funciona de principio a fin, también con `--no-metadata`.
- Mi utilidad@0.1 en estos 4 episodios: ≈ −0.32 (always_high habría sacado ≈ −1.3). Con n = 4 y dev, **no significa nada y no se reporta**.

### 2026-12-16 ~12:00 · Agente listo para lanzarse con un solo comando + estimación de coste
- **Comando único** (en cuanto exista la clave): `python eval/run_campaign.py`, con `--max-usd 100` por defecto y `--optional` para los tramos extra.
  1. `estimate_cost.py --exact`: cuenta el prefijo real con el endpoint de token counting.
  2. **dev** con Sonnet 5.5, ×1 (24 episodios). Le sigue una **puerta de fontanería, no de rendimiento**: se detiene si más del 10 % de los episodios acaban con error, refusal o sin `decide`. No miro la utilidad de dev para decidir si seguir, para no ajustar nada con dev de forma implícita.
  3. **test subset_v1 con Opus 5.5**: full, no_vision, no_literature y no_metadata, ×3 cada uno (576 episodios). Con `--optional`, además full_v1 Opus ×3 y subset_v1 Sonnet ×3.
  4. Al final, `summarize_agent.py` y `plot_agent.py` → `results/agent/<cfg>/test/summary.{json,md}` y `figures/agent_<cfg>.png`.
  - Antes de cada tramo mide el gasto real en las trazas (`usage`) y se detiene si supera `--max-usd`. Es reanudable.
- `run_agent.py`:
  - `--workers 4` (hilos; la API es el cuello de botella).
  - Precalienta la caché de segmentación (label-free), así que los hilos no tocan la GPU.
  - El cliente usa `max_retries=8` con el backoff del SDK.
  - Prueba de humo con el mock: 6 episodios × 2 repeticiones con 3 hilos, reanudación incluida. OK.
- `summarize_agent.py`, por repetición:
  - Macro-media por espécimen, como en el pre-registro, y media / mín / máx sobre repeticiones.
  - Tokens y USD.
  - Herramientas usadas por episodio y `served_models`, para detectar fallbacks.
  - **Cambio de decisión pareado entre full y cada ablación**: si quitar `literature` no cambia acciones ni vistas, Valency no aportó, y se dirá.
  - Compara con el listón pre-registrado y los controles. Muestra también, con su etiqueta, la post hoc high_gate@0.67.
- **Estimación de coste** (`python eval/estimate_cost.py`; precios de la doc oficial a 2026-12-16):
  - Opus 5.5: $4 entrada / $5 escritura de caché / $0.20 lectura / $20 salida por MTok.
  - Sonnet 5.5: $2 / $2.5 / $0.10 / $10.
  - Prefijo ≈ 2.6k tokens (estimado a 3 caracteres/token), imagen ≈ 590 tokens, literature ≈ 1.1k.
  - Escenarios por episodio: bajo (4 turnos, 1 imagen, 200 tokens de salida por turno), típico (7, 2, 400) y alto (10, 3, 900).

| tramo | episodios | USD bajo | típico | alto |
|---|---:|---:|---:|---:|
| dev Sonnet ×1 | 24 | 0.40 | 1.16 | 3.27 |
| test subset_v1 Opus, 4 configuraciones ×3 | 576 | 19.3 | 55.4 | 156.9 |
| **total obligatorio** | 600 | **19.7** | **56.6** | **160.2** |
| opcionales (full_v1 Opus ×3 + Sonnet ×3) | 288 | 7.2 | 20.8 | 58.9 |

  - El coste lo domina la **salida** (razonamiento con effort medium). La mayor incertidumbre es cuánto razona Opus por turno. Tras los primeros episodios de dev, el gasto medido calibra la estimación. Con `--max-usd 100` el tramo alto no se completaría: habría que bajar a `--effort low` o recortar ablaciones (no_metadata primero).

### 2026-12-16 ~13:00 · Análisis de errores: fallo confiado y surcos de Nital (descriptivo)
- `python eval/error_analysis.py` → `figures/error_confident.png`, `figures/error_nital_grooves.png` y `results/exploration/error_analysis.json`. Las etiquetas se usan solo para describir fallos ya ocurridos; no se ajusta nada.
- **A) Fallo confiado** (evaluación estándar, cross-fit): el modelo entrenado solo con AsCast, sobre Q980_9h_AC_Overview_Nital en se_low.
  - Predice f = 0.0003 frente a la referencia 0.209: **error de 20.8 pp con std de 0.02 pp** y uncertain_px = 0.05 %.
  - Los 5 miembros dan entre 0.0000 y 0.0005: **fallan todos igual**, así que la std del ensemble no lo puede detectar. Es un fallo de dominio compartido (SE low de un estado tratado visto por modelos que solo vieron AsCast), no ruido entre semillas.
  - En la misma región, bse_low da 0.145 (std 3.2 pp, error 6.3).
  - **Señales sin etiquetas que sí lo delatan:** (1) la discrepancia con bse_low, 14.5 pp; (2) una fracción ≈ 0 en una región Overview, cuyas regiones parecidas de entrenamiento valen 0.09-0.31. Son exactamente lo que miden `compare_views` y las reglas 6 y 7 del prompt, y la característica `agree_first` de la logística.
  - En la figura de dispersión std–error (todas las predicciones de subset_v1) es el único punto con error > 5 pp y std < 0.5 pp. La correlación general se mantiene: los errores grandes vienen con std ≳ 1.5 pp, sobre todo en SE.
- **B) Surcos de Nital** (AsCast_Detail_Nital, el fold del held-out AsCast): umbral "fitted" del starter, ajustado en Q980, frente al U-Net subset_v1 del fold.
  - bse_high: el umbral da f = 0.12 frente a la referencia 0.62 (**error de 50 pp**); el U-Net, 0.62 (**0.3 pp**).
  - se_high: el umbral da 0.48 (14 pp de error); el U-Net, 0.66 (3.5 pp).
  - **Corrección de la entrada de exploración (2026-12-15).** Allí escribí que "un umbral global en BSE confunde surco con carburo y falla unos 50 pp". Medido ahora, **el error es casi todo carburo perdido, no surcos tomados por carburo**: falsos negativos en el 53 % de la imagen y falsos positivos en el 2.8 %.
  - El mecanismo: la banda negra del surco y los bordes ocupan el extremo oscuro tras la normalización 1-99 %. El carburo, gris medio y fase continua (62 %), queda por encima del umbral 0.55, calibrado en Q980, donde el carburo es la fase minoritaria y oscura. Los píxeles de surco (proxy: < percentil 5 en una franja de 6 px junto al borde, fuera del carburo) son pocos (0.4 %); el umbral los marca todos como carburo, y el U-Net el 66 % en BSE y el 9 % en SE.
  - Lectura: la confusión con los surcos existe, pero es un efecto de segundo orden en el área. Lo que rompe el umbral es el **cambio de fracción y fase continua entre estados**, que el U-Net resuelve por forma y textura.
- Implicación para el agente: la regla 3 del experto (las zonas negras alargadas en SE con Nital pueden ser surcos) es correcta como descripción, pero su efecto en el área es pequeño con el U-Net. Los datos cross-fit de subset_v1 (solo entrenamiento) muestran SE peor con Nital que con Vilella (se_high: 66 % frente a 77 % dentro de 5 pp), lo que encaja con la dirección de la regla.

### 2026-12-16 ~14:00 · README y guion del vídeo (borrador)
- `README.md` (nuevo, en raíz): el problema, el resultado principal (evaluación estándar), la extensión de cambio de dominio con su tabla, el análisis post hoc con su etiqueta, el agente (con el hueco "pending"), el análisis de errores, cómo reproducirlo (comandos verificados contra los scripts) y las limitaciones.
- `docs/VIDEO_SCRIPT.md`: borrador de 3:00 en 7 bloques con tiempos, texto para leer y figura de cada plano. **[AGENT]** marca los huecos que quedan para el resultado del agente. Notas: la traza que se enseñe se elige con una regla fijada antes (la primera del archivo), no la más bonita, y hay un plan B si el agente pierde.
- **Decisión: README y guion en inglés**, porque el jurado del hackathon es internacional. La bitácora y CLAUDE.md siguen en español. Si Jesús los prefiere en español, traducirlos es inmediato.
- Pendiente de lo que no necesita clave: nada bloqueante. Falta el resumen de 1-2 páginas, que conviene escribir cuando esté el resultado del agente; su estructura es la del README.

### 2026-12-16 ~15:00 · Créditos de API: la clave se lee de un archivo fuera del repo
- Instrucción de Jesús: la clave está en `D:\Proyectos\anthropic_key.txt`, fuera del repo. Los scripts la leen solo al ejecutarse; nunca se imprime, nunca se copia al proyecto y no se exporta en la sesión de Claude.
- Nuevo `agent/keyfile.py`. `make_client()` lee el archivo solo al crear el cliente y le pasa la clave al SDK como `api_key=`, sin tocar `os.environ`. Rechaza un archivo de clave que esté dentro del repo. Si `ANTHROPIC_API_KEY` existiera en el entorno, tendría prioridad, aunque no la uso. Lo usan `AnthropicClient`, `estimate_cost.py --exact` y `run_campaign.py`, este último para comprobar que la clave existe. CLAUDE.md y README actualizados. No he leído ni mostrado el contenido del archivo: solo he comprobado que existe.
- Las tareas 1 (regla post hoc) y 2 (reglas de experto en el prompt) de la nueva lista **ya estaban hechas** en las entradas de 09:30 y 10:30 (commits 505cc2e y 3996cb3). No las repito.
- **Estimación de coste con conteo real de tokens** (`python eval/estimate_cost.py --exact`): prefijo de 3 011 tokens (2.53 caracteres/token; antes había supuesto 3.0).
  - **dev con Sonnet ×1 (24 episodios): 0.42 / 1.19 / 3.33 USD** (bajo / típico / alto).
  - **Cada configuración de test con Opus ×3 (144 episodios): 5.1 / 14.3 / 40.0 USD.**
  - Las 4 configuraciones obligatorias: 20.7 / 58.5 / 163 USD.
  - La medida real del primer dev sustituirá a esta estimación.

### 2026-12-16 ~16:30 · Agente en dev: 3 iteraciones del prompt (solo dev) y congelación
- `python eval/run_agent.py --split dev --model claude-sonnet-5-5 --reps 1` (24 episodios). Nuevo `eval/dev_baselines.py`: controles sobre los mismos episodios dev, con etiquetas de entrenamiento, que están permitidas. El mock no sirve de control en dev: su calibrador incluye esos episodios, así que su +0.74 es optimista.
- **Controles en dev**: always_low −1.01, always_high −0.24, mejor vista según el prior cross-fit +0.02, oráculo +0.88. Dev es más duro que test porque usa modelos de un solo espécimen.

| iteración | cambio | U@0.1 | cobertura | wrong stops | coste (C) | USD |
|---|---|---:|---:|---:|---:|---:|
| 1 | prompt con las reglas de experto (estado de las 12:00) | +0.11 | 0.38 | 8 % | 0.37 | 0.35 |
| 2 | "desconfiar implica comprar una vista mejor, no abstenerse", con valor de una vista ≈ λ·coste frente a +1; abstenerse sin comprar solo si hay ruido o ninguna vista es buena; campo `condition_seen_by_segmenter` | +0.30 | 0.60 | 8 % | 0.55 | ~0.43 |
| 3 | regla 1 operativa: con condición no vista, no aceptar bse_low sola; confirmar con una segunda vista buena, preferiblemente de otro detector | **+0.43** | 0.62 | 4 % | 0.74 | ~0.42 |

- Diagnóstico de la iteración 1: el agente se abstenía tras bse_low **sin comprar otra vista** en 9 episodios donde alguna vista acertaba. Aplicaba "desconfía" (regla 1) como "abstente". También confundió el Helios G4 PFIB con el NanoLab de entrenamiento ("conditions match"); de ahí el campo booleano.
- Diagnóstico de la iteración 2: hubo 2 wrong stops. El primero, el PFIB a 5 kV t0, es el mismo episodio que me engañó en el ensayo: aceptó bse_low sola diciendo "unseen conditions, moderate confidence". El segundo, AsCast Detail Vilella PFIB a 10 kV, falla por 5.1 pp con todas las vistas entre 4 y 5 pp: mala suerte, no un error de razonamiento. Sigue fallando en la iteración 3, como se esperaba.
- **Uso de herramientas** (iteración 3, por episodio): 1.9 request_view, 1.9 segment, 0.54 look y **0 literature**. El agente **no consultó la literatura nunca** en dev. No he añadido instrucciones para forzarla, porque eso solo inflaría el número de llamadas. Lo que aporte se verá en la ablación no_literature; si sale nula, se dirá. Las reglas de experto del prompt ya recogen parte de esa literatura.
- Tokens medidos por episodio (Sonnet, iteración 3): 3.5 turnos; 4.4k de escritura de caché, 9.8k de lectura de caché y 0.55k de salida. **0.017 USD por episodio.** Con los mismos tokens en Opus serían 0.035 USD, unos 5 USD por configuración ×3 (144 episodios). Mi estimación "típica" de 14 USD sobrestimaba la salida. **Estimación para test**: 4 configuraciones obligatorias ≈ 20-30 USD; los opcionales (full_v1 con Opus y subset_v1 con Sonnet) ≈ 8-10 USD.
- Ruido: una sola repetición en dev, así que la diferencia entre iteraciones incluye variación de muestreo. No hice más iteraciones para no sobreajustar a 24 episodios.
- **Congelado**: hashes y plan de test en `eval/PREREG_domain_shift.md` §7. Decisión: lanzar también los secundarios (`--optional`), porque caben de sobra en el tope de 100 USD.

### 2026-12-16 ~19:00 · RESULTADO DEL AGENTE EN TEST (pre-registrado, se reporta tal cual)
- Comando: `python eval/run_campaign.py --optional --max-usd 100`. La puerta de dev pasó (0/24 errores). **Gasto total medido: 26.85 USD**: dev 0.42 + Opus 5.8 / 4.4 / 5.8 / 3.7 + full_v1 4.9 + Sonnet 1.8. Hubo 0 errores y 0 refusals, y `served_models` = siempre el modelo pedido, sin fallbacks. Los archivos congelados (`agent/`, `eval/run_agent.py`) no cambian desde el commit 57dcf7d (`git diff` vacío).
- **llm_subset, U@0.1, macro por espécimen; media [mín, máx] sobre 3 repeticiones:**

| run | U@0.1 | cobertura | MAE aceptados | wrong stops | coste (C) | cambio vs full |
|---|---:|---:|---:|---:|---:|---:|
| **Opus full (subset_v1)** | **+0.42 [+0.33, +0.53]** | 0.76 | 2.12 | 8 % | 1.11 | |
| Opus no_vision | +0.44 [+0.39, +0.46] | 0.58 | 2.06 | 1 % | 1.24 | acción 19 %, vistas 38 % |
| Opus no_literature | +0.33 [+0.21, +0.42] | 0.78 | 2.25 | 11 % | 1.17 | acción 10 %, vistas 25 % |
| Opus no_metadata | +0.26 [+0.26, +0.28] | 0.74 | 2.73 | 15 % | 0.36 | acción 19 %, vistas 89 % |
| Sonnet full (subset_v1) | +0.41 [+0.38, +0.46] | 0.61 | 2.08 | 3 % | 1.01 | |
| Opus full (full_v1) | +0.40 [+0.35, +0.45] | 0.88 | 2.23 | 14 % | 0.60 | |

- Controles en llm_subset, U@0.1 (subset_v1 / full_v1):
  - **listón pre-registrado** (máx. regla sin LLM): +0.34 / +0.28;
  - always_high: +0.44 / +0.51;
  - high_gate@2/3, POST HOC: +0.49 / +0.53;
  - oráculo: +0.80 / +0.87.
- **Lectura honesta:**
  1. **Criterio pre-registrado: cumplido en media** con subset_v1 (+0.42 frente a +0.34) y con full_v1 (+0.40 frente a +0.28). Pero la peor repetición de subset_v1 (+0.33) queda en el listón: la ventaja no es robusta entre repeticiones.
  2. **El agente no gana al control trivial always_high** (+0.42 frente a +0.44 con subset_v1; +0.40 frente a +0.51 con full_v1). Tampoco a la regla post hoc de dos pasos (+0.49 / +0.53). **Un LLM no aporta frente a "comprar siempre la vista buena y, como mucho, abstenerse con el calibrador".**
  3. Dónde gana y dónde pierde, por microscopio (subset_v1, agente frente a always_high):
     - **VEGA3**: +0.13 frente a −0.10. Se abstiene en el 61 % de los episodios y ahí sí "sabe parar".
     - **Helios NanoLab a 5/20 kV**: +0.52 frente a +0.90. Se abstiene un 25 % sin necesidad: la regla 1 ("desconfía si la condición no es la de entrenamiento") lo vuelve demasiado prudente justo donde la imagen es buena.
     - PFIB (0.68 frente a 0.70) y Zeiss (0.34 frente a 0.38): empate.
     - Por episodio y repetición: mejor que always_high por más de 0.5 en 17/144 y peor en 31/144.
     - Con full_v1 gana en el Zeiss (0.73 frente a 0.38) y pierde en el PFIB, el NanoLab y el VEGA3.
  4. **Visión: no aporta.** Sin `look`, la utilidad es igual o mejor (+0.44 frente a +0.42), con menos wrong stops (1 % frente a 8 %) y menos cobertura. Con la imagen, el agente se convence de aceptar más a menudo y se equivoca más.
  5. **Literatura (Valency): no aporta a las decisiones.** El agente la llamó en el **1 % de los episodios** (0.01 llamadas por episodio). La diferencia full − no_literature (+0.09) es variación entre repeticiones, no efecto del contenido: los rangos se solapan y la herramienta casi no se usó. Lo que sí entró en las decisiones son las heurísticas del experto incluidas en el prompt, algunas apoyadas en esa literatura (Goetz 2021 sobre la caída bajo cambio de dominio; Guitar 2023 sobre carburos secundarios a 980 °C). Esa vía no la mide ninguna ablación.
  6. **Metadatos (contexto de entrenamiento + estado, ataque, SEM, kV): es lo que más aporta.** Sin ellos cae a +0.26: compra muchas menos vistas (coste 0.36 frente a 1.11) y comete el doble de wrong stops (15 %). La precisión cross-fit por vista es la señal que guía qué comprar.
  7. Sonnet ≈ Opus (+0.41 frente a +0.42) a un tercio del coste.
- Trazas de ejemplo elegidas por regla fija (primer episodio, primer wrong stop y primera abstención de rep0): `eval/agent_traces.py` → `results/agent/subset_v1/test/claude-opus-5-5__lam0.1__full/example_traces.md`. El primer episodio es un buen ejemplo genuino: a 5 kV, el agente descarta bse_low porque "contó los bordes de surco como carburo", compra SE (cross-fit 0.97) y acepta con un error de 3.4 pp.
- Figuras: `figures/agent_subset_v1.png` y `figures/agent_full_v1.png`.
- No se retoca nada tras ver test. Cualquier mejora (por ejemplo, suavizar la regla 1 cuando la vista de alta precisión cross-fit coincide) sería post hoc.

---

## 2026-12-16 ~17:00 · RONDA 2 PRE-REGISTRADA Y CONGELADA (sin evaluar nada sobre ella)
**Qué:** segunda ronda con 48 episodios shifted nuevos (`round2_subset`, semilla 2, sin solapamiento con `llm_subset`), decidida tras la ronda 1 para probar las ideas 1 (Claude diseña la regla en código) y 3 (Valency medible: brazos con y sin notas de literatura). La idea 2 (híbrido) se descarta porque nació de ver test. La ronda 1 sigue siendo el resultado declarado. Detalle completo en `eval/PREREG_domain_shift.md` §8.
**Cambios:**
- `eval/ds_manifest.py` añade `round2_subset`. Se comprobó que el resto del manifiesto queda idéntico.
- `eval/run_agent.py` acepta `--split round2`.
- Nuevos: `eval/round2/{design_policy.py, sandbox_runner.py, eval_round2.py}`.
**Decisiones:**
- **Diseña Claude por la API en sesiones limpias, no yo**, porque esta sesión ya vio la ronda 1. El prompt es neutral y está congelado por hash.
- El diseñador solo ve datos cross-fit de los 2 especímenes de entrenamiento del fold. Evalúa sus borradores con validación cruzada entre ellos y nunca ve el held-out.
- 3 diseños × 2 brazos × 3 folds = 18 sesiones de Opus 5.5 (effort medium, como el agente). Tope de 30 USD.
- **Lo que ya se ha visto se declara:** agregados de shifted (que incluyen estos 48), segmentaciones sin etiquetas y `high_gate`. `high_gate@2/3` pasa a ser confirmatoria.
**Validación del evaluador** (en la ronda 1, sin tocar la ronda 2): una política de código always_high da +0.44, y las referencias reproducen la ronda 1 (+0.44 / +0.49 / agente Sonnet +0.41).
**Siguiente:** lanzar los 18 diseños y el agente Sonnet ×3, versionar los diseños, evaluar una vez y, en paralelo, escribir el resumen de 1-2 páginas.

## 2026-12-16 ~17:20 · Ronda 2: corrección técnica antes de diseñar
La primera sesión de diseño falló en el cliente, antes de cualquier llamada (0 tokens): el SDK exige streaming si `max_tokens` = 32000. Se baja a 16000, como en el agente, y se declara en PREREG §8.7 con el nuevo hash. No cambia nada más.

## 2026-12-16 ~18:00 · Ronda 2: 18 diseños hechos y versionados (ANTES de evaluar)
- **Diseños:** 18 sesiones de diseño (2 brazos × 3 repeticiones × 3 folds), todas servidas por `claude-opus-5-5`. Ninguna forzada (todas enviaron a tiempo). Coste: 6.62 USD (0.38 por sesión).
  Comando: `python eval/round2/design_policy.py --arm {lit,nolit} --rep {0,1,2}`.
- **Validación cruzada interna** (U@0.1, solo entre los dos especímenes de entrenamiento; no es test):
  - fold AsCast: 0.78-0.82;
  - los dos folds Q980: 0.23-0.35.
  - always_high en esa misma validación, en el fold AsCast: 0.35.
- **Literatura en el brazo lit:** los 9 diseños declaran al menos una nota usada; `segmenter_domain_shift` en 9/9 y `bse_contrast_voltage` en 7/9.
- **Ejemplo** (lit rep0, AsCast): empieza por se_low, sube a se_high si la std del ensemble es alta y se abstiene si sigue siendo alta; los umbrales son fijos, no ajustados por celda.
- **Agente congelado** con Sonnet ×3 en round2_subset: 144/144 episodios y 0 errores. Su log aún no se ha mirado.
- Hashes de los `policy.py` en `results/round2/designs/policy_hashes.sha256`.
- **Siguiente:** `python eval/round2/eval_round2.py`, una sola vez.

## 2026-12-16 ~18:15 · RESULTADO DE LA RONDA 2 (evaluada una sola vez, tal cual)
Comando: `python eval/round2/eval_round2.py` → `results/round2/summary__round2_subset.{json,md}`. Resultados en round2_subset (48 episodios nuevos), subset_v1, U@0.1, macro por espécimen:

| política | U@0.1 | cobertura | wrong stops |
|---|---:|---:|---:|
| Claude diseña la regla, con literatura (3 diseños) | +0.24 [+0.13, +0.44] | 0.65 | 10 % |
| Claude diseña la regla, sin literatura (3 diseños) | +0.24 [+0.19, +0.30] | 0.61 | 9 % |
| always_high | **+0.32** | 1.00 | 19 % |
| rule_policy@0.1 / calibrated_rule@0.1 | +0.22 / −0.06 | | |
| high_gate@2/3 (diseñada tras la ronda 1, fijada antes de esta) | **+0.40** | 0.65 | 4 % |
| agente congelado de la ronda 1 (Sonnet ×3) | +0.14 [+0.05, +0.23] | 0.64 | 13 % |
| random_up@0.5 / random_matched@0.1 (semillas 0-19) | +0.06 [−0.12, +0.29] / +0.04 [−0.10, +0.19] | | |
| oracle_view | +0.73 | | |

**Veredictos pre-registrados (§8.4):**
- **H1 NO se cumple.** Las políticas diseñadas por Claude (+0.24) superan a las reglas pre-registradas (+0.22, por poco) pero no a always_high (+0.32). El peor diseño saca +0.13. Lo mismo ocurre en el brazo sin literatura.
- **H2: sin evidencia de aporte de Valency.** La diferencia lit − nolit es 0.00. Los diseños lit sí declaran notas usadas en reglas, pero eso no cambia el resultado.
- **H3 se cumple.** high_gate@2/3 (+0.40) > always_high (+0.32). La regla post hoc de la ronda 1 se confirma en datos nuevos. Es el único resultado positivo de la ronda 2.
- **El agente de la ronda 1 no replica.** Con Sonnet saca +0.14, por debajo de la regla pre-registrada (+0.22) y de always_high. En la ronda 1 sacó +0.41.

**Por qué fallan los diseños (exploratorio, descrito después de ver el resultado):**
- Por espécimen, los diseños ganan a always_high en los folds Q980: lit +0.40/+0.49 y nolit +0.51/+0.35, frente a +0.33/+0.32.
- Pierden mucho en el fold AsCast: −0.18/−0.14 frente a +0.32. Ese fold es justo el que mejor parecía en la validación cruzada interna (0.78-0.82).
- Diseñados con los dos especímenes tratados térmicamente, aprendieron que las vistas SE son las más fiables (cierto en ellos) y van a se_low/se_high. En el espécimen bruto de colada eso falla: Helios −0.04 frente a +0.90 de always_high.
- La validación cruzada entre dos especímenes parecidos dio una confianza falsa. Es el mismo fenómeno de la ronda 1 (la confianza calibrada entre especímenes no transfiere), ahora en una política escrita por el LLM.

**Coste de la ronda 2:** 6.62 USD de diseño más 1.83 USD del agente Sonnet = **8.45 USD**. Está por debajo del tope de 30 USD.
**Aviso de las 15:00 del jueves:** no aplica; la ronda 2 está evaluada el miércoles a las ~18:15.

## 2026-12-16 ~18:30 · Documentos actualizados con la ronda 2
README (nueva sección "Round 2"), `docs/SUMMARY.md` (sección 4 y conclusiones) y `docs/VIDEO_SCRIPT.md` (bloque 1:25-1:50, ~2 min en total) reflejan el resultado tal cual: las reglas diseñadas por Claude no ganan a always_high, Valency no aporta, el agente de la ronda 1 no replica y high_gate@2/3 se confirma. **Falta:** revisar la longitud del resumen (objetivo de 1-2 páginas) y grabar el vídeo.

## 2026-12-16 ~18:50 · Resumen recortado y guion reordenado
- **`docs/SUMMARY.md`:** pasa de 1350 a ~1060 palabras, unas 2 páginas a 11 pt (estimado; no hay pandoc para comprobarlo en PDF).
  - Titular: "high_gate@2/3 is confirmed on new data; learned policies do not transfer across specimens".
  - Ronda 1 y ronda 2 en una sola tabla. high_gate aparece como post hoc en la ronda 1 y como fijada de antemano en la ronda 2.
  - El análisis por fold queda marcado como exploratorio.
- **`docs/VIDEO_SCRIPT.md` v3:** empieza por el titular, no por el agente. Orden: titular → tarea → por qué es difícil → ronda 1 → ronda 2 → cierre. 243 palabras de narración (~1:45 a 140 palabras/min, con margen para pausas). Las notas de producción piden rotular high_gate y el análisis por fold en pantalla.
