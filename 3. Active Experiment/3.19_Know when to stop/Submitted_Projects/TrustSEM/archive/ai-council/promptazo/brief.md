# CONSULTA AL CONSEJO: ¿está bien este promptazo?

Vamos a lanzar una RONDA DE PRUEBAS: cinco IAs que leen el proyecto, escriben código, lo miden con nuestro banco
interno e informan. Cada una recibe el reto oficial, el PROMPTAZO y las instrucciones de la ronda, y un ángulo:
gpt = acuerdo entre vista barata y cara; deepseek = estabilidad al perturbar la imagen; mimo = bordes e islas de carburo;
nvidia = forma y tamaño de los carburos predichos; gemini = ataque químico y aumento.

Tu tarea NO es proponer un método: es **juzgar el promptazo** con todos los datos de abajo. ¿Sirve para que la ronda
produzca algo útil? Di qué le falta, qué sobra, qué está mal o puede engañar, si los ángulos y los límites (5
ejecuciones, P5 con p <= 0,10) tienen sentido con 12 regiones, y los cambios concretos (texto a agregar o quitar).


---
# DOCUMENTO A JUZGAR: PROMPTAZO.md

# PROMPTAZO ronda 3: una señal de duda que funcione DENTRO de una misma muestra

## Reto
Imágenes SEM de fundición de alto cromo. Medir la fracción de área de carburos eutécticos, dar una confianza y decidir:
aceptar, pedir otra vista (BSE de alto dwell, 25x más cara; o SE) o abstenerse. Hay que reconocer los casos difíciles,
no descartar casi todo. El jurado valora comprensión del problema, significado físico y robustez (rúbrica no publicada).

## Datos y método actual (solo mediciones)
3 muestras, 4 regiones cada una (2 aumentos x 2 ataques químicos), recortes de 1024 px, máscaras aproximadas.
Vistas por región: bse_low, bse_high, se_low, se_high. En bse_low los carburos son de media más oscuros que la matriz,
pero el nivel de gris cambia mucho de una imagen a otra (no hay un umbral común). Modelo: random forest por píxel sobre 14 rasgos multiescala
normalizados por rango dentro de la imagen; fracción = píxeles con p > 0,5. Validación interna: entrenar con 1 muestra,
probar en otra (6 grupos de 4 regiones).
- Error medio: bse_low 13,96 pp; bse_high 13,20 pp.
- IoU: dentro de la muestra 0,69; entre muestras 0,59.
- Con el mejor corte por imagen usando la máscara (inalcanzable): 6,0 pp.
- Riesgo = media de 4p(1-p). Spearman riesgo-error dentro de cada grupo (bse_high): 0,0 0,0 0,0 0,4 1,0 0,8.
- Abstenerse al 50 % por ese riesgo (bse_high): 8,16 pp vs 13,20 al azar; permutando el riesgo dentro de cada muestra: 9,20 (p=0,25).
- Con bse_low: 12,37 vs 13,96 al azar (p=0,23).

## Ya probado para medir mejor o pedir otra vista (validación interna, error en pp; no lo repitas tal cual)
Controles: media de entrenamiento 15,36 · siempre vista baja (Otsu) 15,67 · siempre alta 14,41. Base actual: 13,96.
- Umbrales (Otsu y ajustado): no superan a la media. Con vistas SE: 23-31.
- Regresión desde el histograma: 15,29 en su mejor variante.
- Base + más imágenes de otros microscopios y voltajes: 15,01; solo del mismo microscopio: 14,53.
- Base + SE y BSE como rasgos: 14,81. Base + corrección de proporción (EM): 17,46. Base mezclada 50/50 con la media: 14,66.
- Base con corte de probabilidad fijo aprendido: 22,14.
- Agrupar píxeles sin etiquetas (GMM por imagen, el bosque solo elige el grupo): 12,01 (semillas 12,02-12,22);
  por muestra 19,4 / 10,4 / 6,2 y casi no sigue las regiones dentro de cada muestra.
- Pedir la vista cara según la ambigüedad del bosque: 13,44 con 16x el coste; al azar con el mismo coste: 13,51 +- 0,21.
- Pedir la vista cara según la estabilidad del umbral: no superó al azar.

## Ya probado como señal de duda, sin éxito
Estabilidad del umbral, desacuerdo entre umbrales, ruido, contraste, regresión ridge del error, ambigüedad del bosque.

## Restricciones
Menos de 1 día. CPU, numpy/scipy/scikit-learn. Sin usar máscaras de la muestra de prueba. La prueba externa ya se vio
y no sirve para decidir. Pocas señales: cuantas más se prueban con 12 regiones, más fácil es acertar por azar.

## Pregunta
Propón como máximo DOS señales nuevas, calculables sin máscara, que puedan distinguir qué imagen concreta está mal medida
dentro de una misma muestra. Para cada una: cómo se calcula, por qué tiene sentido físico, y qué resultado la refutaría.
Di también si crees que con estos datos no se puede.

---
# DOCUMENTO A JUZGAR: RONDA-PRUEBAS.md

# Ronda de pruebas con el promptazo: cómo trabajar

Adjuntos: `RETO-3.19.md` (reto oficial completo), `PROMPTAZO.md` (datos, lo ya probado y la pregunta) y este archivo.
Tu nombre y tu ángulo van en el mensaje. Aquí no solo opinas: **lee, escribe tu código, ejecútalo e informa**.

## Pasos
1. Lee `trabajo-3.19/candidatos/claude_code_r2.py` (método base) y `trabajo-3.19/candidatos/PLANTILLA.py` (interfaz).
2. Antes de ejecutar, escribe en `borradores/r3_<nombre>/NOTAS.md`: la señal, por qué tiene sentido físico y qué
   resultado la refutaría. Máximo DOS señales, partiendo de tu ángulo.
3. Escribe `borradores/r3_<nombre>/candidato.py`: la base, cambiando lo que `decidir` devuelve en `risk`.
4. Ejecuta. El banco imprime P2 (abstenerse frente a azar) y P5 (¿distingue imágenes dentro de una muestra?).
   Sirve solo si P5 tiene p <= 0,10. **Máximo 5 ejecuciones**; di cuántas hiciste.
5. Completa `NOTAS.md` (máximo 25 líneas): resultado, en qué muestra o región falla y por qué crees, verificado /
   inferido / desconocido. Decir "no funcionó" es un resultado válido.

## Reglas
- Escribe solo en `borradores/r3_<nombre>/`. No leas `RESULTADOS-EXTERNOS.md` ni carpetas `externo*`: ya no deciden nada.
- Nada se ajusta con la muestra de prueba.
- Comandos permitidos (otro cualquiera se rechaza y tu sesión termina; no encadenes):
```
mkdir -p borradores/r3_<nombre>
PYTHONDONTWRITEBYTECODE=1 .venvs/sem319/bin/python trabajo-3.19/harness.py borradores/r3_<nombre>/candidato.py --interno --salida borradores/r3_<nombre>
```
Para leer archivos usa la herramienta de lectura. Otra vista se pide con `replay.request("bse_high")`, entrenándola en `fit`.

---
# DATOS DEL PROYECTO (contexto)

# Árbol común: lo que ya se recorrió (banco interno, menor es mejor; controles: media 15,36 · siempre alta 14,41)
Lo mantiene el coordinador. Se puede volver a cualquier nodo, pero con un cambio DISTINTO.

```
raíz: medir la fracción de carburo y saber cuándo no fiarse
├── A. medir mejor
│   ├── A1 umbrales (Otsu y ajustado) .................. cerrada: no supera a la media
│   ├── A2 random forest por píxel, rasgos por rango ... VIVA: 13,96 (mejor base; IoU dentro 0,69, entre muestras 0,59)
│   │   ├── A2.1 más datos de otros microscopios ....... 15,01 y 14,53: empeora
│   │   ├── A2.2 SE + BSE como rasgos .................. 14,81
│   │   ├── A2.3 corregir la proporción (EM) ........... 17,46
│   │   ├── A2.4 mezclar con la media .................. 14,66
│   │   ├── A2.5 vista cara ............................ 13,20 (25x)
│   │   └── A2.6 corte de probabilidad fijo aprendido .. 22,14 (el mejor corte depende de la muestra; techo 6,0)
│   ├── A3 agrupar píxeles sin etiquetas (GMM) ......... 12,01, frágil: casi no sigue las regiones dentro de cada muestra
│   └── A4 regresión desde el histograma ............... 15,29 en su mejor variante
├── B. saber cuándo dudar
│   ├── B1 estabilidad / desacuerdo de umbrales, ruido, contraste, ridge ... cerrada: no ordena el error
│   └── B2 ambigüedad del bosque ....................... con vista cara P2 pasa, P5 no (p 0,25): reconoce la muestra
└── C. cuándo pedir otra vista
    ├── C1 puerta por ambigüedad ....................... 13,44 frente a 13,51 al azar: no
    ├── C2 puerta por estabilidad ...................... no supera al azar
    └── C3 SE como señal de desacuerdo con umbrales .... no (SE sola: 23-31 pp)
```

Sin explorar (ejemplos, no obligatorios): señal de borde entre fases (ancho de la zona dudosa, islas pequeñas);
acuerdo entre vista barata y cara con el mismo modelo; estabilidad ante perturbar la imagen; forma de los carburos
predichos (tamaño, alargamiento) frente a la de entrenamiento; tratar Nital y Vilella por separado; error de falsos
positivos frente a falsos negativos en las muestras de entrenamiento.
# Preregistro: ¿sirve el riesgo de B para saber cuándo parar? (16 dic ~14:00, ANTES de calcular)

Datos: solo las filas del banco **interno** ya generadas (B `bse_low`, la corrida que da 13,96; y B `bse_high`, 13,20).
No se entrena nada ni se usa el externo para decidir. Riesgo = ambigüedad del bosque, tal como está.

Ya visto antes (no es a ciegas): en el interno, como puerta para comprar la vista cara, Spearman +0,30 y 13,24 vs 13,52
al azar (no se adoptó). En el externo, a posteriori, Spearman riesgo-error 0,64 sobre 12 regiones.

## Pruebas
Un "grupo" es (muestra de entrenamiento, muestra de prueba): 6 grupos de 4 regiones.
- **P1, por región:** Spearman(riesgo, error) dentro de cada grupo. Pasa si la media es >= 0,4 y es positiva en >= 4 de 6.
- **P2, abstenerse:** en cada muestra de entrenamiento (8 regiones de prueba), aceptar las de menor riesgo con cobertura 50 %
  (y 75 % como información). Comparar con aceptar al azar la misma cantidad (20000 sorteos). Pasa si el error de las
  aceptadas es >= 2 pp menor que el azar medio y p <= 0,10.
- **P3, por muestra:** en cada entrenamiento, ¿la muestra de prueba con más riesgo medio es la de más error medio?
- **P4, pedir otra vista:** Spearman(riesgo, error_baja - error_alta) dentro de cada grupo. Pasa como P1.

## Regla de decisión
- Se adopta "abstenerse por riesgo" solo si **P2 pasa**.
- Si P2 pasa pero P1 no: el riesgo distingue **muestras**, no regiones, y así se dirá.
- Si P2 falla: no se cambia la política; se anota y el siguiente paso es otra señal de riesgo.
- n efectivo = 3 muestras. Nada de esto se puede confirmar en datos nuevos: es exploratorio.

## Añadido tras P1-P4 (escrito antes de mirar estas dos cosas)
P2 pasó solo con `bse_high`. Se comprueba (a) qué muestras quedan aceptadas, y (b) UNA vez, descriptivo, sobre las filas
externas ya guardadas: la misma regla sin cambios (B `bse_high`, aceptar el 50 % y el 75 % de menor riesgo entre las 12).
(b) no confirma nada: el externo ya se había visto y no se ajusta nada con él.

## Resultados (16 dic ~14:15). Reproducir: `python trabajo-3.19/diagnostico_riesgo.py`
- `bse_low`: P1 media +0,03 (3/6); P2 50 % 12,37 vs azar 13,96 (p=0,23). **No pasa.**
- `bse_high`: P1 media +0,37 (3/6), no pasa; **P2 pasa**: 50 % 8,16 vs 13,20 (p=0,002), 75 % 10,18 (p=0,006); P3 3/3.
- P4 media +0,10: el riesgo barato no dice cuándo conviene pedir la cara.
- (a) En 2 de 3 entrenamientos acepta solo Q980_0h: distingue sobre todo **muestras** (la fácil), no regiones.
- (b) Externo, descriptivo: aceptar 6/12 -> 5,67 pp (constante en esas mismas regiones: 9,45); 9/12 -> 10,33; todas 11,13.
  Acepta 4 de Q980_0h y 2 de AsCast. Solo 3/6 dentro de 5 pp.
- Reservas: el p supone regiones independientes y no lo son (optimista); se probaron dos vistas; una sola semilla;
  cuesta la vista cara (25x); n efectivo = 3.

## Semillas (criterio escrito antes de ver los resultados)
B `bse_high` interno con SEED=1, 2 y 3. La señal **se mantiene** solo si P2 al 50 % pasa (>= 2 pp y p <= 0,10) en las tres.
Son repeticiones de robustez, no selección de candidato (se suman a las corridas ya declaradas de claude_code_r2).

## P5, propuesta por MiMo (escrita antes de correrla): ¿detecta mediciones malas o solo la muestra?
Igual que P2 al 50 %, pero la referencia al azar permuta el riesgo SOLO entre las 4 regiones de la misma muestra de prueba.
Pasa (hay señal dentro de la muestra) si p <= 0,10. Si no pasa: el efecto de P2 es identificar la muestra fácil.

**P5 resultado:** `bse_high` aceptadas 8,16 vs permutado dentro de la muestra 9,20 (p=0,25) -> **no pasa**. De la mejora de
13,2 a 8,2, unos 4 pp vienen de elegir la muestra fácil y 1 pp (no distinguible del azar) de elegir regiones.

**Semillas 1-3 (`bse_high`):** P2 al 50 % pasa en las tres (8,29 / 8,12 / 8,13 vs azar 13,45 / 13,12 / 13,18; p <= 0,002):
la señal **se mantiene**. P5 no pasa en ninguna (p = 0,16 / 0,25 / 0,27): sigue siendo identificación de la muestra fácil.

## Prueba externa (ejecutada una vez, ya vista: NO decide nada y no debe entrar en el promptazo)
B vista barata 11,82 · B vista cara 11,13 · agrupar sin etiquetas 12,01 · constante 14,26. No es independiente: el
desarrollo ya había usado las 3 muestras. B casi no sigue la verdad región por región (Pearson -0,31).

---
# RETO OFICIAL

# RETO 3.19 "Know when to stop" (Microscopy Hackathon 3): descripción oficial completa

Todo lo que hagas es para ESTE reto. Entrega: 17 dic 2026, 23:59 EST. Se entrega un video de ~2 min, un resumen de 1-2
páginas y el código público con README. Jurado (rúbrica no publicada): comprensión del problema, significado físico y
robustez de la solución.

Abajo va el texto oficial, sin cambios (DL4EM/michack3-reliable-sem, commit 9521d94, licencia MIT). Es contexto:
sus comandos de instalación NO se ejecutan aquí.

---
*Archivo oficial: README.md*

# Know when to stop

**Can an SEM workflow tell when a microstructure measurement is reliable—and when another image would help?**

A challenge for [Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/). Measure the **eutectic-carbide area fraction** in high-chromium cast iron, then decide whether to accept the measurement, request another recorded view, or abstain.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/DL4EM/michack3-reliable-sem/blob/main/notebooks/01_getting_started.ipynb) **or [run locally](#run-locally)**

## The scientific problem

High-chromium cast iron contains hard carbides within a metallic matrix. Carbide amount and morphology, together with the matrix, influence its response to abrasive wear; measuring these features is part of understanding the material. See, for example, [this study of carbide fraction and wear](https://doi.org/10.1016/j.wear.2022.204312). Here the measurement is deliberately specific: **what fraction of the imaged area is occupied by eutectic carbides?** A segmentation turns that question into a number by counting carbide pixels. The challenge concerns this two-dimensional measurement, rather than predicting wear resistance or inferring a bulk volume fraction from a single crop.

That apparently simple measurement depends on how the image was acquired. Secondary-electron (**SE**) and backscattered-electron (**BSE**) images provide different contrast, while dwell time changes how long the beam samples each pixel. A low-dwell image may already contain enough information to estimate area fraction, or it may make a phase boundary difficult to distinguish. A high-dwell image can help, but clearer appearance does not guarantee a more accurate segmentation. Changes in specimen state and etching also affect the image. A threshold or learned model that works on one specimen can therefore give a plausible-looking, systematically wrong result on another.

The first question is whether a method can recognise such errors from the image it has actually seen. Its confidence should reflect uncertainty in the **carbide fraction**, which is not necessarily the same as uncertainty in every boundary pixel. Small boundary errors can cancel in the fraction, while a consistent bias over a large region can seriously distort it. This makes transfer across specimens central: a confidence score learned on familiar images is useful only if it still identifies unreliable measurements on a held-out specimen. The starter evaluates this by keeping every view and crop of a specimen together.

The [public HCCI dataset](https://doi.org/10.5281/zenodo.21931379) makes a second question accessible: **when would another observation help?** It contains registered images of the same regions under different conditions, so the underlying region stays fixed as the observation changes. A method starts with low-dwell BSE and may request high-dwell BSE, low-dwell SE, or high-dwell SE. It can then revise its estimate, accept the measurement, or abstain. This recorded-observation replay lets teams investigate acquisition decisions without access to a microscope. Each requested view carries a dwell-based cost; the experiment compares information gained against that cost.

Teams can explore whether detector agreement exposes unreliable measurements, whether an uncertainty estimate predicts which regions benefit from high dwell, or whether complementary SE contrast resolves errors that more BSE signal does not. Better segmentation may also make the first image sufficient more often. These are open questions in this subset: the [starter quality gate](docs/baseline-results.md) does not outperform random upgrades, although some individual regions improve with high dwell. A useful result should explain which measurements became more reliable, where additional observations helped, and where the method still needed to abstain.

## What to build

Build a method that returns a carbide-area fraction, a confidence or reliability estimate, and a decision to **accept, request another view, or abstain**. A segmentation is a useful explanation of the measurement; a direct fraction predictor is also possible. You can focus on better measurement and confidence first, then use the replay interface to add acquisition decisions.

The starter provides fitted-threshold and Otsu segmentation, observation replay, and five controls: training mean, always low, always high, equal-budget random upgrades and a learned quality gate. Compare your method across the three specimen-held-out folds. Report fraction error in percentage points against acquisition cost and **accepted coverage**—the fraction of regions for which your method accepts a measurement. Include examples of helpful extra views and confident errors, so the tradeoff is understandable beyond a single score.

The reference masks are approximate annotations, and only three specimens are available. The cost uses dwell time and crop size; it is a comparison within replay, not a measurement of instrument time or electron dose. Keep these limits visible when interpreting results. The [evaluation protocol](docs/evaluation.md) defines the splits, costs and scoring, and the [data guide](data/README.md) describes the annotations.

Your deliverable is a runnable method, an error–cost–coverage plot and a short explanation of the findings. The starter writes `roi_results.csv`, `summary.json` and notebook plots. See the [challenge](docs/challenge.md) and [three-day plan](docs/plan.md) for further guidance.

## Start here

Both routes use the same notebook. The baseline runs on CPU; no laptop GPU is needed.

### Google Colab

Click **Open in Colab** above, choose **File → Save a copy in Drive**, then **Runtime → Run all**. Setup and dependencies are automatic. The first run uses a small synthetic dataset and produces measurements, plots and a results ZIP.

For the experimental data, set `USE_PUBLIC_DATA = True` and rerun from that cell. The notebook downloads the **48-image subset (~290 MiB)** and prepares it automatically. Allow at least 1 GB of runtime disk space.

For a neural-network extension, select **Runtime → Change runtime type → GPU** and rerun setup. GPU availability varies; the supplied NumPy/SciPy baseline stays on CPU. Save the notebook and export results before the session ends. See [the Colab guide](docs/colab.md).

### Run locally

Use Python 3.10 or newer:

```bash
git clone https://github.com/DL4EM/michack3-reliable-sem.git
cd michack3-reliable-sem
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab notebooks/01_getting_started.ipynb
```

On Windows PowerShell, use `py -m venv .venv` and `.venv\Scripts\Activate.ps1` for the environment steps. Run the notebook cells in order.

For the command-line demo, run from the activated environment in the repository root:

```bash
python scripts/make_demo.py
python scripts/run_baseline.py --data data/demo --output results/demo --abstain
```

## Public data

The [HCCI dataset](https://doi.org/10.5281/zenodo.21931379) provides matched SEM views of the same regions. This starter selects **12 regions × SE/BSE × low/high dwell**, from three specimens imaged with a Helios NanoLab at 10 kV. The downloader checks alignment and shared reference masks, then applies the same central 1024 × 1024 crop to every view and label.

To download and run from the terminal:

```bash
python scripts/download_data.py
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu
```

The downloader retrieves selected members of the 4.3 GB source archive using HTTP Range. It stops if the server refuses partial retrieval. For an existing archive, use `python scripts/download_data.py --archive '/path/to/HCCI Dataset .zip'`. See [the data guide](data/README.md) for integrity checks, preprocessing and full-frame options.

## Data and code rights

Starter code: [MIT](LICENSE). Dataset: **CC BY 4.0**, © its original creators. Cite Bachmann, Stiefel, Müller and Mücklich, *A Systematically Designed Open-Access SEM Dataset and Robustness Benchmark for Machine Learning-Based Microstructure Segmentation: A High-Chromium Cast Iron Case Study*, Zenodo v1, DOI [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379). Dataset rights are separate from the code license.

---
*Archivo oficial: docs/challenge.md*

# Challenge: Know when to stop

**Scientific question.** Can a microscopy workflow measure eutectic-carbide area fraction reliably, identify when a cheap view is inadequate, and improve its decision using an additional recorded observation?

**Input.** An initially available short-dwell BSE image of one region. Through the replay API, a method may request a high-dwell BSE or complementary SE image. Public training data include annotations; labels of the held-out specimen are for evaluation only.

**Output.** A fraction in [0,1], optionally a segmentation, a confidence/reliability score, and a decision to accept, acquire or abstain. Store the complete acquisition sequence and cumulative proxy cost.

**Success.** A demonstrably useful error–cost–coverage tradeoff compared with training mean, always-low, always-high and equal-budget random-upgrade controls. Report area-fraction MAE in percentage points, segmentation IoU when available, accepted coverage, wrong stops, and per-specimen performance. A method should recognize difficult cases, not merely discard nearly everything.

**Starter scope.** Three specimen-held-out folds, a common 1024-pixel crop, and two BSE observations. Extension ideas: detector fusion; calibration using training specimens; image quality versus predictive uncertainty; generalization to new specimen states; error decomposition into phase-boundary and bulk mistakes. Keep all tuning within the training specimens. Expanding to other microscopes/voltages is an extension requiring a new split/manifest.

**Baseline results.** The starter quality gate does not beat random upgrades. Improving segmentation and confidence across specimens is the first challenge; use the recorded views to investigate whether a better method can choose useful additional images. See the [baseline comparison](baseline-results.md).

**Limits.** Public labels are approximate microstructure references, not perfect physical truth. There are only three specimens. Replay omits microscope overhead, registration costs, simultaneous-detector behavior, drift and specimen damage. Its cost is a numeric dwell-based proxy on the registered crop, never a measured electron dose or real acquisition time.

---
*Archivo oficial: docs/evaluation.md*

# Evaluation protocol

1. Fix preprocessing, the error tolerance (starter: 5 percentage points), upgrade budget, random seeds and hyperparameters before inspecting outer-test outcomes.
2. Hold out one specimen (all four ROIs and every acquisition) and train on the other two. Repeat for all three specimens. Never use held-out masks to tune thresholds, polarities, normalization, gates or acceptance thresholds.
3. The starter predictor normalizes each image by its own 1st/99th percentiles. This image-only preprocessing is available at inference. Its threshold and bright/dark polarity are fitted per view using equally weighted training-ROI IoU. Otsu mode still fits polarity only on training data.
4. Gate training cross-fits predictions between the two training specimens, then fits a regularized linear error score from threshold sensitivity, high-frequency residual variation and normalized contrast. These features use only a currently acquired image. The score is a small-data heuristic, not a calibrated uncertainty interval.
5. The baseline acquires low BSE for each held-out ROI, ranks their image-only risk, then acquires high BSE for a predetermined number of ROIs. This is a **batch allocation policy**: all low views are available before high-view allocation. Do not describe it as a demonstrated per-frame stopping controller. A sequential policy using only current/past observations is a welcome extension.
6. An upgraded ROI pays for **both low and high**. The proxy is `sum(dwell_seconds * 1e6 * registered_crop_pixel_count)` across distinct requested views. Re-reading a cached view is free. Metadata retains 0.3/0.5 µs low dwell and 10 µs high dwell. This is not the acquisition's native raster size or calibrated physical time/dose.
7. Random upgrades use an exactly equal incremental budget. For the standard equal-sized crop this is a uniformly random subset with the same number of upgrades. With full frames, possible subsets are enumerated (only four held-out ROIs), and a subset with identical total extra cost is chosen. Few equal-cost alternatives may exist; report this limitation and prefer the standard crop for budget comparisons.
8. Evaluate after decisions. Fraction MAE is `100 * abs(predicted_fraction - reference_fraction)` in percentage points; segmentation uses binary IoU. The training-mean control has no meaningful segmentation IoU (`null`). Aggregate ROI metrics inside each specimen and macro-average across specimens. Keep per-specimen outcomes visible.
9. Report accepted coverage and both wrong-stop denominators. For optional abstention the starter uses predicted low-view risk, even after high acquisition; this is deliberately conservative and may abstain after spending its budget. No accepted predictions means undefined conditional error (`null`). Mean conditional errors skip empty specimen folds; inspect per-specimen coverage to avoid concealing them.
10. Repeat the random comparator with several fixed seeds (e.g. 0–19). Report its distribution alongside the deterministic quality gate, not a cherry-picked seed. Evaluate all methods at several declared budgets to show the tradeoff; no single scalar leaderboard is required.

`Replay` stores no labels and returns only the requested view. Keep test labels and test-set diagnostics out of acquisition decisions and method tuning.

---
*Archivo oficial: docs/plan.md*

# Three-day working plan

**Day 1.** Run the notebook and inspect all four views of a region. Establish specimen-held-out controls. Choose one scientific hypothesis: segmentation robustness, reliable acceptance, detector complementarity or acquisition policy.

**Day 2.** Implement the method using only training specimens. Add diagnostics for failures. Compare with random upgrades under the same budget and test whether apparent improvement merely comes from lower accepted coverage.

**Day 3.** Evaluate your final method across all three folds, and prepare a concise error–cost–coverage plot with examples of useful upgrades and confidently wrong stops. Explain what the evidence does and does not establish.

**Suggested division of work.** One person handles data/registration checks, one prediction, one reliability/policy, and one evaluation/visualization; combine roles for smaller teams. A GPU is optional. Strong results can come from careful measurement and honest evaluation of simple methods.

---
*Archivo oficial: docs/baseline-results.md*

# Baseline results

These results use the public HCCI subset: 12 regions from three specimens, with common 1024 × 1024 crops. They give you a reference for improving segmentation, reliability estimates and acquisition policies.

## Reproduce the comparison

```bash
python scripts/download_data.py
python scripts/run_baseline.py --data data/processed --output results/public --abstain
python scripts/run_baseline.py --data data/processed --output results/public_otsu --method otsu --abstain
```

Defaults are a 0.5 upgrade fraction, 5 percentage-point error tolerance and random seed 17. Results average regions within each specimen, then average the three held-out specimens. All entries below have full accepted coverage.

| Policy | Fitted-threshold fraction MAE (pp) | Otsu fraction MAE (pp) |
|---|---:|---:|
| Training mean | 14.26 | 14.26 |
| Always low | 20.06 | 15.67 |
| Always high (low plus high charged) | 20.97 | 14.41 |
| Random upgrade, seed 17 | 19.48 | 14.43 |
| Quality gate | 22.35 | 15.09 |

The quality gate does not beat random upgrades, and the training mean beats all image-based controls here. Better segmentation and confidence estimates are useful starting points. Compare random upgrades across several seeds when reporting your own results.

With fitted thresholds, three low-dwell measurements meet the tolerance, and two failed low-dwell measurements become acceptable with high dwell. An extra image helps some regions but does not consistently reduce error.

## Abstention

With optional abstention, fitted mode accepts 1/12 regions, with conditional MAE 50.90 pp; Otsu mode accepts 4/12, with conditional MAE 35.33 pp. The starter risk score fails to identify reliable predictions across specimens. Report accepted coverage alongside conditional error so that rejecting most cases cannot conceal poor performance.

See [evaluation](evaluation.md) for specimen splits, scoring and acquisition costs, and [the data guide](../data/README.md) for annotation limits.

---
*Archivo oficial: data/README.md*

# Public data and reproducibility

Source: [HCCI SEM dataset v1, Zenodo 21931379](https://doi.org/10.5281/zenodo.21931379), published 14 August 2026. Authors: Björn-Ivo Bachmann, Marie Stiefel, Martin Müller and Frank Thomas Mücklich. Licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve attribution and identify our selected subset and crop as changes when sharing derived data.

`source.json` pins the record, original archive name, exact size and published MD5. `selection.csv` explicitly lists the 48 public file IDs with region, specimen, detector and numeric dwell. Metadata is rechecked against the source workbook during preparation. The source description refers to 777 images; the available archive has 774 image/mask pairs. This selected subset has 48 complete pairs.

## Selection and labels

- Microscope: Helios NanoLab; accelerating voltage 10,000 V; SE and BSE detectors.
- Three sample states/specimens: AsCast, Q980_0h_WC, Q980_9h_AC.
- Four ROIs per specimen: Overview/Detail × Nital/Vilella etching.
- Four acquisitions per ROI: SE/BSE × low/high dwell.
- **Low dwell is 0.3 or 0.5 microseconds**, depending on acquisition; high is 10 microseconds. Never replace all low values with one constant.
- Target: `EutecticCarbides_all`, magenta RGB `(255, 0, 255)` in `Classes.txt`.

The original seven-class RGB mask is checked against the known palette; unexpected colors cause an error. It becomes one binary carbide mask. All four source masks must be identical, and every source image must have the same frame shape as the mask. Only then is the exact same central crop applied to every view and label. The default 1024-pixel crop defines a crop-level area fraction. `--crop 0` retains full frames. Images retain their uint8 grayscale values; model normalization is per image.

## Output layout

```text
raw/
  Classes.txt
  Metadata_All_Samples.xlsx
  Images/<public_file_id>.png
  Masks/<public_file_id>_Mask.png
  checksums.json
processed/
  index.json                  ROI/specimen, crop, source IDs, numeric dwell
  images/<roi>__<view>.npy      four arrays per ROI
  labels/<roi>.npy             one common binary reference per ROI
```

All these directories are gitignored. `checksums.json` records SHA256 of the retrieved members and ZIP CRC32. ZIP CRC checks catch transfer corruption; they are not an independently published cryptographic digest. For an original local ZIP, the entire archive must match its published MD5 before members are read. HTTPS and the pinned record/size identify the partial-download source.

An interrupted member download can be restarted by running the same command; current implementation refetches the selected files. After successful fetching, `--prepare-only` reruns metadata checks and preprocessing without network access. The selected raw files may still take hundreds of MB; allow at least 1 GB of free disk space. The full ZIP option needs >4.3 GB plus extracted/processed data.

## Scientific limits

There are **12 annotations across only three specimens**, not 48 independent labeled specimens. Labels were created using WEKA segmentation and expert correction, with SE and BSE contrast; this can favor a detector. Detail/Overview spatial nesting is not established, so all regions of a specimen remain in the same fold. Registered-frame pixel calibration is unspecified; fractions are valid but physical dimensions and electron-dose calculations are not supported here. The order/simultaneity of paired detector captures is unknown; replay treats every requested image as a separate charged observation.
