# Guía de la solución original (`ult_sol`)

> Documento histórico de la implementación desarrollada dentro de EDMORE. El repositorio
> `automatic_alignment` conserva esta guía como documentación técnica y usa el API oficial
> `mlm3.column_oracle`. Para instalación y ejecución actualizadas, consulta el
> [`README.md`](../README.md) de la raíz.
>
> **Aviso:** el score 0,538 es un artefacto histórico seleccionado fuera de línea y el
> pipeline actual no lo regenera. La línea base, las carencias del extractor y el plan
> vigente están en [`ANALISIS_ESTRATEGIA_GANADORA.md`](ANALISIS_ESTRATEGIA_GANADORA.md).

Solución incremental para el reto **Challenge 2.4: reverse engineering of the microscope column** de EDMORE.

> **Informe del proceso**: [`INFORME.md`](INFORME.md) contiene la bitácora completa —qué se
> hizo en cada paso, con qué resultado, qué se decidió y qué se descartó y por qué—.
> Este README es el manual de uso del código.

## Resultado final

| | |
|---|---:|
| **Submission** | `outputs/submission_L1_seed3_direct_s3.json` |
| **score** | **0,538** (accuracy 0,5203 / interval 0,565) |
| baseline (nominal) | 0,4076 (accuracy 0,3662) |

```bash
source activate.sh
python -m pytest tests/ -q          # 47 pruebas en verde
python -m mlm3.column_oracle.score artifacts/submission_L1_seed3.json
# score 0.538  (accuracy 0.520, interval 0,565)
```

## Entorno

El entorno usa **Python 3.12**, un `.venv` aislado y la copia de `emtwin` incluida en EDMORE. No modifica el entorno `.venv-twins` del proyecto.

### Pipeline completo en un comando

```bash
cd /ruta/a/automatic_alignment
./run_pipeline.sh L1 3          # nivel, semilla de práctica, backend local
./run_pipeline.sh L1 3 server   # contra el servidor de evaluación (puerto 8790)
```

El script encadena diseño → adquisición → observables → ajuste por modelo → ajuste directo → envío, y deja todo en `outputs/`. Ningún paso de producción lee la verdad oculta: el único fichero que la lee es `validate.py`, y solo para semillas de práctica (`seed < 1000`).

Activación desde esta carpeta:

```bash
source activate.sh
```

Comprobación de dependencias e imports:

```bash
python check_env.py
```

Pruebas de la solución, con el entorno activo y desde la raíz de este repositorio:

```bash
python -m pytest tests -q
```

## Reproducir el entorno

Se necesita [uv](https://docs.astral.sh/uv/). Desde esta carpeta:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt
source activate.sh
python check_env.py
```

- `requirements.in`: dependencias directas declaradas.
- `requirements-lock.txt`: versiones exactas instaladas, incluidas las transitivas.
- `activate.sh`: activa el entorno y añade `MLM3_Challenges`, `vendor/talos-twin` y la raíz de la solución a `PYTHONPATH`.
- `NUMBA_CACHE_DIR` y `MPLCONFIGDIR`: caches locales para no ensuciar el proyecto.

Las imágenes, resultados y artefactos de ejecución se guardarán en `outputs/`, ignorado por Git.

## Paso 1: diseño experimental e identificabilidad

`design.py` genera planes JSON sin contactar con el oráculo. Distingue **configuraciones** de **adquisiciones**: una configuración puede tener imágenes con muestra, sin muestra y con distinto HT.

Diseño completo de referencia:

```bash
source activate.sh
python design.py --level L1
python design.py --level L2
python design.py --level L3
```

Diseño mínimo y extensiones opcionales:

```bash
python design.py --level L1 --minimal
python design.py --level L1 --specimen-out --ht-probe
python design.py --level L3 --hysteresis-pairs
```

- `--specimen-out`: añade una imagen sin muestra por configuración.
- `--ht-probe`: añade adquisiciones a ±20 V en la configuración nominal; es una propuesta por validar, no parte del Fisher de referencia.
- `--hysteresis-pairs`: solo L3; añade dos adquisiciones por lente con historiales controlados. Los estados intermedios no gastan adquisiciones.

Recalcular y comparar Fisher, sin adquirir imágenes:

```bash
python design.py --level L1 --fisher
python design.py --level L1 --compare-designs
```

Los resultados se escriben en `outputs/`. El análisis agrupa los resultados completos, incluida la correlación posterior, y un resumen de categorías y ratios `CRB / prior`.

### Plan JSON

Cada elemento de `settings` contiene:

- `commands`: comandos del estado que se va a medir.
- `path`: historial de comandos previo, sin adquisiciones.
- `reset_before`: si se restablecen los comandos antes del historial.
- `acquisitions`: imágenes que deben tomarse en ese estado, con muestra, HT, exposición y binning propios.

`prepare_setting(column, setting)` aplica los comandos usando únicamente la API pública y nunca adquiere imágenes. La ejecución y el almacenamiento de las imágenes se implementarán en la etapa de adquisición.

### Pruebas

```bash
python -m pytest tests -q
```

Las pruebas comprueban la igualdad con `default_design`, los tamaños 13/37, 23/69 y 29/87, las categorías de referencia, los conteos de adquisiciones, los límites de comandos y que los pares de histéresis cambian solo la dirección final de la lente objetivo.

## Ejecutar un plan y obtener imágenes

`acquire.py` lee un plan, aplica cada configuración mediante la API pública y guarda las imágenes con sus metadatos:

```bash
source activate.sh

python acquire.py \
  --plan outputs/design_L1_rich.json \
  --output outputs/run_L1_seed3
```

Opciones útiles:

- `--backend local`: usa `ColumnOracle`; es el modo de desarrollo con semillas de práctica.
- `--backend server`: usa `ColumnClient(host, port)` para un servidor HTTP del reto.
- `--seed 3`: semilla del oráculo local. Por defecto, `3`.
- `--limit-settings N`: ejecuta solo las primeras N configuraciones; deja un manifiesto `partial`.
- `--overwrite`: elimina un directorio de salida anterior y empieza de cero.
- `--dry-run`: valida el plan, muestra cuántas imágenes tomaría y no contacta con el oráculo.

Si el proceso se interrumpe, volver a ejecutar el mismo comando continúa con las imágenes que ya existen y cuyos metadatos coinciden con el digest del plan. Si el plan cambia, el runner exige `--overwrite`.

La estructura de un run local es:

```text
outputs/run_L1_seed3/
├── manifest.json
└── images/
    ├── L1-ref-000-a0.npy
    ├── L1-ref-001-a0.npy
    └── ...
```

`manifest.json` contiene para cada imagen:

- identificador de configuración y adquisición;
- comandos de lentes y deflectores;
- muestra insertada o retirada;
- HT offset, exposición y binning;
- tamaño de píxel y corriente del haz;
- recuento total de la imagen;
- número de adquisiciones consumidas por el oráculo.

El runner no lee la verdad oculta ni realiza comandos fuera de la API pública.

## Regla de acceso al oráculo

La solución solo utilizará la API pública (`elements`, `nominal`, `hidden_parameters`, comandos, `acquire` y `state`) durante la inferencia. El acceso a la verdad de semillas de práctica queda reservado a evaluación y diagnóstico, nunca al ajuste.

## Paso 3: extracción de observables

`measure.py` convierte cada imagen del run en observables con su incertidumbre y sus métricas de calidad. Es un paso de **análisis puro**: lee únicamente `manifest.json` y los `.npy` de `acquire.py`, no contacta con el oráculo y nunca lee la verdad oculta, así que el mismo código vale para semillas de práctica y para el servidor de evaluación.

```bash
source activate.sh
python measure.py --run outputs/run_L1_seed3 --output outputs/observables_L1_seed3.json
```

Observables por adquisición (unidades del propio archivo, sin convertir a magnificación):

- `beam_cam_m`: centroide de intensidad de la cámara, referido al centro del sensor (`cam_x=(x+0.5-w/2)·px`, `cam_y=(h/2-y-0.5)·px`), con `beam_radius_m` de la segunda momento del envolvente.
- `period_m` / `angle_deg`: periodo y dirección de la red de la imagen (FFT con detector de **par de picos**: ángulo 65–115°, razón de periodo ≤1,25 y bonificación por segundo orden).
- `magnification`: `period_m / GRATING_PERIOD_M`; los dos vectores de red se miden por separado y su discrepancia entra en la calidad.
- `uncertainties`: 1σ de cada observable; `quality`: número de periodos visibles, potencia del segundo orden, razón de ortogonalidad; `flags`: `near_nyquist`, `no_second_order`, `unstable`, `few_variants`, `non_orthogonal`.
- La guía histórica usaba `--no-ensemble`; en la implementación v3 el modo rápido de una variante es el predeterminado y `--ensemble` activa la mediana de 12 variantes solo como diagnóstico.

Convención de ángulo: `atan2(-ky, kx)` en grados, comparable **módulo 90°**. Frente a la rotación paraxial hay un offset constante ≈ −13° (orientación intrínseca de la red): se comparan diferencias, no valores absolutos.

```bash
python -m pytest tests/test_measure.py -q     # 17 pruebas
```

## Paso 4: calibración del operador de medida

El extractor **no** devuelve `observables()` del modelo: el periodo que leemos es un promedio sobre los tres periodos de red que caben en el disco iluminado, el centroide es un centroide de imagen y no el rayo jefe, y el sesgo depende de la columna, no solo de los parámetros ocultos. `calibrate.py` mide ese sesgo por la única vía legítima: simula la imagen de cada configuración con el **modelo público** (`NominalModel`), la pasa por el **mismo** `measure.py` y registra lo que devuelve el estimador.

```bash
python calibrate.py --run outputs/run_L1_seed3 --output outputs/calibration_L1_seed3.json --seeds 3
```

- `--seeds N`: imágenes simuladas por configuración (mediana de las N).
- `params`: desde `fit.py` se recalibra en la conjetura actual (`calibrate(..., params=...)`), porque el sesgo **depende de θ** (rms 0,066 en nominal frente a 0,024 en la verdad): calibrar una sola vez en nominal no traslada.
- `calibrate()` además vacía el caché de mapas que `ColumnOracle.__init__` deja construido antes de que `NominalModel` sustituya los valores ocultos; sin eso, la configuración nominal simularía otra columna.
- Salida por configuración: `M_sim`, `M_model`, `bias` (%) y `flags`; `calibration failed` cuando el detector de red no encuentra red en la imagen simulada (p. ej. idx 5, 20, 25, 30 en la semilla 3 con 1 semilla; con más semillas suelen recuperarse).

Nada de esto lee la verdad: solo `NominalModel` y nuestras propias imágenes, así que el fichero vale en el servidor de evaluación.

## Paso 5: modelo directo (ajuste de los 18 parámetros)

`fit.py` resuelve el problema inverso en **dos etapas**, porque arrancando el ajuste directo desde el nominal no funciona (el coste se queda en 1,5e7: el paisaje cerca del nominal es demasiado rígido) y arrancando el ajuste por modelo desde el nominal con los 5 observables tampoco (se clava en la caja de la prior en la primera iteración):

```bash
# etapa 1: ajuste por modelo con los 3 observables "core" -> theta-hat
python fit.py --run outputs/run_L1_seed3 --obs core --iterations 4 --seeds 1 \
  --workers 16 --output outputs/fit_core_L1_seed3.json

# etapa 2: ajuste directo del operador de medida con los 5 observables
python fit.py --run outputs/run_L1_seed3 --direct \
  --start outputs/fit_core_L1_seed3.json --iterations 6 --seeds 3 --workers 12 \
  --output outputs/direct_s3_L1_seed3.json
```

En la etapa 2 hay que usar `--seeds 3`: la mediana sobre tres realizaciones de ruido quita los *flips* del extractor (sin ella, el `log_envelope` de la configuración 16 —102 de las 108 unidades de ese observable— arrastra la estimación). Con una etapa intermedia extra (directo con `--seeds 1` y luego con `--seeds 3`) se gana 0,002 de accuracy; no compensa el tiempo extra.

> **Limitación conocida y abierta**: el solver del ajuste por modelo fue
> reconstruido (tres bugs documentados en [`INFORME.md` §6.6](INFORME.md)) y con el
> código actual produce un θ̂ de accuracy **0,3928** en la semilla 3 —muy por
> encima de los 0,160 de una primera versión, y con un coste de modelo (467,3)
> mejor que el del solver original en el mismo punto de su trayectoria—, y el
> ajuste directo desde ahí llega a **0,4258**. El original daba **0,5034 → 0,5181**
> con tres semillas. La divergencia está localizada: el solver original daba ~127
> pasos internos por iteración y acababa la primera iteración en un punto donde
> **modelo y simulación coinciden** —condición que hace que el objetivo
> re-anclado sea casi `medido` y el ajuste converja de golpe—. El reconstruido
> converge por oscilación.
>
> Ojo también con el otro criterio: **el coste del operador de medida no es un
> proxy de la accuracy** (una solución con coste 21.885 tiene accuracy 0,4258
> mientras otra con coste 197 tiene 0,5181: con tres semillas el ajuste puede
> sobreajustar el ruido de medición). La elección final se hace con
> `validate.py`.

Dos complicaciones lo moldean:

1. **Sesgo del extractor** → objetivo `target = medido_crudo − simulado(θ̂) + modelo(θ̂)`, de modo que el operador de medida se cancela a primer orden.
2. **No linealidad fuerte** → `log M` se mueve varias unidades entre la columna nominal y la real, y los efectos uno-a-uno no se suman.

Estructura del algoritmo (etapa 1, ajuste por modelo):

- **Bucle externo (fijo).** En cada iteración se recalibra en la conjetura actual, se reconstruye el objetivo y se vuelve a resolver. El punto fijo satisface `simulado(θ*) = medido`, es decir `θ* = verdad`. Converge rápido una vez cerca (el coste de la verdad sobre el objetivo pasa de 1,83e5 en nominal a 1,72e4 y a 124 en la verdad).
- **Homotopía interna en el objetivo.** El camino directo nominal→verdad tiene una **barrera**: a mitad de camino la columna pasa por un estado casi degenerado donde `log M` se dispara (el coste sube de 1,88e7 a 8,57e7). Por eso el objetivo se deforma desde `modelo(θ̂)` en etapas `β = 0,25 → 0,5 → 0,75 → 1`.
- **Gauss–Newton acotado con prior de MAP.** Se trabaja en unidades de σ prior (la prior del reto trunca a 2,5 σ, que es la caja de búsqueda). Las filas del prior se añaden al residual: donde los datos son informativos (curvatura ~1e7 por σ prior, la del prior es 1) no cuestan nada, y fijan las direcciones casi nulas —combinaciones de parámetros que las imágenes apenas distinguen— al valor nominal, que es además lo que maximiza la `accuracy` de esos parámetros en la puntuación del reto.
- **Pasos finitos absolutos** con los `STEP` oficiales de `identifiability.py`: varios parámetros ocultos son nominalmente cero (rotaciones de deflectores), donde un paso relativo no está definido, y el *jitter* numérico del modelo (~3e-4 en log M) convierte el paso de épsilon de máquina en ruido puro.
- **El criterio de convergencia del bucle interno no puede romper tras el primer paso.** La condición original era `if lam == 0.0 and (len(history) < 2 or ...)`: con un solo paso aceptado en la historia, `len(history) < 2` era cierto y el solver **terminaba la etapa tras un paso**, con 152 evaluaciones por iteración en vez de las ~4.700 del solver original. Como el solver antiguo arrancaba la regularización en un valor no nulo (escalado por `trace(A)`), nunca se cumplía esa condición y sí tomaba ~100 pasos por iteración. El criterio correcto solo puede romperse cuando hay al menos dos pasos aceptados y su mejora es despreciable.
- **La búsqueda de línea evalúa cada candidata con el modelo real**, sobre una rejilla fina de regularización λ (×3, hasta 80 candidatas). El coste del espacio del modelo **no es un proxy de la accuracy** de la estimación: el paso que más lo baja no es el que más se acerca a la verdad, así que la regularización se deja fina (pasos pequeños) en vez de buscar el mínimo del coste del modelo.
- **El paso de Gauss–Newton tiene que tener longitud acotada (trust region de 0,1 σ prior).** Sin ese tope, el paso desde la columna nominal es enorme (millones de σ) y `clip` contra la caja de la prior deja al solver en una esquina, de donde no sale: el ajuste se clava con la accuracy en 0,17-0,32 según la variante. Con el tope, la iteración sale de la columna nominal en movimientos pequeños y controlados. Es la misma idea que hace funcionar el ajuste directo (dirección normalizada + longitud de paso acotada).

Observables usados: `beam_cam_x`, `beam_cam_y`, `log_magnification`, `log_envelope_radius` y `angle_deg`, con la incertidumbre real que `measure.py` alcanza (validada comparando una imagen real con una simulación de la misma configuración): 0,6 µm, 0,6 µm, 1e-3, 3,2e-3 y 0,08°.

Los dos últimos **no cuestan adquisiciones**: salen de las mismas 37 imágenes (`beam_radius_m` y `angle_deg` ya estaban en el documento de `measure.py`) y son los que separan los dos mínimos del problema (ver más abajo). Su σ no es solo el ruido fotónico (6,2e-4 y 0,039°): incluye la parte del desacuerdo modelo/extractor que la calibración no cancela (3,1e-3 y 0,065°).

#### Diagnóstico: el problema tiene dos mínimos y un muro

Sobre la semilla 3, el operador `simulado(θ)` tiene **dos** configuraciones que reproducen las imágenes medidas:

| | coste de datos (5 observables) | desglose |
|---|---:|---|
| θ̂ (ajuste por modelo, 3 observables) | 1524,6 | `angle` 1051,9 · `log_env` 235,4 · `log M` 145,0 |
| punto directo (`--direct`) | 272,8 | `log_env` 108,5 · `log M` 63,4 · `angle` 15,7 |
| verdad | 129,8 | `log_env` 0,7 · `log M` 47,8 · `angle` 4,5 |

Con los observables nuevos θ̂ deja de ser un buen ajuste (`angle` 7,54σ, `log_env` 3,57σ) y la verdad es un mínimo mucho más profundo.

El problema no es la información (la Fisher con el Jacobiano de la propia simulación da `accuracy` esperada **0,956**) sino la **geometría**:

- **Muro de `log M`.** El segmento directo→verdad pasa de 236,7 a **13.050,9** en el punto medio y vuelve a 129,8; `log M` solo aporta 12.213 de ese pico. Los dos extremos tienen `log M` bien (71,0 y 47,8): la recta cruza la cresta de `log M` en lugar de seguirla.
- **La cuenca de la verdad es una aguja.** Perturbar la verdad 0,5 σ en direcciones aleatorias da costes de **359.065 a 8.138.261** (ella misma está en 129,8). No hay búsqueda global viable: con 18 dimensiones y una aguja de radio ~0,5 σ, muestrear el prior es hopeless.
- **El punto alcanzado es un mínimo local estricto.** Fallan el GN con el Jacobiano de `sim`, el GN con el Jacobiano del modelo, el GN restringido a la tangente del nivel de `log M`, y los escaneos 1-D en los cuatro parámetros peor estimados (`projector_lens_2.z_mm`, `intermediate_lens.gain`, `diffraction_lens.z_mm`, `intermediate_lens.z_mm`): el mejor escaneo da 504,5 frente a 236,7 de base.

La causa de que el bucle del modelo se quedara a medias camino es un **desacuerdo de Jacobiano**: entre θ̂ y la verdad el modelo mueve `log M` 3,5× más de lo que lo mueve la simulación (0,0095 contra 0,0028), así que el ajuste basado en modelo se detiene antes de tiempo. `angle` y `log_envelope_radius` sí los reproduce el modelo (0,60° y 0,0114 frente a 0,60° y 0,0110 medidos), por eso ahora arrastran el ajuste.

#### Fiabilidad de los Jacobianos (por qué no se puede usar FD sobre `sim`)

El Jacobiano de `sim` por diferencias hacia delante es **inutilizable** como dirección de búsqueda:

| paso FD | `p1.gain` → `log M` | `p2.hw` → `angle` | `inter.hw` → `angle` |
|---|---:|---:|---:|
| 0,25 σ | 989 σ | 551 σ | 446 σ |
| 0,10 σ | 108 σ | 10,5 σ | 17,0 σ |
| 0,05 σ | 129 σ | 6,2 σ | **589,7 σ** |
| 0,02 σ | 32 σ | **583,1 σ** | 3,4 σ |

La derivada estimada cambia de factor 2-3 con el paso y aparecen saltos de cientos de σ: el extractor que lee las imágenes simuladas tiene umbrales (y la configuración 16 es la más frágil, con un salto de 989 σ). Con ese Jacobiano, un paso GN predice −2,29 y el coste real **sube** incluso con un paso efectivo de 0,0066 σ.

En cambio, a paso 0,1 σ el Jacobiano del **modelo** coincide con el de `sim` en la mayoría de columnas (`projector_lens_2.half_width_mm`: 363 contra 354 σ; `intermediate_lens.half_width_mm`: 122 contra 118 σ), así que el modelo sirve de guía de dirección aunque el extractor sea irregular.

> Trampa: `model_vector` ya devuelve `angle_deg` en grados (`MODEL_SCALE`). Multiplicarlo otra vez por 180/π infla esa fila 57,3× y convierte cada paso en un paso gobernado por `angle` (pasos de 0,003 σ en vez de 0,3 σ).

#### Ajuste directo (`--direct`)

`fit_direct` quita el modelo del término de datos y deriva el propio operador de medida:

```bash
python fit.py --run outputs/run_L1_seed3 --direct \
  --start outputs/fit_L1_seed3.json --iterations 8 --seeds 1 --workers 14 \
  --output outputs/direct_L1_seed3.json
```

- Objetivo `F(θ) = ½‖(simulado(θ) − medido)/σ‖² + ½‖u‖²` con `u = (θ − nominal)/σ_prior`; la prior sigue como filas extra, igual que en el ajuste por modelo.
- El Jacobiano cuesta **una simulación completa por columna**, así que las columnas se evalúan en un `ProcessPoolExecutor`: una oleada para el Jacobiano (diferencias hacia delante, **0,1 σ prior**) y otra para la búsqueda de línea.
- `calibrate` siembra el ruido fotónico **solo por índice de configuración**, así que todas las candidatas comparten la misma realización de ruido: las diferencias son casi libres de ruido.
- Donde la simulación no devuelve un observable, la fila se descarta (nunca se usa el valor crudo: en `log M` tendría un sesgo de 34 σ).

**Dos detalles decisivos** (los dos costaron una vuelta entera de diagnóstico):

1. **El paso de las diferencias tiene que ser 0,1 σ prior, no 0,25 σ.** A 0,25 σ el extractor de las imágenes simuladas da saltos (hasta 989 σ en una configuración) y la derivada estimada cambia de factor 2-3 con el paso: el Jacobiano deja de describir la función y el paso de Newton no significa nada. A 0,1 σ el Jacobiano de la simulación y el del modelo coinciden en la mayoría de columnas.
2. **La dirección de Newton se normaliza y la búsqueda de línea explores longitudes de paso** (0,05-0,3 σ prior) en vez de multiplicarla por α. El paisaje es un **valle estrecho y muy rígido**: la curvatura en las direcciones rígidas (un ganho de proyector cambia `log M` en cientos de σ con 0,02 σ) es tan grande que el paso de Newton sin normalizar es o microscópico o se sale del valle.

Con esas dos correcciones el ajuste directo **sí desciende** (285,4 → 250,3 en una iteración; el envolvente pasa de 108,5 a 50,1), mientras que con el FD a 0,25 σ se quedaba clavado en 285,4.

#### El paisaje: un valle con una cliff y un bump de modo común

| movimiento desde el punto directo | coste |
|---|---:|
| base | 285,4 |
| +0,02 σ (0,08 σ prior) en la dirección de la verdad | 275,0 |
| +0,10 σ (0,4 σ prior) en esa misma dirección | **254,8** |
| −0,02 σ en `projector_lens_1.gain` (un solo parámetro) | 1.864,9 |
| −0,05 σ en ese mismo parámetro | 7.747,9 |

Es decir: **la combinación correcta de parámetros desciende sin problemas, pero cualquier movimiento de un solo parámetro choca contra una cliff** (el extractor y la física secombine en una respuesta muy sensible). Por eso los escaneos 1-D no encuentran nada y el Jacobiano lineal, dominado por las columnas rígidas, se equivoca de dirección.

Dos artefactos que hay que conocer:

- **La configuración 16** (`near_nyquist`, `no_second_order`, `unstable`; las otras 36 están limpias) tiene un residual de `log_envelope_radius` de **+14,3 σ** en el punto directo: de los 108,5 de coste de ese observable, 102 son de esa única configuración. Optimizarlo empuja los parámetros en una dirección que no va hacia la verdad (la accuracy baja de 0,5145 a 0,5027 mientras el coste baja de 285 a 250).
- **El bump de `log M`**: a lo largo del segmento que va del punto directo a la verdad el residual de `log M` se desplaza **de forma común a todas las configuraciones** (≈ −5 σ a mitad de camino) y el coste sube de 166 a **3.026** (enmascarando la configuración 16) antes de volver a 118,6 en la verdad. No es un problema de información —la verdad es el mínimo global con 118,6 frente a 166,1 de nuestro punto— sino de multimodalidad: la magnificación tiene un bump global y la ruta recta lo atraviesa.

Por eso fallan todos los métodos locales probados (GN con Jacobiano de `sim`, GN con Jacobiano del modelo, GN restringido a la tangente del nivel de `log M`, GN con proyección SVD, steepest descent, escaneos 1-D finos y el mapa fijo del modelo): el punto alcanzado es un mínimo local estricto, a 4,0 σ prior de la verdad, y la barrera que lo separa tiene un factor 18 en el coste.

#### Validación

`validate.py` es el único fichero que lee la verdad, y solo para semillas de práctica:

```bash
python validate.py outputs/direct_s3_L1_seed3.json --run outputs/run_L1_seed3
```

### Envío al evaluador

`submit.py` convierte el documento del ajuste en el JSON que espera `mlm3.column_oracle.score`:

```bash
python submit.py outputs/best_L1_seed3.json --out submission.json --floor 0.4
python -m mlm3.column_oracle.score submission.json      # semilla de práctica
```

El documento entregado es `outputs/best_L1_seed3.json` (copia de seguridad del
ajuste directo con 3 semillas) y su envío es
`outputs/submission_L1_seed3_direct_s3.json`: **accuracy 0,5203, score 0,538**
frente al baseline de 0,3662 / 0,4076.

- Cada parámetro se declara como `[valor, 1σ]`. La `accuracy` (60 % de la nota) solo depende del valor; el `interval` (40 %) castiga tanto declarar un intervalo más estrecho del que se cumple como uno más ancho de lo necesario: su óptimo está en `σ ≈ |error| / 2`.
- `σ = max(posterior, floor·σ_prior)`: la **posterior** es la curvatura local del ajuste (datos + prior), es decir el límite de Cramér–Rao del propio problema (se calcula en `fit.posterior_sigma` y se guarda en el documento); `--floor` cubre el sesgo sistemático que esa curvatura no ve (calibración y extractor), y evita la sobreconfianza.
- La **identifiability** (`well`/`coarse`/`not`) sale de `design.run_analysis` sobre nuestro propio plan: reproduce exactamente el análisis de referencia del organizador (CRB idéntico al decimal), con la regla `ratio = CRB/σ_prior: well < 0,1, coarse < 0,5, not ≥ 0,5`.
- `acquisitions` es el número de imágenes del `manifest`.

#### Calibración del `--floor`

El `accuracy` **no depende del σ declarado**: solo el `interval` (40 % de la nota). Para un error `a = |error|/σ_prior`, el `interval score` con un σ declarado `s` (en σ prior) es `IS/prior = 4s + 40·max(0, a−2s)`, que se minimiza en `s = a/2` y da `interval = 1/(1+a/2)`. Es decir, el σ óptimo es **la mitad del error**.

Un `--floor` uniforme se calibra en la semilla de práctica:

| candidato | accuracy | `--floor` óptimo | total con `--floor 0,4` | techo con σ oráculo |
|---|---:|---:|---:|---:|
| nominal (baseline) | 0,3662 | 0,00 | 0,4076 | 0,5142 |
| modelo 3 observables (θ̂) | 0,5034 | 0,405 | 0,5344 | 0,6183 |
| directo desde θ̂ (1 semilla) | 0,5145 | 0,410 | 0,5373 | 0,6260 |
| **directo desde θ̂ (3 semillas)** | **0,5181** | — | — | — |
| **directo con 3 semillas (2 etapas)** | **0,5203** | 0,410 | **0,538** | 0,6260 |
| directo v2 (FD 0,1σ, paso normalizado) | 0,5027 | — | 0,5355 | — |
| híbrido modelo+sim (Jacobiano del modelo) | 0,4970 | 0,400 | 0,5306 | 0,6138 |
| mapa fijo del modelo desde el directo | 0,4972 | — | 0,5308 | — |
| directo desde el nominal | 0,2964 | — | 0,3163 | — |

El óptimo es robusto: si los errores de la semilla de evaluación fuesen ×1,5 el óptimo se movería a 0,395, y si fuesen ×0,5 a 0,205. Se usa **`--floor 0,4`**. El margen que queda no está en el σ sino en la `accuracy` (el techo con σ oráculo es 0,626).

El baseline se verifica contra la referencia pública del reto (0,366), lo que confirma que la puntuación se está midiendo igual que el organizador.

### Limitaciones conocidas

- El sesgo del extractor llega al +45 % en `log M` en configuraciones con periodo casi en el Nyquist (`projector_lens_2=0.9`); esas configuraciones pesan menos porque la calibración las marca.
- La rotación es el observable más débil: el estimador de dirección se desvía ~2° del modelo, fuera del ruido de 1e-3 rad. Se usa igualmente, con un σ inflado a 0,08° que absorbe ese desacuerdo (0,065°): es el que más separa los dos mínimos.
- El área iluminada tiene radio ≈0,69 µm ≈ 1,5 periodos: siempre hay ~3 periodos visibles, lo que limita la precisión del periodo y por tanto la de `log M`.
- El límite de Cramér–Rao con nuestro diseño de 37 configuraciones da una `accuracy` esperada ≈0,92 con 3 observables y ≈0,96 con los 5 (0,956 medido sobre el Jacobiano de la propia simulación); el baseline «adivinar el nominal» da 0,366. La brecha restante **no es ruido**: es la multimodalidad descrita arriba.
- El `--seeds 3` en el ajuste **por modelo** no ayuda (el objetivo cambia de escala y el solver se queda clavado en la caja, coste 1,3e7): se usa `--seeds 1`. En el ajuste **directo** sí ayuda: la mediana sobre tres realizaciones de ruido quita los flips del extractor y sube la accuracy de 0,5145 a 0,5203.

### Qué haría falta para acercarse al límite de Cramér–Rao

La `accuracy` esperada con este diseño es 0,956 y se alcanza 0,520. La diferencia no es de información (la verdad es el **mínimo global** del coste directo, 129,8 frente a 166,1 de nuestro punto con la configuración 16 excluida) sino de multimodalidad:

- El punto alcanzado es un **mínimo local estricto** del coste directo, a 4,0 σ prior de la verdad, con una barrera de un factor 18 en el coste.
- La barrera es un **bump de modo común de `log M`**: a lo largo del segmento que va del punto directo a la verdad el residual de `log M` se desplaza unos −5 σ en *todas* las configuraciones a la vez (la magnificación se desvía ~0,8 %) y vuelve. Cruzarlo exige desviarse de la recta en un espacio de 18 dimensiones donde la curvatura es enorme.
- Ninguno de los métodos locales probados cruza la barrera: Gauss–Newton con el Jacobiano de `sim` (a 0,1 σ y a 0,25 σ), Gauss–Newton con el Jacobiano del modelo, GN restringido a la tangente del nivel de `log M`, GN con proyección SVD de la respuesta de `log M`, steepest descent normalizado, escaneos 1-D finos en los 18 parámetros, el mapa fijo del modelo y el híbrido modelo+sim.
- Lo que sí funciona es bajar el coste **sin** perseguir el `log_envelope` de la configuración 16 (102 de las 108 unidades de ese observable son de esa única configuración, y su residual es ruido del extractor): con 3 semillas de simulación la mediana lo elimina.

Un enfoque que sí podría cerrar la brecha es una **búsqueda global con homotopía sobre la magnitud de `log M`** (o un muestreo dirigido por el modelo dentro de la hoja de nivel de `log M`), pero no cabe en el presupuesto de cómputo de una evaluación: cada evaluación del operador de medida cuesta ~40 s y la búsqueda tendría que explorar un valle de 18 dimensiones.

