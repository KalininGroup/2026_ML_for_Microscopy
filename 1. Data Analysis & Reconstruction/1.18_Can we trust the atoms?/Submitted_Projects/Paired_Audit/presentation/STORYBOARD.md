# Can we trust the atoms?

**Francisco Angulo de Lafuente · Agnuxo1Lab · Challenge 1.18**

English and Spanish transcripts of the two synchronized documentaries. The time marks below identify the picture cuts. Individual cues and audio timing are in [timing.json](timing.json). All comparisons are measurements from this study.

## 00:00.00 · One crystal, one question

Raw strontium titanate, image wei-0009. A registered ring locates reference 342. The scale moves with the specimen.

**EN** Look closely. In this crystal, a single bright spot can reveal a whole column of atoms. As noise creeps in, which measurements can we trust?

**ES** Observa este cristal. Un solo punto brillante puede revelar toda una columna de átomos. Cuando aumenta el ruido, ¿de qué medidas podemos fiarnos?

## 00:11.53 · Selecting the best half

The first held-out scene at each of its 12 noise levels. The result uses the entire set of 383 scenes.

**EN** Imagine you could keep just half of these simulated images. With either of our two models, an extra 475 passed the quality test.

**ES** Imagina que solo puedes conservar la mitad de estas imágenes simuladas. Con cualquiera de nuestros dos modelos, 475 imágenes más superaron la prueba.

## 00:23.10 · One mark per selected image

Each mark is one of 2,298 views selected by the labeled ranker. A dot means F1 ≥ 0.80 and a diamond means F1 < 0.80. Positions within each panel run in that model’s rank order. Plain patches and PixelFlow share a count, with different retained sets.

**EN** The detector stayed exactly the same. The original confidence score let 479 failures through. With either patch model, that number fell to just four.

**ES** Usamos siempre el mismo detector. Con la confianza original, pasaron 479 imágenes de baja calidad. Con cualquiera de nuestros dos modelos de parches, solo cuatro.

## 00:36.16 · Reading a 9 × 9 patch

Scene 30, view 03, detection 29. The crop is centred on the rounded prediction. Concentric regions describe the local signal.

**EN** The clue lies in the pixels around each peak. We examine a square just nine pixels across. A small classifier learns which patterns signal a reliable detection.

**ES** La pista está en los píxeles que rodean cada pico. Estudiamos un cuadrado de apenas nueve píxeles de lado. Un clasificador ligero aprende qué patrones indican una detección fiable.

## 00:48.83 · How PixelFlow captures local structure

The actual one-step outputs for thresholds 0.25, 0.50 and 0.75. The readout uses four regions of the inner 7 × 7. These produce 12 features.

**EN** Now watch how each pixel responds to its neighbours. We use PixelFlow to capture these patterns at three thresholds. They help us decide which peaks deserve a closer look.

**ES** Observa cómo responde cada píxel a sus vecinos. Con PixelFlow captamos estos patrones usando tres umbrales. Así sabemos qué picos conviene examinar más de cerca.

## 01:01.36 · Reviewing the lowest-scoring tenth

Counts out of 34,673 flags in the simulations. Precision here means the fraction of these alerts that had no reference match at the challenge radius.

**EN** In the same simulations, we flagged the lowest-scoring tenth of detections for review. Nearly 98% of PixelFlow's alerts had no matching reference. That's 265 more unmatched peaks than with plain patches.

**ES** En esas simulaciones, señalamos el 10 % de las detecciones con peor puntuación. Casi el 98 % de los avisos de PixelFlow carecían de referencia asociada. Son 265 picos más que con los parches simples.

## 01:18.13 · Two measurements of one column

The same 15 × 15 pixels on the same display grid. The gold ring is the annotation. The white cross marks each measured position. This illustration was selected to show an improvement.

**EN** Back in our crystal, we ran a separate test. Can a gentle filter improve the measurement? Watch the white cross. With Gaussian smoothing, it lands closer to the gold ring.

**ES** De vuelta al cristal, hicimos una prueba distinta. ¿Puede un filtro suave mejorar la medición? Fíjate en la cruz blanca. Con el filtro gaussiano se acerca al anillo dorado.

## 01:30.60 · Testing the filter in 94 experimental images

A separate filter comparison. Position error uses the common reference set. The pooled F1 score uses all predictions and annotations in the 94 fields. Each pictured crop has its own scale.

**EN** We compared 94 experimental images, before and after smoothing. At over 25,000 sites matched both times, the average position error fell by a third. And the pooled F1 score more than doubled.

**ES** Comparamos 94 imágenes experimentales antes y después de filtrar. En más de 25.000 sitios emparejados en ambos casos, el error medio se redujo en un tercio. Y la puntuación global de F1 se multiplicó por más de dos.

## 01:47.53 · An interactive audit

Screens from the public viewer. The left crop shows experimental reference 342. The right comparison shows the simulated cohort at 50% and 75% coverage.

**EN** Try it yourself. Open our viewer and follow a single column. Then change the share of images you keep, and watch the whole collection respond.

**ES** Pruébalo en nuestro visor. Sigue una sola columna de átomos. Cambia la proporción de imágenes que conservas, y observa el resultado en todo el conjunto.

## 01:58.43 · A second run on CPU

Number of matching CSV files in each group. They are the five raw rankings in four cohorts and three separate filtering runs.

**EN** We ran the full analysis again on an ordinary processor. All 23 prediction files matched, byte for byte.

**ES** Repetimos el análisis con un procesador convencional. Los 23 archivos de predicciones fueron idénticos, byte a byte.

## 02:07.03 · An invitation to inspect the data

The filtered crystal appears again, with the original scale, reference mark and viewer address.

**EN** From thousands of images down to one column of atoms, every measurement is open for you to check.

**ES** Desde miles de imágenes hasta una columna de átomos, cada medida está a tu alcance.

