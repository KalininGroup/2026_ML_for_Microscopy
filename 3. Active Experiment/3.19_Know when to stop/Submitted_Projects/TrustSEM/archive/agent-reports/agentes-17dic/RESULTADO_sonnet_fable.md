# RESULTADO — raíz A12: redes preentrenadas ajustadas (completo; sustituye al parcial de las 03:13)
Banco interno solamente (24 filas: se entrena con UNA muestra y se prueba en las otras dos). Nunca se usó la prueba final. Empezó Sonnet (N1 semilla 12345) y continuó Fable desde las 03:18.

## En corto
- **N1** (U-Net con encoder MicroNet-ResNet18 descongelado a tasa baja) cumple la regla de MEDIR en las 4 semillas: media **8,20 pp** (rango 7,14–9,32; B = 13,96). El 7,23 inicial era de las semillas buenas, no la cifra típica.
- Las dos regiones AsCast de error enorme **no son ruido**: se repiten en las 4 semillas (-45 a -50 y -22 a -25 pp). La red mide de menos, y con seguridad, AsCast atacado con Nital.
- **N2** (misma red, pesos al azar, 1 semilla): 9,96. La arquitectura sola ya da la mayor parte de la mejora (13,96 -> 9,96); el preentrenamiento parece ayudar sobre todo en AsCast, pero con una sola semilla de control no queda demostrado.
- **DECIDIR: nada confirmado.** El riesgo TTA (N4) pasa P5 en 2 de 3 semillas; la regla pedía 3 de 3. El desacuerdo entre semillas y la incertidumbre de píxel no sirven.
- **N3** (DINOv2 congelado): SIN RESULTADO. Se lanzó dos veces; la segunda se cortó en el límite de tiempo tras 20 min. No sé nada de DINOv2. SAM no se empezó.

## Árbol de nodos (MAE interno, pp; menor es mejor)
| Nodo | AsCast | Q980_0h | Q980_9h | Media | <= 5 pp | Regla MEDIR |
|---|---|---|---|---|---|---|
| B bosque por píxel (referencia) | 15,95 | 10,53 | 15,41 | 13,96 | 3/24 | – |
| U1 U-Net pequeño desde cero (referencia) | 21,31 | 8,00 | 9,53 | 12,95 | – | no (AsCast) |
| **N1** semilla 12345 | 12,94 | 2,69 | 6,06 | 7,23 | 14/24 | cumple |
| N1 semilla 1 | 12,56 | 3,21 | 5,63 | 7,14 | 10/24 | cumple |
| N1 semilla 2 | 16,47 | 5,48 | 6,01 | 9,32 | 9/24 | cumple |
| N1 semilla 3 | 14,78 | 5,86 | 6,66 | 9,10 | 11/24 | cumple |
| **N1 media de 4 semillas (desv.)** | **14,19** (1,81) | **4,31** (1,59) | **6,09** (0,42) | **8,20** (1,17) | – | 4 de 4 |
| N1 conjunto de las 4 semillas (exploratorio) | 13,53 | 3,37 | 5,77 | 7,56 | – | – |
| **N2** control: misma red con pesos al azar, 1 semilla | 18,69 | 5,96 | 5,22 | 9,96 | 11/24 | **no** (AsCast > 17,95) |
| **N3** DINOv2-small congelado + cabeza ligera | – | – | – | – | – | sin resultado (cortado) |
| **N4** riesgo TTA sobre N1 (nodo de DECIDIR) | ver abajo | | | | | no confirmado |
Nodos con resultado: 3 (N1, N2, N4) de 8 permitidos; N3 preregistrado y lanzado, sin cifra. Figuras: `figuras/n1_seeds_and_ascast.png`, `figuras/n4_tta_risk_vs_error.png`.

## ¿7,23 es real? Sí como mejora, no como cifra
- Las 4 semillas mejoran a B entre 4,6 y 6,8 pp y a O1 (11,67); la peor semilla (9,32) sigue mejor que todo lo anterior. Mejora en las templadas: grande y estable (Q980_9h 15,41 -> 6,09).
- AsCast: media 14,19 frente a 15,95 de B, pero una semilla (16,47) queda peor que B. "N1 no empeora AsCast" es cierto dentro de la regla (+2 pp); "N1 mejora AsCast" NO está demostrado (diferencia 1,8 = una desviación).
- Reentrenar la MISMA semilla da otra cifra: semilla 1 7,14 -> 7,43; semilla 2 9,32 -> 9,60 (fracción por región: mediana 0,9–1,6 pp, máximo 8,2 pp). Hay no determinismo de GPU, pero la semilla también importa (la 2 sale peor las dos veces).

## Las dos regiones AsCast de error enorme (error con signo, pp; semillas 12345 / 1 / 2 / 3)
| Región AsCast (fracción real) | entrenando con Q980_0h | entrenando con Q980_9h |
|---|---|---|
| Detail_Nital (62 %) | -47,1 / -46,6 / -50,0 / -45,1 | +6,7 / -0,6 / -29,4 / -22,4 |
| Overview_Nital (41 %) | -24,1 / -25,2 / -22,8 / -21,9 | -7,9 / -9,9 / -10,7 / -14,2 |
| Detail_Vilella (46 %) | -2,6 / 0,0 / -3,8 / -1,2 | -4,4 / -5,8 / -5,0 / -5,3 |
| Overview_Vilella (33 %) | -2,3 / -4,6 / +2,6 / +1,2 | +8,2 / +7,8 / +7,5 / +6,9 |
- Con Q980_0h el fallo es sistemático: predice 12–17 % donde hay 62 %. Con Q980_9h, Detail_Nital sale bien en 2 semillas y mal en 2: esa única región explica casi toda la varianza de AsCast entre semillas.
- Las regiones Vilella de AsCast salen dentro de ±8,2 pp en las 4 semillas. Nital y dwell bajo (0,3 µs) van juntos en los datos, así que no sé si es el ataque o el ruido. **No miré las máscaras predichas.**
- N2 (sin preentrenar) falla Detail_Nital con las dos muestras de entrenamiento (-38,1 y -48,3) y además Detail_Vilella (-29,0).

## N2: ¿la ganancia es del preentrenamiento?
- Regla escrita antes: se sostiene si N2 >= N1 + 2 pp. Con la misma semilla (7,23): +2,73, se sostiene por la letra. Frente a la media de 4 semillas (8,20): +1,76, y N2 tiene UNA semilla -> **no demostrado para la media**.
- Lo que sí se ve: N2 es peor que las 4 semillas de N1 en AsCast (18,69 frente a 12,56–16,47) e igual en las templadas (5,96 y 5,22). Una ResNet18-U-Net desde cero ya da 9,96 frente a 12,95 del U-Net pequeño.

## DECIDIR (prueba P5 de `senal.py`: aceptar la mitad de menor riesgo frente a mezclar el riesgo dentro de cada muestra)
| Riesgo | Semillas | Aceptadas frente a azar dentro de muestra (pp) | P5 p | Veredicto |
|---|---|---|---|---|
| Incertidumbre de píxel de N1 | 12345 / 1 / 2 | – | 0,62 / 0,29 / 0,14 | no |
| **N4** dispersión de la fracción bajo 8 simetrías x 3 gammas | 3 / 1 / 2 | 4,12 vs 7,03 · 4,33 vs 5,89 · 5,00 vs 8,37 | 0,012 / **0,153** / 0,027 | **no confirmado** (2 de 3) |
| Desacuerdo entre las 4 semillas (exploratorio) | conjunto | 7,00 vs 7,80 | 0,38 | no |
| Control post hoc: "fracción predicha baja = riesgo" | 3 / 1 / 2 | 5,29 vs 9,28 · 4,22 vs 7,51 · 4,70 vs 9,68 | 0,016 / 0,022 / 0,003 | pasa, pero es post hoc |
- N4 repite el patrón de B4 (pasa en unas semillas y no en otras). El control trivial pasa las 3 veces: con N1 los errores grandes son casi siempre "medir de menos", así que cualquier señal ligada a la fracción predicha pasa P5. Eso resta valor a N4.
- El desacuerdo entre semillas falla porque los errores grandes son idénticos en todas: la red se equivoca con seguridad.

## Demostrado / exploratorio / hipótesis
- **Demostrado (solo banco interno, regla escrita antes):** N1 cumple MEDIR en 4 de 4 semillas (6 de 6 evaluaciones, contando las dos repetidas). El fallo en AsCast-Nital entrenando con Q980_0h es reproducible.
- **Exploratorio:** el conjunto de semillas (7,56); que el preentrenamiento aporte en AsCast (1 semilla de control); TTA como riesgo (2 de 3); "fracción predicha baja" como aviso (post hoc, mismas 12 regiones).
- **Hipótesis sin probar:** que el fallo de AsCast-Nital sea por el dwell de 0,3 µs o por el contraste del ataque; que entrenar con 2 muestras (como en la prueba final) lo corrija.

## Caminos nuevos (no probados)
1. **N1 con la vista cara (bse_high) en las regiones dudosas**: ¿la segunda imagen arregla AsCast-Nital? Es la pregunta del reto (error-coste-cobertura). El candidato ya acepta `VISTA=bse_high`. Potencial alto.
2. **"Fracción predicha baja" como aviso**, preregistrado de verdad y con imágenes nuevas (5 y 20 kV). Ojo: decidir() ve UNA región, hace falta un umbral fijo, y solo vale si el error sigue siendo "de menos".
3. Conjunto de 3–4 semillas para MEDIR: baja la varianza (7,56), cuesta 4 veces más entrenamiento y nada de adquisición.
4. Aumento de ruido ajustado al dwell (0,3 frente a 0,5 µs) al entrenar; encoder congelado + decodificador entrenado (aislar el ajuste fino); 2 semillas más de N2.
5. SAM + clasificador por objeto: no se empezó (pocos objetos de entrenamiento con 4 regiones).

## Mejor nodo y cómo repetirlo
N1. `cd trabajo-3.19 && SEED=1 python harness.py mis_candidatos/n1_unet_micronet.py --interno --salida ../resultados_mios/x` (6 min con GPU libre, 11 min compartida, 0,83 GB de VRAM; pesos en `pesos/`).
Variables: `SEED`, `RISK_TTA=1` (N4), `PRETRAINED=0 LR_ENC=1e-3` (N2), `CACHE=0` (reentrenar los 6 pliegues). Tablas: `python resultados_mios/analisis.py` y `control_tta.py`; figuras: `figuras.py`. Cola usada: `resultados_mios/cola*.sh`.

## Qué invertir en las próximas horas
1. Decidir (el responsable del equipo/coordinador) si N1 pasa a la evaluación única en la prueba final junto a B, declarada post hoc y con la semilla o el conjunto fijados ANTES. Es el primer método que cumple la regla interna con holgura.
2. 15 minutos mirando las máscaras de AsCast Detail/Overview Nital: sin entender ese fallo, la media esconde errores de 45 pp.
3. Camino 1 (bse_high con N1): une medir y decidir con una hipótesis física. No gastar más en señales de imagen sueltas.

## Lo que no sé y desviaciones
- Si N1 se sostiene fuera del banco interno: son 3 muestras y las mismas 12 regiones en todo; las semillas no son evidencia independiente. Allí se entrena con 2 muestras, régimen no medido aquí.
- Por qué falla AsCast-Nital. Si MicroNet vio imágenes parecidas en su preentrenamiento (no verificado). Si N2 con más semillas se separa de N1.
- Desviación: desde la semilla 1 la red se reutiliza para el mismo conjunto de entrenamiento (3 entrenamientos en vez de 6); la semilla 12345 se corrió sin eso. Hiperparámetros sin cambios.
- Nada sobre DINOv2 ni SAM. N3 necesita más de 20 min por evaluación tal como está escrito (el ViT se recalcula en cada paso por los aumentos).
- Intentos: 7 evaluaciones con cifra (N1 x4 semillas, N2, y 2 repeticiones de N1 con TTA) + 7 lanzamientos sin resultado (6 muertos por memoria o por el relevo, y N3 cortado por tiempo).
- Fallo de registro: el "codigo 0" de `resultados_mios/cola.log` es el de `date`, no el del banco. Las cifras se comprobaron en los 7 `filas.csv` y en `trabajo-3.19/resultados/intentos.log`.
- Señales de riesgo probadas aquí: 3 candidatas + 2 controles, sobre más de 45 previas del proyecto (comparaciones múltiples).
