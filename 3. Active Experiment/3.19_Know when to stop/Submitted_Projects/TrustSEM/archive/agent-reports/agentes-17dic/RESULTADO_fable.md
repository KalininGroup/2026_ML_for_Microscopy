# RESULTADO de la raíz "AsCast, las máscaras y por qué la forma rompe lo que arregla" (17 dic, ~02:35; FINAL)

**En una frase:** el fallo de AsCast no es de forma sino de NIVEL: B es un umbral de cuantil que repite la fracción de la muestra de entrenamiento. Una regla sin entrenamiento
anclada a los dos modos de gris de la propia imagen (N1) da **4,85 pp** en el banco interno (B 13,96) y mejora las TRES muestras (AsCast 15,95 -> 4,18). Sin confirmar en imágenes nuevas.

## 1. Análisis (a): qué pasa en AsCast (banco interno; `raiz/analisis_a.txt`, `raiz/analisis_b.txt`, `raiz/borde.txt`)
DEMOSTRADO (medido sobre los 6 pares entrena-con-una / prueba-en-otra):
- **B casi no mira la imagen para la fracción:** predice 0,26-0,27 si se entrenó con Q980_9h, 0,26-0,40 con Q980_0h y 0,43-0,48 con AsCast, con verdad 0,19-0,62. Los rasgos por rango
  fijan el cuantil. Por eso AsCast (fracción alta) sale corto (sesgo -16,1) y las templadas largas (+3,6 y +15,1).
- **El error de AsCast está en el INTERIOR de los bloques grandes**, no en varillas: recall de B 0,55 en zonas de radio local > 32 px (82 % del área de referencia), FN 19,3 % de la imagen, FP 3,2 %.
- **La referencia casi no tiene estructuras finas:** radio local < 8 px = 0,6 % del área en AsCast (<= 2,5 % en cualquier imagen). El filtro O1 aplicado a la propia referencia pierde 0-0,6 % en AsCast
  (máx. 2,9 %). Los objetos alargados (> 3:1) son el 8 % del área de AsCast y B los recupera igual o mejor que los compactos (0,65 frente a 0,57). O1 y U1 NO borran varillas.
- **O1 "empeora AsCast" solo porque quita área** donde B ya se queda corto (sesgo -16,1 -> -18,3; pierde recall en todos los grosores, 0,55 -> 0,51 en > 32 px) y "mejora las templadas"
  porque allí B se pasa (+15,1 -> +7,3; +3,6 -> +0,6). El patrón "la forma arregla unas y rompe otra" es un artefacto del signo del sesgo.
- **U1 falla igual:** deja sin marcar interiores enteros de bloques (recall 0,44 en > 32 px; p. ej. AsCast_Detail_Nital 0,17 frente a 0,62). Además no es repetible: mi reentrenamiento para
  los mapas dio AsCast 21,9 · Q980_0h 11,0 · Q980_9h 6,7 (registrado: 21,31 · 8,00 · 9,53).
- **Surcos negros:** FP sobre negro ~1,0 % de la imagen (B, O1) y 0,4 % (U1): no son el problema. La referencia INCLUYE el surco pegado al carburo en Detail (79 % y 63 % de los
  píxeles negros dentro de la máscara) y de forma desigual en Overview (92 % y 55 %; allí el borde va por dentro del cerco oscuro): el convenio del borde no es constante.
- Qué marca la máscara: la fase gris oscura y lisa en bloques (carburo, más oscuro que la matriz en las 12 imágenes) más parte del surco; poros negros dentro del carburo, sí; picaduras de la matriz, no.

## 2. Árbol de nodos ejecutados (8 nodos, 23 ejecuciones del banco, todas `--interno`; detalle y reglas previas en `PREREGISTRO.md`)
| Nodo | Qué prueba | AsCast | Q980_0h | Q980_9h | Media | Veredicto según regla escrita antes |
|---|---|---|---|---|---|---|
| B (referencia) | bosque por píxel, rasgos por rango | 15,95 | 10,53 | 15,41 | 13,96 | |
| **N1** | suavizado sigma 4 px; umbral en el punto medio entre los 2 modos de gris; fuera objetos < 1000 px | **4,18** | **6,73** | **3,65** | **4,85** | CUMPLE (<= 12,96; ninguna peor) |
| D1 | riesgo = profundidad del valle entre modos | | | | P5 p = 0,50 | REFUTADO |
| N2 | robustez: 8 cambios de constante + bse_high | 2,31-6,03 | 6,73-11,85 | 3,39-5,25 | 4,77-6,56 | CUMPLE (todas <= 8) |
| N3 | esfuerzo: 48 cuadrantes de 512 px (B: 16,22) | 4,75 | 6,99 | 10,12 | 7,29 | CUMPLE (<= 8; respaldos 12,5 %) |
| N4 | bosque de B con normalización anclada a los modos, sin rango | 4,53 | 7,30 | 3,53 | 5,12 | NO mejora a N1 (pedía <= 3,85) |
| D2 | riesgo = proporción de gris intermedio | | | | P5 p = 0,70 | REFUTADO |
| N5 | especificidad: N1 sobre SE (se_low / se_high) | 21,5 / 14,6 | 20,8 / 20,5 | 23,8 / 2,8 | 22,02 / 12,64 | Predicción cumplida: solo vale en BSE |
| N6 | ajustes del detector simulados (contraste x0,5; gamma 0,6; 1,6) | 4,15-4,55 | 6,72-6,79 | 3,49-3,65 | 4,79-5,00 | CUMPLE (<= 6,0) |

Lecturas:
- **N1 (DEMOSTRADO en el banco interno):** dispersión predicción/verdad 1,26 (B 0,20), correlación +0,81 (B +0,25). Error con signo por imagen: AsCast +1,9 · -0,1 · +6,2 · +8,6;
  Q980_0h +8,4 · +5,2 · (respaldo) · -1,2; Q980_9h +1,1 · +2,4 · -4,0 · -7,1. Solo usa la vista barata (bse_low), CPU, determinista, 0,05 s por imagen.
- **N4 es la ablación que confirma la causa:** el MISMO bosque pasa de 13,96 a 5,12 cambiando solo la normalización (ancla en los dos modos, sin rango). El clasificador nunca fue el problema.
- **N2:** en 9 de 12 imágenes el error con signo se mueve <= 4,0 pp entre las 9 variantes; excepciones: Q980_9h_Detail_Vilella (+6,7 sin filtro de objetos), Q980_0h_Overview_Vilella
  (pierde el segundo modo con sigma 2) y el caso difícil de abajo. bse_high NO mejora la media (5,89; AsCast sí: 2,31) con 20-33x de coste.
  EXPLORATORIO: con base sin sesgo, el filtro de objetos ayuda a las tres muestras, también a AsCast (sin filtro 5,33 · 8,20 · 5,25 -> con filtro 4,18 · 6,73 · 3,65).
- **Caso difícil reconocido (1 de 12): Q980_0h_Overview_Nital**, matriz con DOS niveles de gris (tres picos). N1 avisa "sin segundo modo" y cae a la media de entrenamiento (0,6 o 23,5 pp
  según la muestra de entrenamiento). Es frágil: -17,7 con sigma 2, +32,5 con valle 0,9 y **+30,0 con bse_high, sin aviso**: más dwell lo vuelve seguro y erróneo.
- **N3:** donde encuentra dos modos (42 de 48 cuadrantes) N1 da 3,84 pp y correlación 0,97; en los 6 sin segundo modo, 31,4 pp (5 son campos casi sin carburo, verdad 0,00-0,06).
  La primera ejecución dio 16,16 por un fallo mío de programación (polaridad con NaN), corregido y declarado; no cambia las 12 imágenes.

## 3. DECIDIR: qué hay y qué no
- Regla estructural (EXPLORATORIA, no validable con senal.py: 1 caso): aceptar si hay dos modos, abstenerse si no. De las filas de N1: cobertura 0,917, MAE aceptadas 4,26 (media de muestras, como el banco)
  (AsCast 4,18 · Q980_0h 4,96 con cobertura 0,75 · Q980_9h 3,65). Código: `candidatos/raiz_n1_politica.py` (NO ejecutado en el banco; cifras derivadas).
- Señales graduadas: D1 y D2 refutadas (van 47+ sin confirmar). Motivo probable: el residuo de N1 es de convenio de borde y manchas de matriz, que no se ven en el histograma.
- Pedir bse_high no está justificado por estos datos (ver N2).

## 4. Qué limita ahora a N1 (análisis, `raiz/borde.txt`, `figuras/a_zoom_reference_vs_n1_boundaries.png`)
- AsCast Overview (+6,2 y +8,6): cerco oscuro alrededor de cada carburo que N1 incluye y la referencia no (FP 6,4-8,8 %, FN 0,2-0,3 %); equivale a ~6 px de borde.
- Q980_9h Overview (-4,0 y -7,1): la referencia incluye un halo más claro y carburos finos que N1 no toma (recall de N1 0,13-0,34 en referencia de radio < 16 px en templadas).
- Q980_0h Detail (+8,4 y +5,2): manchas oscuras de la matriz casi tan oscuras como el carburo; bse_high no lo arregla (+8,8 y +4,5).
- Sensibilidad: 0,2-1,8 pp por píxel de desplazamiento del borde; los residuos mayores equivalen a 3,5-12 px, más que una tolerancia de anotación de +-2 px.

## 5. Caminos NUEVOS descubiertos (no probados salvo indicación)
1. **Confirmar N1 congelado en imágenes nuevas** (otras regiones, 5 y 20 kV, otros microscopios). Potencial: decide si N1 sustituye a B. Aquí no pude: Zenodo devolvió 403 a esta red.
2. Matriz de varios niveles (Q980_0h): regla "carburo = fase más oscura; umbral al modo siguiente". Requiere modelar el surco negro: su pico (0,03-0,13 del más alto) queda
   pegado al del carburo minoritario (0,16-0,17). Potencial: quitar el único fallo catastrófico y quizá las manchas de Q980_0h_Detail_Nital (pico intermedio en 123). Riesgo: ajustar a 1-2 imágenes.
3. Campos de una sola fase (cuadrantes): decidir 0 o 1 por textura o por contexto de un campo mayor; hoy se abstiene.
4. Definir el mensurando en el borde (surco dentro o fuera) y entregar intervalo [núcleo, núcleo + cerco] en vez de un número. Potencial alto para el jurado (significado físico).
5. Dos escalas: modos a sigma 4 y borde a sigma 2 o mediana que preserve bordes. Indicio exploratorio de N2: AsCast 2,84 con sigma 2 y 2,31 con bse_high. Ganancia esperable ~0,3-1 pp.
6. Normalización anclada a fases para CUALQUIER modelo aprendido (U-Net anclado, sin probar). N4 sugiere poca ganancia sobre N1.
7. Acuerdo N1(bse_low) frente a N1(bse_high) como aviso del caso de tres niveles (post-hoc, 1 caso, coste 20-33x). 8. Regla de la palanca (fracción por gris medio entre modos) como segunda medida.
Descartados por análisis, sin ejecutar: veto de objetos por rugosidad (las manchas de Q980_0h no se separan por gris a escala de objeto y miden lo mismo que los carburos pequeños).

## 6. Mejor nodo y cómo repetirlo
N1: `python trabajo-3.19/harness.py trabajo-3.19/candidatos/raiz_n1.py --interno --salida raiz/res_n1` (sin variables de entorno; ~10 s; debe dar 4,85 · 4,18 / 6,73 / 3,65).
Variantes N2/N5/N6: variables `N1_SIGMA`, `N1_SIGMA_H`, `N1_VALLE`, `N1_MIN_PX`, `N1_VISTA`, `N1_CONTRASTE`, `N1_GAMMA`. N3: `python raiz/hacer_cuadrantes.py` y `--datos raiz/datos_q`.
N4: `candidatos/raiz_n4.py`; D2: `candidatos/raiz_d2.py`. Análisis: `raiz/cachear.py B|U1`, `raiz/analisis_a.py`, `raiz/analisis_b.py`, `raiz/borde.py`, `raiz/figuras_a.py`, `raiz/zoom.py`.
Figuras: `figuras/summary_pred_vs_reference.png`, `error_cost_coverage.png`, `n1_histograms_modes.png`, `a_fp_fn_maps_*.png` (4), `a_recall_by_thickness.png`, `a_zoom_reference_vs_n1_boundaries.png`.

## 7. Qué invertir en las próximas horas
1. (30 min, lo primero) N1 congelado sobre las imágenes extra que ya tiene el proyecto, con regla escrita antes (p. ej. MAE <= 8 y tasa de respaldos). Si se confirma: N1 + abstención
   estructural pasa a ser el método; la prueba apartada, UNA vez y declarada posterior. Por aritmética (N1 no entrena; el respaldo usa la media de 2 muestras) daría ~4,9; NO ejecutado.
2. Contar la historia física en el resumen: B = umbral de cuantil (figura resumen, panel izquierdo), ablación N4, caso de tres niveles donde más dwell engaña.
3. Si sobra tiempo: camino 4 (intervalo por convenio de borde) antes que el 2. No invertir en: más señales graduadas de riesgo, SE con esta regla, clasificadores mayores, bse_high.

## 8. Lo que no sé
- Si N1 se sostiene fuera de estas 12 imágenes: las 3 muestras están todas en el banco interno, las 24 filas son 12 imágenes contadas dos veces (N1 no entrena) y diseñé N1 después de ver
  las 12 con su máscara superpuesta. No hay ninguna imagen independiente en este resultado.
- Si con otros voltajes o microscopios sigue habiendo dos modos de gris separables (N6 solo simula brillo, contraste y gamma; no ruido, deriva ni otro contraste de fases).
- Con qué frecuencia aparecen matrices de varios niveles o campos de una fase en el conjunto completo (aquí 1 de 12 y 6 de 48 cuadrantes).
- Cuánto del residuo de 4-8 pp es error de N1 y cuánto convenio de la máscara: las referencias son aproximadas y no son coherentes entre Detail y Overview.
- Si la regla estructural de abstención es una señal real: descansa en 1 imagen (y en cuadrantes de las mismas imágenes).
