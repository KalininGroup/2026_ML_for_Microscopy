# GUION — vídeo 2:00 — reto 3.19 "Know when to stop"
Idioma del vídeo: inglés sencillo. Traducción al español bajo cada línea (subtítulo).
Narradores: **P1** (abre y cierra · visión general) · **P2** (problema y señales de parada) · **P3** (cifras y límites).
Cada escena indica figura y quién narra. Duración total: 120 s. Sin música fuerte; sin gráficos animados que oculten cifras.
**Actualizado el 17 dic** con los resultados externos de `submission/SUMMARY_EN.md` (la versión del 16 dic decía que el externo no se había corrido y citaba 14,00 / 13,20 / 15,36, que eran cifras internas). Los huecos `[FILL]` se rellenan al congelar los resultados. Mismo texto que `archive/contributions/ErikaCA99/ronda2/storyboard.md` (ahí está la tabla tiempo · imagen · voz y la lista de archivos de imagen).

---

## Escena 1 — 0:00–0:14 (14 s) · P1 · Figura 1
**Figura 1:** recorte SEM real BSE de AsCast Detail Nital (`fig_video_AsCast_Detail_Nital_bse_high.png`); después el mismo recorte con el contorno de la máscara experta (`..._bse_high_outline.png`) que aparece poco a poco. Leyenda: "Cast iron, BSE image. Outline = expert carbide mask."
- EN: This is high-chromium cast iron under an electron microscope. The grey regions are hard carbides. We want the fraction of the image that is carbide, and we want to know when that number can be trusted.
- ES: Esta es una fundición de hierro con alto cromo bajo un microscopio electrónico. Las zonas grises son carburos duros. Queremos la fracción de la imagen que es carburo, y queremos saber cuándo ese número es de fiar.

## Escena 2 — 0:14–0:29 (15 s) · P2 · Figura 2
**Figura 2:** par BSE low / BSE high de Q980_9h_AC_Overview_Vilella (`fig_video_Q980_9h_AC_Overview_Vilella_bse_low.png` y `_bse_high.png`), con las etiquetas "cheap view" y "expensive view, about 25x cost". Texto pequeño: "12 regions, 3 specimens".
- EN: We have twelve regions from three specimens. Each has a cheap view and an expensive view that costs about twenty-five times more. For every region the system must accept its measurement, ask for another view, or flag the result.
- ES: Tenemos doce regiones de tres especímenes. Cada una tiene una vista barata y una vista cara que cuesta unas veinticinco veces más. Para cada región, el sistema debe aceptar su medición, pedir otra vista o marcar el resultado.

## Escena 3 — 0:29–0:48 (19 s) · P3 · Figura 3
**Figura 3:** `submission/fig1_error_cost_coverage.png`, panel A (error contra coste, evaluación externa), resaltando tres puntos: media de entrenamiento, vista barata, vista cara. Leyenda: "Train on 2 specimens, test on the 3rd; not independent of development."
- EN: Training on two specimens and testing on the third, the cheap view has an average error of [FILL: 11.8] percentage points. Guessing the training mean gives 14.3. The expensive view reaches [FILL: 11.1], at twenty-five times the cost. The gain is small and the error is still large.
- ES: Entrenando con dos especímenes y probando con el tercero, la vista barata tiene un error medio de [FILL: 11,8] puntos porcentuales. Adivinar la media de entrenamiento da 14,3. La vista cara llega a [FILL: 11,1], a veinticinco veces el coste. La ganancia es pequeña y el error sigue siendo grande.

## Escena 4 — 0:48–1:07 (19 s) · P1 · Figura 4
**Figura 4:** a la izquierda, `fig_video_AsCast_Detail_Nital_bse_high_outline.png`; a la derecha, texto grande: "true 62.0 %" y "predicted 27.6 %". Después, durante un segundo, `archive/contributions/ErikaCA99/fig_que_falla.png` (panel a).
- EN: Some answers are far off. In this region the true carbide fraction is sixty-two percent. The system predicts twenty-seven point six, and its risk score is not higher than the median. Nine of the twelve held-out answers miss by more than five points.
- ES: Algunas respuestas están muy lejos. En esta región la fracción real de carburo es del sesenta y dos por ciento. El sistema predice veintisiete coma seis, y su puntuación de riesgo no es mayor que la mediana. Nueve de las doce respuestas externas fallan por más de cinco puntos.

## Escena 5 — 1:07–1:27 (20 s) · P2 · Figura 5
**Figura 5:** dos pares lado a lado, recortados de `archive/contributions/ErikaCA99/ronda2/figuras_listas/fig_examples_hits_misses_dwell.png`: izquierda Q980_9h_AC_Overview_Vilella "14.3 → 9.2 pp"; derecha AsCast_Overview_Nital "10.0 → 14.5 pp". Leyenda: "Expensive view: helps here, hurts there."
- EN: Does the expensive view help? Sometimes. In this Q980 region it cuts the error from fourteen point three to nine point two points. In this AsCast region it raises it from ten to fourteen point five. Over the twelve regions it helped in six and hurt in six.
- ES: ¿Ayuda la vista cara? A veces. En esta región de Q980 baja el error de catorce coma tres a nueve coma dos puntos. En esta región de AsCast lo sube de diez a catorce coma cinco. En las doce regiones ayudó en seis y empeoró en seis.

## Escena 6 — 1:27–1:46 (19 s) · P3 · Figura 6
**Figura 6:** diapositiva de texto, una línea cada una: "More than 45 stop signals tried" · "None confirmed on 24 held-back images (same specimens, 5 and 20 kV)" · [FILL: estado de la regla de parada, p. ej. «decision rule: experimental, not validated»].
- EN: Can the system know when to stop? We tried more than forty-five risk signals. The two that looked promising were not confirmed on held-back images of the same specimens. [FILL: final result of the decision rule, if it changes today.]
- ES: ¿Puede el sistema saber cuándo parar? Probamos más de cuarenta y cinco señales de riesgo. Las dos que parecían prometedoras no se confirmaron en imágenes apartadas de los mismos especímenes. [FILL: resultado final de la regla de decisión, si cambia hoy.]

## Escena 7 — 1:46–2:00 (14 s) · P1 · Figura 7
**Figura 7:** montaje de tres recortes con contorno (AsCast, Q980_0h_WC, Q980_9h_AC: `fig_video_*_bse_high_outline.png`). Tarjeta final: "TrustSEM · github.com/IEQ369/TrustSEM · Data: HCCI SEM dataset, Zenodo 10.5281/zenodo.21931379, CC BY 4.0".
- EN: So when should you trust a measurement? Not because a score says so. [FILL: final conclusion, one sentence.] A real stop rule needs testing on new specimens. Until then, abstain or ask for another image.
- ES: Entonces, ¿cuándo fiarse de una medición? No porque una puntuación lo diga. [FILL: conclusión final, una frase.] Una regla de parada de verdad necesita probarse en especímenes nuevos. Hasta entonces, hay que abstenerse o pedir otra imagen.

---

## Huecos [FILL] (rellenar al congelar los resultados, hoy ~16:00)
1. Escena 3: error medio externo con la vista barata (hoy 11,82) y con la vista cara (hoy 11,13), según `submission/SUMMARY_EN.md`.
2. Escena 6: estado final de la regla de decisión (hoy: experimental, no validada).
3. Escena 7: conclusión final en una frase.
4. Si cambia alguna cifra de `SUMMARY_EN.md`, revisar también las escenas 3, 4 y 5.

## Estado epistémico de las cifras del guion
- **Verificado** (de `submission/SUMMARY_EN.md` del 17 dic, y recalculado desde `benchmark/results/externo_B_baja|alta/filas.csv` en las cifras por región; Saúl lo comprobó aparte en `archive/contributions/SaulCr0c0/ronda2/NOTAS.md`): error externo 11,82 (barata) y 11,13 (cara); media de entrenamiento 14,26; coste de la vista cara ≈ 25× (cociente de costes medios; por región 20× en Vilella y 33× en Nital); AsCast Detail Nital: predicho 27,6 %, real 62,0 %, riesgo no mayor que la mediana; Q980 9h Overview Vilella 14,3 → 9,2 pp; AsCast Overview Nital 10,0 → 14,5 pp; la vista cara mejora 6 regiones y empeora 6; 9 de 12 respuestas externas con error > 5 pp; más de 45 señales probadas, dos preregistradas no confirmadas en 24 imágenes apartadas (p = 0,22 y p = 0,53).
- **Inferido:** el reparto de tiempos y la selección de figuras (decisiones de guion). El «≈ 25×» es una redondez del cociente de costes medios.
- **Desconocido:** todo lo marcado [FILL] (pueden cambiar hoy).
- **Cambios respecto a la versión del 16 dic:** se quitaron las cifras internas (14,00 / 13,20, controles 15,36 y puertas R3 13,44 vs 13,51) y la escena de IoU, porque `SUMMARY_EN.md` ya trae el resultado externo; la escena 7 pasó de «externo sin correr» a la conclusión final con hueco. El IoU 0,69 / 0,59 sigue en `SUMMARY_EN.md` por si el equipo quiere recuperar esa escena.
- Ejecuciones del banco en esta tarea: **0**. Fuentes: `submission/SUMMARY_EN.md`, `externo_B_baja|alta/filas.csv`, `archive/contributions/ErikaCA99/ronda2/` (figuras y storyboard).
