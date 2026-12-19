# DELIBERACIÓN — pendientes de TrustSEM (consejero independiente, 17 dic ~14:50)

**Veredicto global.** Ningún pendiente puede cambiar hoy las conclusiones centrales (B confirmatorio pero débil; N1 exploratorio; el dwell no compra exactitud; ninguna señal de autonomía). Lo máximo que cambian es una frase o una celda de la tabla. Recomiendo como mucho **3 ejecuciones de CPU (~15 min en total)** y el resto del tiempo a la entrega.
**Qué hice.** Solo lectura y dos comprobaciones aritméticas de segundos sobre CSV guardados (marcadas "aritmética mía"). No ejecuté ningún experimento. `MATRIZ_I3.md` y `AUDITORIA_CLAUDE.md` aparecieron en `contexto2/` cuando ya había redactado; los leí después y no cambian ningún veredicto (el punto 7 está ajustado a la matriz).
**Sesgo declarado.** N1 y varios pendientes vienen de un agente de mi misma familia de modelo, y mi hipótesis anterior (H-SC = E1) quedó refutada por su propia regla. Lo doy por bien refutado.
**Leyenda.** [D] demostrado sobre estos datos · [E] exploratorio · [H] hipótesis · [?] desconocido. FP/FN = riesgo de falso positivo / falso negativo. INT = banco interno (12 imágenes).

## 1. Política de N1 en el banco (`raiz_n1_politica.py`: aceptar si hay dos modos, abstenerse si no)
- **Valor científico:** nulo como conocimiento nuevo. N1 es determinista y no entrena, así que el resultado ya está fijado: cobertura 0,917, aceptadas 4,20, erróneas 45,5 % (aritmética mía, coincide con `ESTADO.md`).
- **Relevancia:** media. Da el punto de N1 en la gráfica error–coste–cobertura en el formato oficial del banco (`resumen.json`), en vez de una cifra "derivada".
- **Evidencia:** es la bandera H-A en formato de política. Se abstiene en 1 imagen de 12; casi la mitad de lo aceptado supera 5 pp.
- **FP:** alto en la presentación. La ganancia frente a B (13,96) viene del estimador, no de la decisión de parar; la decisión descansa en n = 1. **FN:** ninguno.
- **Coste:** 15 s de CPU.
- **Si sale como se espera:** no cambia nada. **Si difiere de 4,20 / 0,917:** hay un error en el código o en la derivación, y eso sí importa.
- **La rama "pedir otra vista" no hay que ejecutarla.** La única región sin modos pasa a +30,0 pp con dwell alto y con dos modos limpios. La política de tres decisiones con N1 daría MAE 6,35, peor que aceptar todo (4,85). Sirve como ejemplo de "vista extra dañina".
- **Veredicto: EJECUTAR** (15 s, dentro del bloque del punto 2), rotulada "structural rule, n = 1 abstention, not validated".

## 2. Robustez de N1 a sus ocho constantes (Fable: 4,77–6,56; nadie lo reprodujo)
- **Valor científico:** medio. N1 es el hallazgo físico titular y esa cifra figura como "C según Fable".
- **Relevancia:** alta para "robustez de la solución", que es criterio del jurado.
- **Evidencia:** solo el informe de Fable. Incluye sus propias excepciones (Q980_0h_Overview_Vilella pierde el segundo modo con sigma 2; el campo de tres niveles va de −17,7 a +32,5 según la constante).
- **FP:** es robustez sobre las mismas 12 imágenes con que se diseñó la regla, así que solo prueba "no es un filo de navaja aquí". **FN:** bajo (código determinista).
- **Coste:** ~9 corridas × 15 s ≈ 3 min de CPU.
- **Si reproduce:** la frase pasa a "reproducida". **Si no:** hay que retirar "robusta a sus constantes" y dar el rango real.
- **Condiciones:** solo INT, sin elegir la mejor variante, y publicar el rango completo con el caso frágil. No extender a las 277 imágenes: 9 variantes ahí invitan a seleccionar.
- **Veredicto: EJECUTAR.**

## 3. Reproducción de N4 (bosque con normalización anclada en los modos; 5,12 INT)
- **Valor científico:** medio-alto para el diagnóstico. Es la ablación que sostiene "el cuello era el nivel/normalización, no el clasificador".
- **Relevancia:** alta para "explicar qué demuestra la evidencia".
- **Evidencia:** una corrida de Fable. Dos objeciones:
  - N4 no cambia solo la normalización: inyecta la detección de modos de N1 y su reserva. Demuestra "con el ancla de N1, un bosque iguala a la regla", no "la normalización por sí sola".
  - Precedente adverso: N6c (bosque + canal anclado) dio 10,59 INT y 12,92 en las 277, refutado.
- **FP:** medio (solo INT). **FN:** bajo (semilla fija).
- **Coste:** ~3 min de CPU.
- **Si reproduce:** se puede citar como "consistent with", nunca "confirms the cause". **Si no:** la frase de la ablación sale del PDF.
- **Veredicto: EJECUTAR solo si el PDF cita la ablación; si no la cita, DESCARTAR.** N4 en las 277 imágenes: RESERVAR.

## 4. D2 (Fable), D2d, D3 (conformal) y D4 (abstención por muestra)
- **Valor científico:** bajo. D2 (p = 0,70), D2d (p = 0,245) y D3 (p = 0,28) son nulos declarados por sus autores; D4 es descriptivo con n = 3. **Relevancia:** solo para el recuento honesto de señales.
- **FP:** ninguno (no se afirma nada). **FN:** existe, porque con 24 filas la potencia es mínima, pero reproducir no lo arregla.
- **Coste:** D2 15 s; D2d y D3 necesitan GPU, ~10–20 min.
- **Si se reproducen los nulos:** nada cambia. **Si alguno "pasara":** tampoco se podría confirmar hoy (precedentes S9 y D1).
- **Veredicto: DESCARTAR** la reproducción. Citarlos como "reported by agent, not reproduced" y contarlos en la multiplicidad. **D4: RESERVAR** (exige muestras nuevas).

## 5. Control N2 (pesos al azar, 1 semilla) y TTA (2 de 3 semillas)
- **Valor científico:** bajo hoy. N2 separa arquitectura de preentrenamiento (9,96 frente a 8,20; 1 semilla de control). El TTA está confundido: el control trivial "fracción predicha baja = riesgo" pasa 3 de 3.
- **Relevancia:** la red no es el método entregado ni el hallazgo titular.
- **FP:** alto para TTA. **FN:** alto para N2 (ruido de semilla ~1,2 pp frente a una diferencia de 1,8).
- **Coste:** 8–10 min de GPU por semilla, más auditoría.
- **Si salieran bien:** se podría decir "el preentrenamiento ayuda", y nadie lo necesita. **Si fallan:** nada cambia.
- **Veredicto: DESCARTAR.** En el texto: "architecture vs pre-training not separated (one control seed)" y no mencionar TTA como señal.

## 6. U-Net + MicroNet sobre las 277 imágenes BSE (hoy 8,12 solo INT)
- **Valor científico:** medio. Es la misma prueba que tumbó a N6c. Además la red falla AsCast-Nital por −45 a −50 pp en todas las semillas.
- **Relevancia:** media. Fila 13 de las cifras congeladas, no entregada.
- **FP:** si se cita 8,12 sin esta prueba se repite el error de N6c. **FN:** una sola semilla no decide (no determinismo en GPU).
- **Coste:** ≥ 15–20 min de GPU por semilla (estimación mía, no medida: se entrena con 2 muestras, régimen nuevo); 3 semillas ≈ 1 h más revisión.
- **Si aguanta (≤ ~9):** "un modelo con forma transfiere algo". **Si cae (≥ 12):** refuerza "lo anclado sin entrenar es más robusto". En ambos casos cambia una frase secundaria.
- **Veredicto: RESERVAR.** Obligatorio hoy: junto a 8,12 escribir "internal bench only; the analogous learned gain (N6c) did not survive the 277 images".

## 7. Caminos parciales de I3 (lo no reproducido por el coordinador)
- **Regla general:** reproducir solo lo que el PDF cite como número. Todo lo demás va como "agent-reported, not reproduced". Según la matriz, sin reproducir están: N4, N2, N3, N5, N6 y D2 (Fable); FDA, N2b/c, N6b y N7b (MiMo); N2-control y TTA (Sonnet+Fable); D2d, D3 y D4 (DeepSeek).
- **Entran gratis en el bloque del punto 2** (variables de entorno, 15 s cada una): N5 (N1 sobre SE, 22,0 / 12,6), N6 (contraste/gamma simulados, 4,79–5,00) y `bse_high` (5,89).
- **N3 (48 cuadrantes):** ya superado por E2 (teselas). **Intermedios de MiMo:** nulos, y su mejor nodo (N6c) ya está reproducido y refutado en las 277. No repetir ninguno.
- **Veredicto: EJECUTAR solo N5/N6/bse_high dentro del bloque 2; DESCARTAR el resto.**

## 8. Otras investigaciones que podrían cambiar conclusiones
- **B frente a N1 en las 114 teselas — EJECUTAR** (~5–10 min de CPU).
  - Es el hueco más visible: la fila 11 compara N1 (7,79) con la media (17,84), no con el método entregado. Son píxeles que nadie usó para diseñar nada.
  - Regla a escribir antes: mismas teselas, B entrenado con las 2 muestras de entrenamiento (recortes oficiales), congelado. Se informa macro y por muestra; "N1 mejor" exige macro menor y ≥ 2 de 3 muestras.
  - Si B ≈ N1 (previo mío ~10–15 %), el titular "N1 sigue la fracción donde B no" se debilita de verdad. Si B ≈ 14–17, se completa la fila.
  - FP: las teselas no son independientes (11 campos, 2 cuadros por campo). FN: teselas de 512 px penalizan a ambos.
- **kV como acción — sin ejecución; añadir una línea** [E] (aritmética mía sobre `robustez_n1`, 92 pares del mismo campo, microscopio y dwell).
  - N1 a 10 kV 6,43 → 20 kV 5,46; oráculo de elegir kV 3,21, es decir un techo de **3,22 pp** frente a 1,33 del dwell. 20 kV gana en 64 % de los pares y en 11 de 12 campos de media.
  - Cae en la banda "ambigua" (2–4 pp) del criterio de H-C. No es ejecutable en el replay (10 kV fijo) y no se sabe con qué kV se anotó la máscara [?].
  - Decir "oracle headroom of changing kV exceeds that of dwell; not a policy".
- **Filtros de N1 en µm — RESERVAR**, y declarar el límite. Píxel de 74 frente a 13,5 nm: los 1000 px de tamaño mínimo equivalen a ~5,5 frente a ~0,18 µm². Redefinirlos hoy sería reajustar N1 tras ver los datos, sin nada con qué confirmarlo. Indicio de que no rompe: N1 a 10–20 kV da 4,23 pp en Detail y 5,79 en Overview (aritmética mía).
- **Dosis y metadatos — RESERVAR.** Solo cabría una descripción, y ataque y dwell están confundidos en el starter.
- **SE como acción y política de coste con N1 — DESCARTAR.** Lo primero lo cierran N5 (22,0 / 12,6), S1 (15,28) y Otsu-SE (28,4); lo segundo está predeterminado por aritmética (punto 1).
- **Señales físicas sobre N1 no ejecutadas** (estabilidad al sigma, acuerdo N1 bajo/alto, tamaños de objeto) — **DESCARTAR hoy, RESERVAR** para muestras nuevas.
  - Con 12 campos (≤ 4 por muestra) ninguna señal dentro de muestra puede confirmarse hoy: un "pasa" sería inconfirmable y un "falla" sería otro nulo.
  - El acuerdo bajo/alto cuesta 20–33× por un aviso. Separación y solape de modos ya tienen parientes refutados (D1-valle p = 0,50; D2 p = 0,70).
  - En el PDF debe decir "not executed", no "refuted".
- **Lo más importante que nadie listó** (redacción y aritmética, sin ejecutar nada):
  - **Muestreo espacial.** AsCast da 45,4 % en el recorte y 32,4 % a campo completo; AsCast Detail Nital pasa de 62,0 a 30,4. La variación entre zonas del mismo campo (13–32 pp) supera la tolerancia y todo lo que compra el dwell. [H] La "otra observación" con sentido físico sería otro campo, no más dwell. Una línea de límites, con la desviación entre teselas por campo sacada de `e2_teselas.csv` (segundos).
  - **Enmarcar el sistema entregado.** Con `accept = True` siempre, 9 de 12 paradas son erróneas en la prueba apartada, y una constante entre 23,5 % y 40,0 % iguala a B. La frase confirmatoria debe ser estrecha: "menor error que los cinco controles del starter al coste mínimo; n = 3".

## Top-3 por valor/hora (máximo 3 ejecuciones, todas CPU, regla escrita antes de correr)
1. **Bloque N1 (≈ 4 min):** política en el banco + 8 constantes + N5/N6/bse_high. Convierte dos cifras "derivadas / según Fable" en reproducidas. Sin seleccionar variantes.
2. **B frente a N1 en las 114 teselas (≈ 5–10 min):** la única ejecución con alguna probabilidad de cambiar una conclusión.
3. **N4 en INT (≈ 3 min):** solo si el PDF cita la ablación, redactada como "consistent with".

A esto se suman dos líneas de aritmética sin ejecución (techo del kV; dispersión entre teselas). Después, parar.

## En qué NO perder tiempo
- Más señales de riesgo o más semillas; cualquier trabajo en GPU hoy (U-Net en las 277, N2, TTA, D2d, D3, DINOv2, SAM).
- Reproducir nulos (D2, D3) o volver sobre I1, I2, D1, S9.
- Variantes nuevas de N1 (regla para matriz de tres niveles, filtros en µm, dos escalas).
- La prueba apartada: N1 daría ≈ 4,9 por construcción.
- Extender análisis de sensibilidad a las 277 imágenes.

## Crítica a cifras del propio proyecto (corregir en el texto, sin ejecutar nada)
- **E2 "cumple por la media macro":** el criterio era ambiguo y se lee a favor después de ver el dato. Lo honesto es "parcial: mejor que la media en las 3 muestras; AsCast 12,37 > 8".
- **Criterio "de la reserva" de E2:** es circular, igual que H-A. Compara la media en teselas sin modos con N1 en otras teselas.
- **Fila 16 (oráculos 59 / 69 / 76 / 90 de 136):** retrospectivos; inflan lo que parece alcanzable. No ponerlos en la gráfica de políticas.
- **Política de N1:** "cobertura 0,92, error 4,2" esconde que el 45,5 % de lo aceptado supera 5 pp y que se abstiene en n = 1.
- **Fila 13 (red 8,12):** sin la nota del punto 6 repite el patrón de N6c.
- **"> 50 señales":** varias son informes de agentes sin reproducir (D2, D2d, D3, TTA) y otras nunca se ejecutaron. Separar "refutadas y reproducidas", "refutadas según el agente" y "no ejecutadas".
