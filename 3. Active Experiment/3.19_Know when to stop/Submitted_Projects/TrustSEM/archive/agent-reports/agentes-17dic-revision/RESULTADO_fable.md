# RESULTADO — Autonomía e interpretación física (revisión externa independiente, 17 dic 2026)

**Alcance.** Solo resultados guardados: aritmética con numpy/scipy sobre los CSV de `trabajo-3.19/resultados/`. No entrené, no usé GPU, no abrí imágenes, no toqué `--externo` ni el código principal. Todo se reproduce con `python3 figuras/auditoria_autonomia.py` (imprime los bloques A–F citados abajo y genera `figuras/fig_autonomia_fisica.png`).
**Leyenda.** [D] demostrado = aritmética reproducible sobre estos datos (no generaliza: n = 3 muestras, 12 campos; las 277 imágenes son esos 12 campos repetidos) · [E] exploratorio (post-hoc, puede estar confundido) · [H]/[inferido] hipótesis física no probada · [?] desconocido. *Dwell* = tiempo del haz por píxel · *fallback*/bandera = N1 no encuentra dos modos de gris y devuelve la media de entrenamiento · *BSE* = electrones retrodispersados · pp = puntos porcentuales.

## 0. Lo esencial
1. La palanca física que mueve la exactitud es el **kV, no el dwell**. N1 mide a 10–20 kV (pendiente ≈ 1 frente a la verdad) y a 5 kV es peor que no mirar. B hereda el nivel de sus muestras de entrenamiento y comprime la variación (pendiente dentro de muestra 0,28).
2. Con B, el "beneficio" de la vista cara **se comporta como un desplazamiento sistemático de ~2 pp** cuyo efecto depende del SIGNO del sesgo previo. Eso explicaría por qué mejora 6 regiones y empeora 6, por qué el techo es ≈ 1 pp y por qué ninguna señal de imagen lo predice.
3. Lo único que el dwell alto compra es **poder medir** (recupera los dos modos), no medir mejor.
4. Cuatro lecturas de los negativos (H-A, I1b, I2, "falla en silencio") están mal planteadas o mal redactadas (§2). Ninguna cambia un veredicto, pero sí frases del PDF.
5. No encuentro una contribución positiva adicional y defendible en autonomía (aceptar/pedir/abstenerse). La contribución defendible es la explicación mecanística de los negativos.

## 1. Hallazgos respaldados por evidencia
**1.1 N1 depende del kV; B copia el nivel de entrenamiento** [D] (bloque A; `robustez_n1/filas.csv`, `robustez/filas.csv`). Sobre las MISMAS imágenes con dos modos:

| kV | n | N1 | constante | B | N1 < constante | dentro de 5 pp | Pearson agrupado pred–verdad N1 / B | pendiente agrupada N1 / B |
|---|---|---|---|---|---|---|---|---|
| 5 | 50 | 20,10 | 12,60 | 10,07 | 36 % | 20 % | 0,50 / −0,41 | 1,33 / −0,17 |
| 10 | 84 | 5,50 | 14,34 | 11,23 | 75 % | 57 % | 0,88 / −0,16 | 1,05 / −0,06 |
| 20 | 88 | 4,56 | 14,07 | 12,34 | 97 % | 78 % | 0,82 / −0,20 | 0,84 / −0,09 |

- Cuidado con las columnas agrupadas: al dejar una muestra fuera, la constante sola ya da Pearson −0,76 con la verdad (10 kV), así que el signo negativo de B es en buena parte aritmética. Centrando por muestra (12 campos, 10–20 kV): N1 r = 0,84 y pendiente 0,77; B r = 0,69 y pendiente 0,28. B ordena los campos pero sigue ~un cuarto de la variación real, y su "robustez al kV" (12,1 / 11,5 / 12,7) es en gran parte esa compresión. A 5 kV ninguno sigue nada (N1 r = 0,09; B −0,06).
- N1 a 10–20 kV aún deja 32 % de las imágenes con dos modos por encima de 5 pp y 8 % por encima de 10 pp, concentradas en 4 campos (Q980_0h Nital Overview +, AsCast Nital Detail − a 20 kV, AsCast Vilella +). Solo 6 de 12 campos tienen MAE ≤ 5 pp.

**1.2 El fallo a 5 kV no es un mecanismo único** [D cifras / inferido física]. Con dos modos, el sesgo con signo es +25,8 pp en Vilella (n = 19) y −5,4 en Nital (n = 31); por microscopio: Helios +11 a +14, VEGA ≈ 0, Zeiss −10,9; la bandera va de 21 % (Helios NanoLab) a 65 % (Zeiss).
- [inferido] El alcance de Kanaya–Okayama en Fe es ≈ 0,16 / 0,50 / 1,60 µm a 5 / 10 / 20 kV (calculado por mí): a 5 kV la señal BSE sale de decenas de nm, es decir, película y relieve del ataque. Y el contraste composicional es débil: η ≈ 0,279 (Fe) frente a ≈ 0,245–0,253 (M7C3), ≈ 9–12 % (fórmula de Reuter, mezcla por masa).
- Consecuencia: a 5 kV hay dos modos, pero no son las dos fases. La bimodalidad es condición necesaria, no suficiente.

**1.3 La fracción aparente deriva con el kV en proporción a la densidad de borde** [D cifras / E patrón / inferido causa] (bloque B, panel b).
- De 10 a 20 kV, en pares del mismo campo, microscopio y dwell, la fracción de N1 baja −4,4 pp de media (85 % de 78 pares; 10 de 12 campos, prueba de signos p = 0,039; los 4 microscopios, de −3,7 a −6,2).
- La deriva por campo sigue la anchura del intervalo de I2, que es un proxy de la longitud de borde: Pearson −0,83, Spearman −0,69 (p = 0,013, 12 campos). AsCast −5,8 a −10,4; Q980_9h −1,5 a +0,4. El patrón está agrupado por muestra (n efectivo ≈ 3): no es una ley.
- [inferido] Al crecer el volumen de interacción, los bordes y las láminas finas de carburo se vuelven semitransparentes y el área oscura encoge.
- Implicación: una sola máscara por campo (Zenodo: "12 máscaras se propagan a las 777 imágenes") no puede ser la verdad a todos los kV. Hay un suelo de definición de ~4–5 pp, del orden de la tolerancia.

**1.4 Qué hace el dwell alto con N1** [D] (136 pares, bloque D):

| bandera (bajo → alto) | n | error bajo → alto | parte del techo de 1,33 pp |
|---|---|---|---|
| dos modos → dos modos | 100 | 7,49 → 7,57 | 0,62 |
| sin modos → dos modos | 17 | 14,06 → 18,45 | 0,71 |
| sin modos → sin modos | 19 (16 a 5 kV) | 16,02 → 16,02 | 0,00 |

- Cuando ambas vistas miden (10–20 kV, n = 80), la fracción cambia 1,46 pp de media en valor absoluto, con mediana −0,02. [inferido] La fracción integra ~10⁶ píxeles y N1 suaviza con σ = 4 px, así que el ruido de disparo ya está promediado; el error que queda es sistemático y el dwell no lo toca.
- El dwell alto baja la bandera de 13 % a 3 % a 10–20 kV. De los 12 pares con bandera en dwell bajo, 9 recuperan dos modos: 5 mejoran ≥ 5 pp (quedan en 0,6–7,1 pp), 1 empeora (5,1 → 10,2) y 3 saltan a +30–35 pp. Esos 3 son el mismo campo, Q980_0h Nital Overview. A 5 kV recuperan 8 de 24 y el error sube de 14,7 a 23,0.
- **Declaración:** esta tabla usa los mismos datos que H-B, que el equipo decidió no ejecutar por regla. La calculé porque el encargo pide analizar los 136 pares. Es post-hoc y descriptiva. Leída con el criterio de H-B no pasa: recupera 75 %, pero el error no baja de media (13,47 → 14,38), con 12 pares de 7 campos.

**1.5 Con B, la vista cara es un desplazamiento y su ganancia sigue el signo del sesgo previo** [D cifras / E mecanismo] (bloque E, panel c).

| protocolo | desplazamiento alto − bajo | corr(ganancia, sesgo de la barata) | gana si la barata infraestima | gana si sobreestima |
|---|---|---|---|---|
| bosque congelado, 136 pares | +2,20 pp (sube en 79 %; 11 de 12 campos) | −0,59 | 67 % | 17 % |
| bosque reentrenado por vista, 24 filas internas | −1,54 pp | +0,60 | 3 de 11 | 12 de 13 |

- El signo del desplazamiento se invierte entre protocolos, y con él qué muestras "mejoran". Coincide con la prueba apartada (bosque por vista): empeora AsCast, que infraestima (14,85 → 17,04), y mejoran las dos templadas, que sobreestiman.
- El techo sale por aritmética: P(ganar) × |desplazamiento| = 0,38 × 2,75 = 1,05 pp, frente a 1,03 observado.
- [E→H] El beneficio depende del signo del error, y eso exige conocer la verdad. Por eso no es predecible desde la imagen, lo que es coherente con las >45 señales fallidas y con que la puerta del starter no supere al azar.

## 2. Errores encontrados (código, cifras, interpretación)
1. **H-A es circular** (`autonomia_hc_ha.py` L44–53; `robustez_n1.py` L23). Las filas con bandera llevan el error de la constante, no el de N1. El p < 0,001 prueba que N1 mide mejor que la media de entrenamiento, no que la bandera detecte errores. En esas 15 filas B también falla (15,41; constante 16,92). Además la bandera a 10–20 kV depende del instrumento y del dwell: 8 de 15 son Zeiss, 12 de 15 son dwell bajo y 5 de 15 son un solo campo. Citarla como "fracción no medible (8 %)", sin p.
2. **"A 5 kV falla en silencio: 20,10 vs 14,85"** (`ESTADO.md` L4; `PREREGISTRO-AUTONOMIA.md` L38) compara N1 en 50 imágenes con la constante en otras 40. Sobre las mismas 50 imágenes: N1 20,10, constante 12,60, B 10,07. La conclusión se refuerza, pero la cifra citada no es la comparación correcta.
3. **Lectura de I2** (`PREREGISTRO-AUTONOMIA.md` L17; `02_experimentos.md` L128). El veredicto (refutada, 26 %) se mantiene. La lectura "la verdad queda fuera en el mismo sentido, sobre todo Q980_9h (0 %): sesgo de nivel, no borde" no se sostiene (bloque C):
   - A 10–20 kV Q980_9h es la muestra con MENOR error de N1 (3,67 pp) y falla por los dos lados (47 % por debajo, 53 % por encima). Su 0 % sale de que el intervalo es estrecho (3,0 pp frente a 9,2 en AsCast: carburos gruesos, poco borde). La cobertura está contada sobre 222 imágenes que son 12 campos; por campo va de 100 % a 0 %.
   - El error de N1 equivale a un corrimiento uniforme de borde de 4,4 px de mediana (p75 6,5; p90 10,6), del orden del convenio Detail/Overview que midió Fable (3,5–12 px). I2 no separa "nivel" de "borde > 3 px".
4. **I1(b) premia no medir** (`autonomia_i1_i2.py` L35–38). En las filas con fallback N1 es la media de entrenamiento, que casi coincide con B: desacuerdo 2,7 pp frente a 16,0. Entran 54 de las 55 entre las "aceptadas". El p = 0,004 y el "4,37" no son interpretables. Además B es casi constante por muestra, así que |B − N1| mide la distancia al nivel de entrenamiento, no un desacuerdo entre físicas. El veredicto (refutada por (a)) no cambia.
5. **N1 acepta lo que no midió** (`candidatos/raiz_n1_fable.py` L72–73: `accept: True` con la media). En el banco interno las 2 filas con fallback son la misma imagen y dan 0,58 y 23,55 pp solo según qué muestra pone la media. El 4,85 las incluye; sin ellas es 4,20. Como N1 no entrena, 24 filas son 12 mediciones: 6 de 11 medidas quedan dentro de 5 pp y 1 no es medible.
6. **El criterio de dos modos no es invariante a brillo/contraste** (`raiz_n1_fable.py` L10 `SEP_MIN = 10` niveles absolutos; L18–19 histograma de 8 bits con σ = 3 niveles). [inferido] La bandera mezcla la física con el ajuste de ganancia del detector, coherente con 17 % en Zeiss frente a 2 % en Helios NanoLab a 10–20 kV. Declararlo como límite, no tocar el código ahora.
7. **Coste "25×"**: en el replay es 33,3× para Nital (0,3 µs) y 20× para Vilella (0,5 µs) (`claude_code_decide_interno/filas.csv`: 314 572,8 / 524 288 / 10 485 760). Escribir "20–33× (≈ 25× de media)". La curva de H-C usa 25 uniforme (`autonomia_hc_ha.py` L16). Menores: L34 imprime "277 pares" con n = 136; el docstring de L17 no coincide con L24.
8. **H-C(b) con B**: el bosque "congelado" se entrenó con recortes de 10 kV (`PREREGISTRO-AUTONOMIA.md` L45) y se aplica a dwell alto. "El dwell alto es peor con B (12,39 vs 11,88)" mezcla cambio de dominio. La comparación limpia es la interna (13,96 → 13,20) y la apartada (11,82 → 11,13). [?] `robustez.py` no está en mi copia: no pude verificar con qué vista se entrenó.
9. **Política de 3 decisiones** (`claude_code_decide.py` L44–49). La puerta "dos tonos" es sensata para un medidor por umbral, pero está acoplada a B, cuyo error es de nivel. En AsCast acepta directo 6 de 8 filas con error de 6 a 36 pp. De 14 vistas caras pedidas, 11 acaban en abstención. L49 devuelve el riesgo de la vista barata aunque decida con la cara.
10. **Peso de "B 11,82 < 14,26"**: es el único número confirmatorio, y corresponde a un estimador que copia el nivel (pendiente dentro de muestra 0,28). El Pearson −0,31 de la apartada no debe citarse como "B no mide": es en buena parte artefacto de dejar una muestra fuera (§1.1). D1: la medida U-Net erra 19,82 pp, más que B en esas mismas imágenes (14,75); aun con p ≤ 0,05 las aceptadas quedarían en 13,6 pp, sin utilidad práctica.

## 3. Oportunidades científicas desaprovechadas
- **El kV como variable de adquisición.** Es lo único que mueve la exactitud (N1: de 17,8 a 5,5–6,5 pp), pero el replay del reto fija 10 kV y la política solo puede comprar dwell. Vale como recomendación al microscopista, no como resultado de la política.
- **Metadatos gratuitos y previos a aceptar.** El CSV de Zenodo trae tamaño de píxel, corriente de haz y distancia de trabajo. Nunca se usó la dosis por píxel ni el borde en nm (I2 usó ±3 px fijos con aumentos de 500× a 20 000×).
- **Píxeles no usados del mismo cuadro.** Según `index.json` el recorte de 1024² es solo el 18–30 % de cada cuadro original. El resto permitiría confirmar N1 en área nueva (no en muestras nuevas) sin tocar la prueba apartada.
- **Máscaras multiclase.** Zenodo distingue hasta 7 clases, incluidos carburos secundarios y martensita. Permiten separar error de masa y error de borde, que es una extensión oficial del reto.
- **Dos piezas de comunicación ya disponibles:** la gráfica predicho–verdad por campo (panel a) dice "N1 sigue la fracción, B se queda en su nivel de entrenamiento" mejor que cualquier MAE, y §1.5 responde a la pregunta abierta del enunciado sobre por qué la puerta de calidad no supera al azar.

## 4. Afirmaciones defendibles ante un jurado (siempre con "n = 3 muestras, 12 campos, exploratorio")
1. A 10–20 kV una regla física sin entrenamiento sigue la fracción de carburo entre campos (r ≈ 0,85, pendiente ≈ 1; MAE 5,0 pp donde mide; 8 % no medible). Un clasificador de píxeles aprendido hereda el nivel de sus muestras de entrenamiento y comprime la variación (pendiente dentro de muestra 0,28 frente a 0,77).
2. A 5 kV la misma regla es peor que una constante (20,1 frente a 12,6 pp) aunque encuentre dos modos: la bimodalidad no garantiza que los modos sean las fases.
3. Un dwell 20–33× mayor cambia la fracción ~1,5 pp y no reduce el error. Sí reduce los casos no medibles de 13 % a 3 %. El techo oracular de pedir esa vista es ≈ 1–1,3 pp.
4. Con el estimador aprendido, que la vista cara "ayude" sigue el signo del sesgo previo (r ≈ ±0,6 según el protocolo), no una propiedad visible de la imagen. Es coherente con que no fuera predecible.
5. La fracción medida deriva ~4 pp entre 10 y 20 kV en campos con mucho borde: el mensurando depende de la adquisición, y la tolerancia de 5 pp está al nivel de esa dependencia.
6. Registro honesto: >45 señales, I1, I2, S9 y la política no pasaron; D1 quedó en p = 0,058 sobre una medida peor que B.

## 5. Afirmaciones a evitar
- "N1 avisa cuando no puede medir" o "la bandera detecta errores, p < 0,001": es circular (§2.1) y a 5 kV es falso.
- "El residuo de N1 es sesgo de nivel, no borde" y "Q980_9h es donde peor va el intervalo" (§2.3); "el desacuerdo B–N1 funciona en 277 imágenes (p = 0,004)" y el "4,37" (§2.4).
- "N1 = 4,85 pp en 24 filas" sin decir que son 12 mediciones, que una es fallback y que se diseñó viendo esas imágenes.
- "B es robusto al kV" y, en el otro extremo, "B no mide" o "B anticorrelaciona con la verdad" (§1.1); "la vista cara ayuda en la mitad de las regiones" (ver §1.5).
- "25×" a secas; "autonomía", "adaptive acquisition", "generaliza".
- Presentar como causa demostrada la película de ataque, el volumen de interacción, las varillas de AsCast o los carburos secundarios: todo eso es [inferido]. Tampoco "20 kV es mejor": es más cercano a ESTA máscara, y no se sabe con qué kV se anotó [?].

## 6. Recomendaciones concretas para la entrega
- **PDF, primera línea:** las afirmaciones 1 y 3 de §4 con cifras y "n = 3 specimens, 12 fields, exploratory" pegado. Método principal validado: B (11,82 frente a 14,26, único confirmatorio), con la advertencia de que copia el nivel (pendiente dentro de muestra 0,28). N1 como hallazgo físico exploratorio.
- **Figuras:** la de error–coste–cobertura con los 5 controles (obligatoria) y los paneles (a) y (c) de `figuras/fig_autonomia_fisica.png`. El (b) solo si cabe, etiquetado "exploratory".
- **Ejemplos que pide el enunciado**, tomados de los CSV. Error con confianza (y vista extra dañina): Q980_0h Nital Overview, Helios NanoLab 10 kV, dwell alto, N1 da 51,8 % frente a 21,8 % con dos modos (+30 pp); con B, AsCast Detail Nital, 27,6 % frente a 62,0 %. Vista extra útil: Q980_9h Vilella Detail, VEGA 20 kV, de no medible a 1,9 pp; AsCast Vilella Detail, Zeiss 10 kV, de no medible (constante 18,3) a 7,0 pp.
- **Recuadro "regla para el operador"** (rotulada "rule of thumb, not validated"): (1) BSE ≥ 10 kV; (2) si no hay dos modos, un único intento con más dwell, y si sigue sin modos, abstenerse; (3) no comprar dwell para mejorar una medición ya aceptada; (4) informar siempre el kV junto a la fracción.
- **README y notebook:** tabla de protocolos (apartada / interno / 277 imágenes) con una línea que diga que no se mezclan; límites conocidos (N1 devuelve `accept=True` en fallback; criterio de modos dependiente de la ganancia; máscara única por campo); una celda que ejecute `auditoria_autonomia.py` para que el jurado reproduzca las tablas sin GPU.
- **Video (2 min):** problema (15 s) → "el modelo aprendido copia el nivel de entrenamiento", panel a (25 s) → la regla de dos modos y dónde se rompe, 5 kV (30 s) → "saber cuándo parar": el dwell no compra exactitud y por qué, panel c (35 s) → límites y regla del operador (15 s).
- **Corregir antes de congelar:** las frases de §2.1–2.4 en `ESTADO.md`, en los preregistros (añadir nota, no reescribir) y en el `SUMMARY_EN.md` público.

## 7. Hipótesis nueva (propuesta, NO ejecutada)
**H-SC — el exceso de N1 en la muestra templada es un desajuste de mensurando, no ruido.**
- **Hipótesis:** el contraste BSE no separa el carburo eutéctico de las clases oscuras no eutécticas (carburos secundarios, "martensita revenida + carburos secundarios"). N1 mide la fase oscura total y la máscara solo el eutéctico.
- **Prueba** (sin entrenar ni ajustar nada, CPU): con las máscaras multiclase de los 12 campos, calcular f_eut (la verdad actual) y f_osc (eutéctico + clases oscuras). Comparar con las predicciones YA guardadas de N1 a 10–20 kV con dos modos.
- **Éxito:** en los 4 campos de Q980_0h el sesgo con signo frente a f_osc queda en ±3 pp y |sesgo| baja ≥ 50 % donde hoy supera 5 pp (hoy +5,4 / +14,7 / +5,6 / −1,2). AsCast, que no tiene esas clases, es el control negativo: cambio < 1 pp.
- **Refutación:** f_osc − f_eut < 2 pp en Q980_0h Nital Overview, o reducción < 25 %.
- **Coste y previo:** 20–30 min si las máscaras multiclase están en el ZIP local (riesgo: que no existan para todos los campos). Previo de éxito ~35–45 %; la alternativa es borde o relieve de ataque (§2.3).
- **Qué cambia:** una frase del PDF. Pasa de "falla en matriz moteada" a un enunciado físico con control, o lo deja como [?]. Usa etiquetas de los 12 campos solo para diagnosticar; hay que declararlo. No es un método ni mejora ninguna cifra.

No propongo nada más. Un intervalo con borde escalado en nm sería una variante de I2, ya refutada. Evaluar el kV como acción cae fuera del replay del reto, y las medias guardadas ya dicen que de 10 a 20 kV se gana ≈ 1 pp.

## 8. Límites de esta revisión
- Todo lo de §1 es post-hoc sobre datos ya vistos por el proyecto, y la física de §1.2–1.4 no está comprobada con imágenes ni con simulación.
- No verifiqué `robustez.py` ni `datos_extra.py` (no están en la copia) ni las cifras de la prueba apartada (no hay CSV). Internet: solo la ficha de Zenodo del dataset.
- Reejecuté `autonomia_hc_ha.py` y `autonomia_i1_i2.py` sin `--i2` (solo leen CSV) y reproducen las cifras de `ESTADO.md`. Archivos creados: este, `figuras/auditoria_autonomia.py` y `figuras/fig_autonomia_fisica.png`. Nada más modificado.
