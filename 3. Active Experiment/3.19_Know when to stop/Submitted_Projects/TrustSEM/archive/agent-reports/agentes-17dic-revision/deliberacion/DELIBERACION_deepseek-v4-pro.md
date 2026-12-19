# DELIBERACIÓN — pendientes de TrustSEM (17 dic ~14:50; sin experimentos)

Contexto vinculante: quedan ~7 h para la meta interna y la entrega (PDF, README, notebook, video) no puede sacrificarse. Lo entregado es B (11,82 pp, prueba apartada congelada, C). Todo lo demás es exploratorio (E) o refutado (R). Las 277 imágenes y 114 teselas son los MISMOS 12 campos: ninguna cifra nueva de ellas convierte a N1 ni a la U-Net en "demostrado", porque el tope es de datos (n=3 muestras, 12 campos), no de ejecuciones.

---

## 1. Política N1 (`raiz_n1_politica.py`)
- Valor científico: bajo. Es la bandera H-A en formato política; la bandera ya está declarada **circular** (marca "N1 no puede medir", no un error de N1) y **falla a 5 kV**.
- Relevancia: media (da una cobertura/error formales), pero no responde aceptar/pedir/abstenerse con una señal validada.
- Evidencia existente: cifras ya derivadas de filas guardadas — INT cobertura 0,917 / aceptadas 4,20 / erróneas 45,5 %; 277: 0,801 / 8,42 / 42,8 %. Verificado por mí sobre `raiz_n1_interno` y `robustez_n1` (coincide).
- Riesgo FP/FN: alto FP si se presenta como política de confianza; FN nulo (no hay nada que perder).
- Tiempo: 15 s CPU en el banco. Conclusión: ejecutarla solo añade el formato oficial de coste; no cambia NADA.
- **Veredicto: DESCARTAR.** Los números ya existen y ejecutar solo maquilla una señal no validada.

## 2. Robustez de N1 a sus 8 constantes (N2 de Fable)
- Valor: medio. Respalda "N1 no está afinado a las 12 imágenes" (mitiga su principal tacha: diseñado viendo los datos).
- Evidencia: Fable da 4,77–6,56 pp (todas ≤ 8); nadie lo reprodujo.
- Riesgo FP: bajo; FN: si falla, solo rebaja un método que de todos modos es exploratorio.
- Tiempo: ~2 min CPU (9 variantes).
- Conclusión: éxito → refuerza el hallazgo exploratorio; falla → lo debilita un punto, sin tocar la entrega.
- **Veredicto: EJECUTAR (barato), pero solo si no roba tiempo a la entrega.**

## 3. Reproducción de N4 (bosque anclado a los modos, 5,12 pp)
- Valor: **ALTO**. Es la ablación que sostiene la tesis central del proyecto: "el cuello de botella es el NIVEL/normalización, no el clasificador ni la forma".
- Evidencia: Fable 5,12 (B 13,96 cambiando solo la normalización); NO reproducido por el coordinador (laguna I3).
- Riesgo FP: bajo; FN: si no reproduce, cae un pilar del argumento — por eso hay que verificarlo.
- Tiempo: ~10 min CPU (bosque, 6 entrenamientos).
- Conclusión: éxito → se defiende ante el jurado la causalidad; falla → hay que suavizar el mensaje central.
- **Veredicto: EJECUTAR.** Mayor valor por hora disponible.

## 4. D2, D2d, D3 (conformal), D4 (abstención por muestra)
- Valor: bajo. D2 (estabilidad umbral) R p=0,245; D2d p=0,70; D3 R p=0,280; D4 descriptivo (n=3, sin p). Coherentes con "ninguna señal sobrevive".
- Riesgo: nulo; no añaden información nueva.
- **Veredicto: DESCARTAR.** Reproducir refutaciones es gastar minutos sin cambiar una sola frase.

## 5. Control N2 (pesos al azar) y TTA (N4 de Sonnet+Fable)
- Valor: bajo. N2 con 1 semilla no demuestra la ganancia del preentrenamiento; TTA ya fracasó (2 de 3). La U-Net sigue con fallo catastrófico AsCast-Nital y NO es el método entregado.
- Riesgo: añadir semillas de N2 y TTA no cambia ni la entrega ni el mensaje.
- **Veredicto: DESCARTAR** (o RESERVAR solo N2+2 semillas si sobrara tiempo, que no lo habrá).

## 6. U-Net (MicroNet) sobre las 277 imágenes BSE
- Valor: medio. Es el mejor método aprendido (8,12 interno). La pregunta es si transfiere a otras condiciones.
- Evidencia: N6c (10,59 interno) **colapsó** a 12,92 en 277 (R). Lo esperable es que la U-Net repita ese patrón (aprende el nivel de la muestra de entrenamiento).
- Riesgo: FP bajo (resultado esperado = refuerzo del diagnóstico); FN bajo. Coste GPU ~30–60 min (3–6 entrenamientos), no determinista.
- Conclusión: éxito (≤8) → cambiaría la lectura del "aprendido no transfiere" (sorprendente); falla → refuerza lo ya probado con N6c. En ambos casos NO altera lo entregado.
- **Veredicto: RESERVAR.** Solo si la entrega está asegurada y sobra GPU; no justifica arriesgar el plazo.

## 7. Caminos parciales de I3 (no reproducidos por el coordinador)
- Es la suma de 2, 3, 4 y 5. La única pieza con valor real es **N4** (ítem 3). El resto es auditoría de refutaciones.
- **Veredicto: ejecutar solo 3; descartar el resto.**

## 8. Otras ideas que de verdad podrían cambiar conclusiones
- **"Filtros en µm":** CIFRAS_CONGELADAS #22 ya lo captura (píxel 74 nm Overview vs 13,5 nm Detail). No es un experimento, es un argumento de "significado físico" para el jurado: recalcarlo en el PDF, no ejecutar nada.
- **kV o SE como acción:** imposible en el replay (solo ofrece bse_low/bse_high/se_low/se_high). SE ya refutado (N5, 22 pp). kV es metadato, no acción. **DESCARTAR.**
- **Comparar B con N1 en las teselas:** E2 ya midió N1 (7,79); B en teselas exige reentrenar B. Tangencial. **DESCARTAR.**
- **Lo más valioso NO es un experimento:** el hallazgo #7 de CIFRAS_CONGELADAS (una constante entre 23,5 % y 40 % iguala a B) es el argumento más demoledor y ya está medido. Invertir en contarlo, no en correr más.

---

## Top-3 por valor/hora (máximo 3 ejecuciones)
1. **Reproducir N4** (ablación nivel-vs-clasificador): CPU ~10 min, respalda la tesis central. EJECUTAR.
2. **Reproducir robustez de N1 a 8 constantes**: CPU ~2 min, mitiga "diseñado viendo los datos". EJECUTAR si no estorba.
3. **(Condicional) U-Net en 277 BSE**: GPU, solo si la entrega está congelada; resultado esperado refuerza a N6c. RESERVAR.

## En qué NO perder tiempo
- Reproducir D2/D2d/D3/D4, N2-semanas, TTA (refutaciones o descriptivos que no cambian nada).
- Ejecutar `raiz_n1_politica.py` en el banco (cifras ya derivadas; bandera circular).
- Cualquier señal de riesgo nueva (50+ refutadas; comparaciones múltiples las matan).
- SE/kV como acción, B en teselas, filtros en µm como experimento.
- **Toda la hora restante debe ir a la entrega**, no a la exploración.

## Juicio global (independiente del director)
Ningún pendiente puede elevar N1 o la U-Net de "exploratorio" a "demostrado": el límite es de datos (3 muestras, 12 campos), no de cómputo. Lo que sí puede cambiar una frase del PDF es la **causalidad del diagnóstico** (N4) y la **honestidad sobre N1** (robustez de constantes). El mensaje más fuerte que tenemos (B ≈ una constante; el dwell caro no compra exactitud; ninguna señal de autonomía sobrevive) ya está medido y congelado. La decisión racional es: dos reproducciones baratas de CPU, congelar, y dedicar el resto a entregar bien.
