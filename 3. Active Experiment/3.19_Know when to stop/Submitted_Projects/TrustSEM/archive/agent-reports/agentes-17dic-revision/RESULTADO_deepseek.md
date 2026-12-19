# Revisión adversarial independiente — autonomía (TrustSEM, reto 3.19)

Revisor: estadística/diseño experimental. Solo he auditado resultados guardados (numpy/scipy sobre CSV) y leído el código; no he entrenado nada ni he corrido la prueba apartada. Cifras clave reproducidas: B barata 13,96 / B cara 13,20 / N1 4,85 (interno); N1 9,80 vs B 12,13 y N6c 12,92 en las 277 BSE; techos H-C 1,30 / 1,03 / 1,33 pp; bandera H-A 0,89 pp (p<0,001). Todas coinciden con `contexto/ESTADO.md`.

## 1. Hallazgos respaldados por evidencia
- **El techo de "pedir otra vista" es <2 pp** y está bien medido. `autonomia_hc_ha.py` (reproducido): oráculo min(barata,cara) = 1,30 pp (interno B), 1,03 pp (B, 136 pares), 1,33 pp (N1). El dwell alto es PEOR en media (B 12,39 vs 11,88; N1 10,11 vs 9,50) y solo gana en 36–38 % de los pares. Conclusión: con estos estimadores y vistas, ninguna política de adquisición puede ganar mucho, porque el propio oráculo no lo hace.
- **Ninguna señal de confianza sobrevive.** I1 (desacuerdo |B−N1|) refutada: interno p=0,935. I2 (intervalo ±3 px) refutada: cobertura 26,1 % (`i2_intervalo/filas.csv`). La política de 3 decisiones no supera al azar (p=0,67). Todo consistente con `PREREGISTRO-*.md`.
- **El mejor método de medición es exploratorio.** N1 (regla física de "dos modos de gris", `candidatos/raiz_n1_fable.py`) da 4,85 pp interno y 9,80 en 277 BSE, pero: se diseñó viendo las 12 imágenes, falla a 5 kV (17,77 pp) y en Q980_0h. No es validado; el propio preregistro lo dice.

## 2. Errores encontrados (archivo y línea)
- **D1: la p=0,058 no es auditable desde los CSV.** El script `confirmacion_d1.py` NO está en esta copia (solo `resultados/confirmacion_d1/filas.csv`, 192 filas). Reimplementando el protocolo preregistrado ("50 % de menor riesgo, permutando dentro de muestra×kV, semillas promediadas") obtengo p entre 0,0002 y 0,084 según cómo se agrupe y promedie; las "aceptadas" me salen 15,4–17,5 pp (no 13,57) y las ganancias por entrenamiento no reproducen +0,30/+5,07/+3,28. **La conclusión "no confirmado" es robusta** (p>0,05 en la mayoría de agregaciones), pero la cifra exacta no es reproducible. Debería citarse solo el rango o publicarse el script.
- **I1(b) permuta solo por muestra, no por muestra×kV** (`autonomia_i1_i2.py:37`). El desacuerdo |B−N1| correlaciona con el error +0,57 a 5 kV pero −0,18 / +0,07 a 10 y 20 kV (verificado). La p=0,004 de las 277 imágenes es sobre todo un efecto de 5 kV, no una señal dentro de condición. No cambia el veredicto (I1 exigía (a) y (b)), pero esa p no debe leerse como evidencia de señal.
- **La puerta "dos tonos" acepta justo las peores filas.** En `claude_code_decide_interno/filas.csv`: aceptadas (13) error 14,34 pp; abstenidas (11) error 11,41 pp. Es peor que "igual al azar": la puerta está ligeramente *anticorrelacionada* con el error. Conviene decirlo tal cual, no como "p=0,67 no detectamos diferencia".
- **Media macro vs. simple.** "N6c 12,92" es media macro por muestra (12,9176); la media simple de las 277 filas es 12,89. Ambas son válidas (el protocolo pide macro), pero ESTADO.md no aclara cuál usa. Mismo patrón en "B 12,13" (macro 12,126 vs simple 12,10). Riesgo bajo, pero un jurado que recompute con media simple verá 0,03–0,05 de diferencia.

## 3. Comparaciones múltiples (mi mayor objeción)
El proyecto ha probado **>45 señales + I1, I2, D1, D2, D3, D4, S9, H-A, H-C ≈ 50–60 test**. Con corrección de Bonferroni:
- D1 (p=0,058) → ajustado ≈ 3 (nada).
- Bandera "sin dos modos" (p<0,001) → ajustado ≈ 0,05–0,06 (borde) y **además es post-hoc**: la bandera se descubrió en el análisis descriptivo de I1 y luego se re-evaluó en H-A. Y su ganancia (0,89 pp) está por debajo de su propio umbral de 1 pp.

Ninguna señal sobrevive a la vez a (a) corrección por multiplicidad, (b) umbral práctico ≥1 pp y (c) no ser post-hoc. Esto refuerza la tesis del equipo, no la debilita: **la autonomía no está demostrada con n=3 muestras y 12 campos**.

## 4. Afirmaciones defendibles ante un jurado
1. B (bosque por píxel) 11,82 pp en la prueba apartada gana a los 5 controles del starter (14,26–15,67) al coste mínimo.
2. La vista de alto dwell (≈25×) **no compra exactitud** con estos estimadores (techo 1,0–1,3 pp, medido con oráculo).
3. El cuello de botella es el **nivel** (fracción) y no la forma ni el clasificador: B predice 0,26–0,48 frente a verdad 0,19–0,62; N6c y B copian el nivel de la muestra de entrenamiento.
4. **>50 señales de duda refutadas con prueba de permutación dentro de muestra** es un resultado negativo honesto y reproducible.
5. "No usar BSE a 5 kV" (N1 17,77 pp) es una recomendación operativa física, defendible.

## 5. Afirmaciones que hay que evitar
- "Autonomía lograda", "uncertainty-aware", "adaptive acquisition": falso con esta evidencia.
- "La bandera avisa cuando no puede medir" como confirmado: es post-hoc, <1 pp, y a 5 kV falla en silencio.
- "D1 sugerente / al borde (p=0,058)": tras corrección por multiplicidad no es nada; decirlo invita a que el jurado cuente las ~55 comparaciones.
- "N1 validado" o "generaliza": mismo campo en otras condiciones, no es independiente.
- "25× el coste" como cifra exacta: el ratio dwell es 20× (Vilella 0,5 µs) a 33× (Nital 0,3 µs) frente a 10 µs; ≈25× es una media razonable, digámoslo como aproximación.

## 6. Recomendaciones para la entrega
- **PDF/notebook:** publicar `confirmacion_d1.py` (o citar la p como rango); unificar la media (macro) y decirlo; presentar la figura error–coste–cobertura con los 5 controles (obligatorio).
- **Enmarcar el negativo como hallazgo:** "el techo oracular de otra vista es 1,0–1,3 pp" es el resultado central de autonomía; la puerta que acepta las peores filas es un ejemplo concreto de parada errónea (lo pide el enunciado).
- **Regla para el operador:** "BSE 10–20 kV para medir con N1; a 5 kV no fiarse" como recomendación, no como señal de confianza.
- **Video:** mismo arco que el PDF: diagnóstico reproducible + resultado negativo bien respaldado; no vender autonomía.

## 7. ¿Hipótesis nueva y decisiva?
No la encuentro. La bandera "sin dos modos a 10–20 kV" es lo más cercano a una señal (marca el 8 % donde N1 cae a la media de entrenamiento), pero ya está refutada como *señal de riesgo* (post-hoc, <1 pp, falla a 5 kV). Lo que sí es defendible es **reencuadrar la entrega**: en vez de "confianza/puerta aprendida" (que falló), presentar "N1 + absténgase cuando no haya dos modos de gris" como una *regla de medición con parada*, no como incertidumbre calibrada. No es una hipótesis nueva comprobable con estos datos: es un cambio de marco. Con n=3 muestras y 12 campos no independientes, no hay experimento que demuestre autonomía; decirlo es la contribución más sólida.
