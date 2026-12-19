# TrustSEM · Decisión de inversión científica, 17 de diciembre

**Recomiendo dos auditorías sobre resultados guardados y, si cabe en 30 minutos, una sola comparación adicional: B frente a N1 en las teselas E2.** Reservar al menos seis de las siete horas para la entrega. La GPU libre no resuelve la escasez de muestras.

**Alcance.** Solo lectura y aritmética descriptiva. Faltan `contexto2/MATRIZ_I3.md` y `contexto2/AUDITORIA_CLAUDE.md` en esta copia. Reconstruyo I3 con `contexto2/ESTADO.md`, los cuatro informes, el prerregistro, el código y las filas disponibles. Tampoco está `e2_teselas.csv`: cito E2 según lo documentado.
Fuentes abreviadas: C = `contexto2/CIFRAS_CONGELADAS.md` (número de fila de la tabla); P = `contexto2/PREREGISTRO-AUTONOMIA.md`; F, D, S, M = `contexto2/informes/RESULTADO_{fable,deepseek,sonnet_fable,mimo}.md` (líneas). R = `trabajo-3.19/resultados/`.
**[C]** comprobado en registros o por aritmética; **[E]** exploratorio; **[H]** hipótesis; **[?]** desconocido. Solo la corrida apartada estaba congelada como prueba final, tampoco independiente. Tres muestras, 12 campos: 24 filas internas (INT), 277 imágenes y 114 teselas no multiplican las réplicas; E2 cubre 11 campos.
MAE = error absoluto medio en puntos porcentuales (pp); error de parada = aceptar con error >5 pp. Macro = igual peso por muestra; agrupado = igual peso por fila. B = bosque; N1 = regla de dos modos; «red» = U-Net con MicroNet, salvo donde se indica otra. BSE = electrones retrodispersados; baja/alta = tiempo por píxel corto/largo. P5 permuta el riesgo dentro de muestra. FP/FN = riesgo de concluir que algo funciona sin ser cierto / pasar por alto una utilidad real.
En cada punto: **valor → relevancia → evidencia → FP/FN → coste → éxito/fallo → veredicto**. Minutos estimados para trabajo futuro, incluidos preparación y revisión salvo indicación; CPU = procesador, GPU = tarjeta gráfica. EJECUTAR es recomendación al equipo.

## 1. Política de N1

**1. Repetir en el banco.** Valor científico mínimo, técnico moderado → aceptación/abstención a coste bajo, sin acción de pedir → [C] `raiz_n1_politica.py:7–14` solo cambia `accept` según `risk<1`; `candidatos/raiz_n1_fable.py:23–30,65–74` devuelve 1 en reserva, ≤0,8 con modos en la configuración fijada. INT: 22/24 aceptadas, un único campo rechazado dos veces; MAE 4,20 agrupado, 4,26 macro; erróneas 10/22=45,5 % agrupado, **47,2 % macro** y 10/24 del total (`R/raiz_n1_interno/filas.csv`).
FP: presentar equivalencia como validación; FN: omitir un fallo de integración → CPU 15 s + 5–10 min → coincide: solo certifica ejecución; difiere: revisar importación y agregación. Aquí importa `raiz_n1`, pero solo consta `raiz_n1_fable.py`; también afecta a N4 y D2.
**DESCARTAR** la repetición científica. Si se distribuye esa clase, exigir una prueba técnica de carga en la revisión de entrega. Llamarla política de dos acciones; N1 original acepta incluso la reserva.

## 2. Sensibilidad de N1

**2. Reproducir variantes.** Valor medio → robustez de la medida y de la abstención → [E] F:25–44,70–71 distingue N2 (ocho cambios y BSE alta, 4,77–6,56; 0h hasta 11,85), N5 (detector SE) y N6 (contraste y gamma, 4,79–5,00). No son ocho constantes independientes. En 0h Overview Nital la alta llega a +30 pp sin aviso.
FP: elegir variante y esconder cambios de reserva tras la media; FN: confundir una imagen extrema con inestabilidad universal → CPU ~2–4 min de cálculo, 15–25 min con inventario exacto → éxito: sensibilidad local reproducible; fallo: retirar el intervalo, no el 4,85 reproducido.
**RESERVAR** la serie completa para después. El resultado real a 5 kV (17,77; C10) limita más la afirmación de robustez que las perturbaciones simuladas. No reconstruir valores ausentes por tanteo.

## 3. Bosque N4 de Fable

**3. Reproducción.** Valor medio-alto para mecanismo → medir, no decidir → [E] 5,12 frente a 13,96 B y 4,85 N1; no alcanza su meta 3,85 (F:29,37). `raiz_n4.py:22–38,48–62` quita el rango, ancla y recorta intensidades, omite imágenes sin modos al entrenar y usa reserva al inferir. No aísla una causa.
FP: atribuir todo a normalización; FN: descartar el anclaje porque no gana a N1 → CPU 5–15 min → éxito: otra implementación alcanza bajo error interno; fallo: retirar la cifra y la atribución, no cambia la decisión de adquisición.
**RESERVAR** para una comparación controlada con idénticas regiones de entrenamiento y reservas. Reproducir el número hoy no probaría el mecanismo.

## 4. Señales de Fable y DeepSeek

**4a. D2 Fable.** Valor bajo → ordenar errores de N1 → [E] gris intermedio entre modos (`raiz_d2.py:11–18`), P5 p=0,70; profundidad del valle p=0,50 (F:26,30). FP: variantes correlacionadas; FN: pocos campos difíciles → CPU 3–5 min → éxito técnico ratifica el negativo; discrepancia obliga a revisar versión, no confirma señal.
**DESCARTAR**: volver a calcular un riesgo determinista en las mismas filas no aporta contraste nuevo.

**4b. D2d.** Valor bajo → abstención con la U-Net pequeña de DeepSeek → interpreto D2d como D2 de DeepSeek, única variante documentada: cambio de área entre umbrales 0,3 y 0,7, P5 p=0,245 (D:38–39). FP: selección por semilla; FN: red inestable → GPU ~10–20 min por semilla sin predicciones conservadas → éxito: señal candidata; fallo: mismo cierre.
**DESCARTAR**: un nuevo entrenamiento no resolvería la transferencia. Si D2d significa otra variante, su evidencia es desconocida.

**4c. D3.** Valor alto a largo plazo → intervalos de predicción conformal (calibrados mediante errores de referencia) → [E] D:41–43, cuatro regiones de una muestra, P5 p=0,280. FP: prometer cobertura sin intercambiabilidad; FN: P5 mide ordenación, no cobertura → GPU ~20–60 min si requiere reajustes; coste principal: nuevas muestras → éxito: mejor orden interno; fallo: no refuta el método conformal general.
**RESERVAR** para calibración y evaluación entre muestras independientes, con anchura y cobertura como criterios propios.

**4d. D4.** Valor descriptivo → abstención por muestra → [E] D:45–47, AsCast riesgo 0,34–0,40, error 22–26. FP: reconocer identidad; FN: ocultar regiones buenas → CPU <5 min con filas → éxito: separa estas tres muestras; fallo: pierde incluso esa descripción.
**DESCARTAR** como política del reto: usar otras regiones de prueba para decidir una está prohibido aquí. Una advertencia por muestra requeriría otro protocolo.

## 5. Controles de la red

**5a. N2 aleatorio.** Valor medio → atribuir mejora al preentrenamiento → [E] S:22,44,71: 9,96 en una semilla vs 7,23 emparejada y 8,20 media. Además de los pesos cambia la tasa de aprendizaje del codificador de 10⁻⁴ a 10⁻³ (`n1_unet_micronet.py:16–17,93`). FP: atribución confundida; FN: entrenamiento desde cero insuficiente → GPU 25–60 min con semillas emparejadas → éxito: apoyaría una ventaja bajo entrenamiento comparable; fallo: retirar atribución, no el 8,12 observado.
**RESERVAR**: replicar el control original conserva la confusión y no modifica la política.

**5b. N4/TTA.** Valor bajo → riesgo por dispersión al transformar la imagen durante inferencia → [E] S:47–55, 24 transformaciones, P5 0,012/0,153/0,027; exigía tres de tres. Fracción baja pasa tres veces, pero se eligió después. FP: multiplicidad y dependencia de la fracción; FN: variabilidad de red → GPU 25–40 min sin modelos guardados → éxito: estabilidad interna, aún faltaría ventaja sobre la fracción; fallo: mantiene el veredicto.
**DESCARTAR** la repetición: no sustituir la semilla desfavorable ni seleccionar el control retrospectivo.

## 6. Red MicroNet en 277 BSE

**6. Extensión.** Valor alto entre experimentos pendientes → medir transferencia de condiciones, no confianza → [E] C13 y S:30–41: 8,12 INT reproducido, errores AsCast-Nital de 45–50 en un entrenamiento. Los 19,82 de D1 corresponden a otra red. [?] Rendimiento MicroNet en 277.
FP: escoger semilla o mezclar condiciones y tamaños de entrenamiento; FN: un ajuste no determinista → GPU ~30–60 min para tres semillas más 20–40 min de integración y auditoría; estimación incierta → éxito frente a B y N1 por muestra: cambiaría qué estimador investigar; fallo: limitaría la red a INT. Ninguno valida autonomía.
**RESERVAR**: exige protocolo comparable al de robustez, más de la hora protegida y control de solapamiento con datos oficiales. Nada de reabrir la prueba apartada.

## 7. I3 parcial y cifras publicables

**7a. Completar todas las reproducciones.** Valor marginal bajo → trazabilidad → [E] M:20–31,70–72 y P:43–56: N6c 10,59 INT, 12,92 en 277; adaptación de estilo 16,23; N7b p=0,33. D1 ya contrastada, +2,88 pp respecto al azar, p=0,058 (P:19–24). DINOv2 interrumpido y SAM sin iniciar (S:9,82–83), no negativos.
FP: más intentos selectivos; FN: abandonar arquitecturas poco exploradas → CPU 20–60 min y GPU >60 min para ampliar ramas → éxito: cambiaría antecedentes secundarios; fallo: sin cambio central.
**DESCARTAR** la reproducción indiscriminada. Registrar qué se reprodujo, qué solo informó su autor y qué quedó sin resultado. Las lagunas individualizadas están en 2–6.

**7b. Auditar la tabla congelada.** Valor muy alto → evita afirmaciones erróneas ante el jurado → [C] C7 es posterior, no confirmatoria; C9 usa 4,20 agrupado; C15 también agrupa pares; C17 distingue bien 14,34 agrupado de 13,46 macro. C18 dice «confirmadas» aunque fallaron: cotejar U1, S9 y D1 (`contexto/02_experimentos.md:74–75,101,130–131`) y decir «sometidas a confirmación» sin contar hasta verificar.
FP: coherencia editorial aparente con denominadores distintos; FN: eliminar un resultado real por redondeo → CPU segundos + 10–15 min → éxito: cifras trazables; fallo: retirar solo afirmaciones no conciliadas.
**EJECUTAR**: priorizar protocolo, denominador y coste por punto en gráfico, PDF, README y cuaderno. La referencia B acepta todo; su ambigüedad no está validada (`CIFRAS_CONGELADAS.md:31`). No asociar p=0,67 al MAE macro ni cobrar la alta aislada (10,49 M) como si incluyera la baja (10,91 M en total; C3).

## 8. Oportunidades con efecto en las conclusiones

**8a. N1: separar abstención de detección de errores.** Valor máximo → coste, cobertura y ambas tasas desde la primera vista → [C/E] `R/robustez_n1/filas.csv`: en **136 bajas** acepta 100, MAE agrupado 7,49, errores 41/100 y 41/136; macro 7,47, 40,6 % y 30,0 %. Las 277 mezclan bajas y altas: 222 aceptadas y 8,42 agrupado no describen una política de entrada barata.
**Hallazgo:** la distancia mínima entre la media de reserva y las cuatro referencias de cada muestra es 5,075 / 6,104 / 11,107 pp (AsCast / 0h / 9h). Dadas esas medias y referencias, **ninguna reserva podía acertar** aquí: 55/55 fallan, incluidas 36 bajas. Rechazarlas conserva los 59 aciertos baratos; no demuestra que la bandera reconozca errores de segmentación. En INT una de dos reservas sí acertó (0,58 pp; `R/raiz_n1_interno/filas.csv:4,24`).
FP: inferir fiabilidad de esa coincidencia, sensible incluso a 0,075 pp; FN: ignorar el valor de evitar la sustitución → CPU segundos + 10 min → si una abstención cuesta a y un error 1, ventaja agrupada sobre aceptar toda baja = `36(1−a)/136`; favorable si a<1, nula si a=1, adversa si a>1. Coste de imagen idéntico.
**EJECUTAR** el cierre descriptivo en la tabla y el gráfico, etiquetado exploratorio. No convertir la comparación en nueva prueba H-A ni reajustar 5 pp.

**8b. B frente a N1 en E2.** Valor alto → comparar medición a igual coste y cobertura → [E] P:62–71: 7,79 vs **media de entrenamiento** 17,84; falta B. AsCast 12,37. Se usaron 22 cuadros y 42/42/30 teselas, no un cuadro por campo. FP: tratar teselas como réplicas o cambiar recortes; FN: B normaliza por tesela y el contexto de 512 px difiere.
CPU estimada 3–8 min + 15–20 de preparación → fijar antes B sin cambios, entrenamiento con las otras dos muestras, mismas 114 coordenadas y máscaras, N1 con reserva, cobertura total. Éxito: N1 menor MAE macro y por cada muestra reforzaría ventaja espacial frente al método entregado; fallo o mezcla: limitar a ventaja frente a constante o a muestras concretas.
**EJECUTAR** solo si existen las coordenadas y el procedimiento E2 reproducible en el proyecto principal; cancelar a los 30 min. Es posterior y no confirma transferencia a campos nuevos.

**8c. Filtros en micrómetros.** Valor físico alto → medir a escala comparable → [C/H] C22: 1000 píxeles representan ~5,48 vs 0,18 µm² a 74 vs 13,5 nm. FP: escoger tamaño por resultados; FN: confundir resolución con convención de máscara → CPU 20–45 min más referencia física → éxito: apoya dependencia de escala; fallo: no basta cambiar unidades.
**RESERVAR** hasta fijar escala con criterio metalográfico independiente.

**8d. Voltaje, dosis y metadatos.** Valor alto de interpretación → distinguir cambio de contraste de cambio físico → [C] C20: entre 92 pares 10/20 kV, solo 78 tienen modos en ambas; baja la estimación en 66/78, caída media 4,38 pp, misma referencia. FP: decir que cambia el mensurando; FN: omitir posible sesgo del detector → CPU 5 min para documentar; dosis real requiere instrumentación → éxito futuro: cuantificar coste y efecto; fallo: queda asociación.
**RESERVAR** cambios de voltaje o dosis como acciones, fuera del menú oficial. Corregir C20 dentro de 7b. El tiempo por píxel es un coste comparativo.

**8e. SE como acción.** Valor potencial alto → pedir contraste de electrones secundarios → [E] F:31, N1 en SE baja/alta 22,02/12,64; esas medias no excluyen rescates. FP: elegir retrospectivamente detector; FN: descartar complementariedad por media → CPU 15–40 min con pares recuperables → éxito: margen adicional a coste comparable; fallo: limita solo esas salidas.
**RESERVAR** para comparar rescates y daños a presupuesto igual con selector prospectivo. La cota BSE de 1,03–1,33 pp no cubre SE.

**8f. Más señales y compra selectiva N1.** Valor actual bajo → pedir o abstenerse → [E] C16: 59 aciertos baratos, 69 eligiendo vista con etiquetas; H-A +0,89 no cumple y H-B no se autorizó por criterio (P:31–39). Solape, estabilidad al suavizado, tamaños y acuerdo entre vistas no están validados. FP: multiplicidad; FN: ignorar rescates concentrados → CPU 10–40 min → éxito: candidato para datos nuevos; fallo: no descarta toda adquisición.
**DESCARTAR** otra búsqueda aquí: el acuerdo con la alta solo se observa después de pagarla. No reabrir H-B ni usar el oráculo para elegir regiones.

## Top 3 por valor/hora y corte
1. **8a · 10 min:** llevar a la entrega el resultado de las bajas y la explicación de las reservas.
2. **7b · 15 min:** conciliar controles, costes, agregación y alcance antes de exportar.
3. **8b · ≤30 min:** único cálculo experimental futuro recomendado, condicionado a datos y tiempo. Si falta algo, cerrar con dos.

**No perder tiempo** en otra semilla favorable, ocho variantes sin inventario, nuevas señales sobre los mismos campos, GPU por estar libre ni repetir la prueba apartada. Prioridad final: PDF, README, cuaderno y vídeo coherentes y reproducibles.
