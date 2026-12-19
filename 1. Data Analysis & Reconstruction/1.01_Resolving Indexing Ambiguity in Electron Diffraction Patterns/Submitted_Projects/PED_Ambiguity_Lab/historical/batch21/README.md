# Step 21 — Red recíproca sensible a la ambigüedad A/C

## Resultado

Se decodificaron y verificaron los 664 TIFF originales, usando exclusivamente los 13,839 centroides aceptados en Step04. Se calcularon 204,363 distancias euclidianas entre esos puntos; **cero spots inventados**. El máximo número genérico de modos linealizados independientes de distancia es 25,843 (suma de 2N-3 por patrón con N>=2), antes de considerar degeneraciones. Los pares no se cuentan como observaciones independientes.

El grafo no incrementó la cobertura global. Cero ambigüedades certificadas, cero HKL nuevos promovidos o exportados.

## Método y controles

1. Se audita cada imagen original y se construye su grafo de distancias. SHA-256 del raw.zip ac28257f95539d1fef58c1e7c920f5e2077ca5de246a128fe7e64f26fb7cf1eb coincide con el manifiesto de Step04. El archivo no se modifica.
2. En los 543 patrones con HKL A/B geométricamente pareados de Step07, se calcula una tabla separada de 27,430 pares con distancia observada y proyecciones archivadas. 24,204 tienen brecha de magnitud recíproca 3D equivalente >0.001 px; 907 conectan dos reflexiones individualmente neutras en distancia radial (|h|=|l| en ambos extremos), y 157 de esas 907 relaciones son sensibles. Es sensibilidad teórica bajo las etiquetas previas, no validación de nuevos HKL.
3. Para comparación condicional, se usan los HKL originales comunes de Step18 en candidatos basales y los de Step07 en patrones provisionales; en candidatos rescatados se utiliza la pareja de Step18 y una semilla Procrustes. Se deduplican spots/HKL, se exigen ocho spots, al menos cinco grupos de órbitas y rango recíproco >=2. De 235 perfiles iniciales, 167 permiten todas las particiones agrupadas necesarias. 497 quedan no evaluables en este protocolo, no son patrones sin spots. Se auditan también los 509 fuera de candidatos previos.
4. Red de distancias: se optimiza la dirección del haz en la base cristalina mediante distancias proyectadas, con ventana de excitación física. La traslación y rotación en el plano no entran en las distancias. Se forma el Jacobiano J de las distancias respecto a los centroides, incluyendo sus errores locales y piso empírico 0.35 px. La covarianza linealizada J J^T es singular porque los pares comparten vértices; se usa una pseudoinversa comprimida con corte de valores singulares del 2% respecto al máximo. La diferencia de SSE de los residuos blanqueados equivale a una correlación con la diferencia A/B prevista, de modo que los modos sensibles contribuyen según su incertidumbre. No se considera cada arista una medida estadísticamente independiente. Este modelo local no captura toda correlación instrumental sistemática.
5. Validación en tres particiones agrupadas de tres folds, con tres particiones adicionales si el cribado inicial pasa, geometría nominal y calibración cross-fit de Step20 (el entrenamiento de la calibración excluye los pilotos 53/99 y, para los perfiles entrenados, el fold evaluado). Comparación posición 2D vs distancias entre vértices reservados. La variante de anclajes usa también aristas test-train, condicionando su residual y covarianza linealizada a los pares train-train: R_t - J_t J_train^+ R_train y J_t(I-P_train)J_t^T. Se resta la información del grafo de entrenamiento; no es un nuevo experimento independiente. Umbrales heurísticos fijados antes de la comparación: score>=9 con signo consistente, ventana física en >=85%, RMS ponderado equivalente <=1.25 px y 2/3 folds con el signo esperado. Misma regla entre métodos, distinta de Step20; no comparar directamente conteo de preferencias entre Steps. Los valores RMS condicionales son proxies ponderados, no errores directos de posición en detector.
6. Resultados condicionales: posición 1 (580), pares test-test 0, grafo con anclajes 1 (580), posición evaluada con grafo anclado 1 (580). 166/167 sin decisión con posición/anclajes; todos sin decisión en pares test-test. El candidato 580 ya existía en Step20. En estrés de 24 escenarios, grafo anclado: 53 19/24, 99 17/24, 164 1/24, 568 2/24, 580 18/24. Ninguna nueva preferencia validada.
7. Reindexación ciega: se genera orientación con spots de entrenamiento y luego se refina la misma asignación de entrenamiento por grafo, recuperando azimut y traslación mediante Procrustes 2D. Se elige la rama sólo por entrenamiento, se evalúa la predicción de test. Los HKL previos sólo agrupan y alinean nombres al final. Una partición agrupada fija por patrón (diez en 53,99,164,568,580, para diagnóstico). 508 patrones admiten test; al excluir pilotos se reportan 506. Posición 987/4158 coincidencias, RMS penalizado 1.61820 px; grafo 934/4158, RMS 1.62379 px. -53 coincidencias (-5.37%). En 282/506 se pudo refinar grafo desde pares de entrenamiento; el resto conserva la orientación base cuando no hay suficiente soporte. No equiparar coincidencias geométricas con HKL correctos. En 580, de 10 particiones sólo cinco alinean la etiqueta previa: posición favorece A 4/5; grafo A 5/5, pero cobertura baja 83->72/184. No confirma A.
8. Controles de verdad simulada: 40 plantillas candidatas de HKL estratificadas por rango, excluyendo pilotos, 80 simulaciones por modo, por método. En ruido empírico + estrés, posición y pares 0 correctas / 58 sin decisión / 22 no evaluables; anclajes 1 correcta / 57 sin decisión / 22 no evaluables; ninguna elección incorrecta observada. En ruido ideal 0.15 px por coordenada, posición y pares 1 correcta, anclajes 2 correctas, 22 no evaluables en todos. La abstención extrema no demuestra error cero de forma general. Simulación sólo geométrica, no difracción dinámica PED.
9. Nulo exacto a=c comprobado en 174 perfiles no-piloto con particiones suficientes. Diferencia máxima absoluta SSE: posición 1.69e-9 px²; grafo 0.01723 px²; anclajes 0.01217 px²; posición con grafo anclado 2.96e-10 px². El ajuste numérico de tilt introduce pequeñas diferencias en el grafo con simetría exacta (por debajo del umbral de selección; piso de varianza 0.1225 px²). No afirmar equivalencia numérica perfecta. Las decisiones y las cifras se mantienen exploratorias, sin verdad experimental independiente.

## Archivos

Step21_Red_Reciproca.html: reporte offline, buscador y filtro para 664 patrones; abrir directamente en navegador.
Step21_Red_Reciproca.png: TIFF reales + líneas de relaciones sensibles y controles.
summary.json y frame_results.csv: resultados resumidos.
all_frame_graphs.csv: auditoría de 664 imágenes, spots y distancias.
pair_sensitivity.csv y sensitivity_summary.csv: tabla de pares HKL previos, distancias, brecha y pares con sensibilidad emergente.
frame_screen.csv, conditional_tests.csv, anchor_frame_screen.csv, anchor_tests.csv, blind_frame_audit.csv, blind_tests.csv, synthetic_controls.csv, exact_null.csv, calibration_stress.csv: auditoría detallada.
Scripts audit_raw.py, graph_eval.py, anchor_eval.py, controls.py, blind_graph.py, sensitivity.py, stress.py, report.py.

## Reproducción opcional

Descomprimir en carpeta nueva. Place raw.zip original en raw_input/raw.zip y extraer diagnostico_ambiguedad.zip en actual_diagnostic/ con frames.csv y subdirectorios step04, step07, step18, step19. Se incluye la calibración Step20, las funciones compartidas de geometría y el archivo Step02 con la métrica recíproca. Usar NumPy, SciPy, Pillow y Matplotlib. Desde raíz del paquete:

    python batch21/audit_raw.py
    python batch21/graph_eval.py
    python batch21/anchor_eval.py
    python batch21/controls.py
    python batch21/blind_graph.py
    python batch21/sensitivity.py
    python batch21/stress.py
    python batch21/report.py

Los scripts escriben sólo en batch21/ y paralelizan hasta 8 procesos. En Linux se usaron OPENBLAS_NUM_THREADS=1 y OMP_NUM_THREADS=1, recomendables también en Windows. No se duplican los TIFF ni el diagnóstico previo. Se verificaron resultados en el entorno Linux, no en VS Code/Windows. No se actualiza el viewer ni los Steps anteriores.

## Interpretación

Mayor número de distancias no implica más información independiente. El grafo puede revelar relaciones sensibles y cancelar traslación pero no recuperar una coordenada perpendicular al detector que no fue registrada; tampoco puede romper una pseudosimetría exacta sólo por combinaciones algebraicas. El siguiente paso debería buscar una observación físicamente independiente dentro de los TIFF (por ejemplo, centro/forma de reflexiones asociados con geometría de excitación y calibración independiente, o evidencia de HOLZ si existe) o aprovechar múltiples orientaciones de la misma región si se tienen metadatos experimentales. No afirmar que la información existe sin verificarla.
