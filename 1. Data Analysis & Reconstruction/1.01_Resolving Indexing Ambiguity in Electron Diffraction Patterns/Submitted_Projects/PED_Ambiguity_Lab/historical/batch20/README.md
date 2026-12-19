# Step 20 — Validación experimental por consenso de centroides

## Resultado principal

Se procesaron los **155 candidatos** de 664 TIFF originales, incluyendo los dos pilotos 53 y 99. Se volvieron a localizar 4,227 spots previamente aceptados; en 4,223 hubo al menos cuatro de seis perfiles alternativos convergentes. El centro de consenso es la mediana por coordenada de los perfiles aceptados (si hay menos de cuatro, se conserva el centro original). No se usan intensidades de estructura ni información de grupo espacial para elegir la rama.

**Ninguna ambigüedad certificada, ningún nuevo HKL exportado**. El criterio condicional produce 4 preferencias A (53, 99, 164, 580) versus 3 con el centro original (53, 99, 580). Los 53/99 son pilotos: no cuentan en la evaluación de generalización ni en la formación de las calibraciones. Excluyéndolos, 119 de 153 candidatos adicionales permiten el protocolo condicional; 34 son no evaluables y 117 no superan el criterio con el nuevo centro. Los 509 patrones fuera del conjunto candidato no se analizaron en este experimento.

### Validación

- Seis alternativas de perfil: elipse rotada r=4,5,7, Moffat elíptico r=5,7 y elipse ponderada por conteo (métodos del estudio piloto). Comparación sobre los mismos spots de cada patrón. La intensidad sólo localiza/sirve para ordenar semillas; no cotejo de factores de estructura.
- Calibración geométrica compartida por cinco folds, ajustando únicamente otros patrones y excluyendo además ambos pilotos de todos los entrenamientos. Se compara geometría nominal frente a esta corrección exploratoria; no es una calibración instrumental independiente.
- Cada candidato condicional tiene HKL A/B previos. Se reservan grupos de órbitas Friedel/pseudo y se refinan rotación y traslación sólo en entrenamiento. Tres particiones de cuatro folds, más otras tres sólo si las primeras pasan, dos calibraciones por partición. El umbral exploratorio exige la misma rama en todas las pruebas: delta SSE dividido por max(0.35², menor MSE/2) >=9, intervalo descriptivo de bootstrap de órbitas excluye cero, RMS de rama preferida <=1.25 px y ventana de excitación satisfecha por >=85% de los test. Los umbrales se fijaron antes de ejecutar esta extensión a partir del piloto. No constituyen una probabilidad estadística.
- 24 pruebas adicionales de estrés de calibración en cada candidato (tres particiones, ocho perturbaciones de escala, shear y radial). 53: 24/24; 99: 23/24; 164: 14/24; 580: 18/24. Los signos por sí solos son positivos en los cuatro, pero no todos los criterios se satisfacen.
- Reindexación desde cero: misma partición agrupada y mismas semillas para los dos métodos. Los HKL anteriores sólo ayudan a agrupar reflexiones y nombrar las ramas después de indexar. Búsqueda de orientación con test reservado, aceptación 1.75 px, ventana física de excitación y unicidad HKL. 152 de 153 patrones no-piloto permiten al menos una partición (453 comparaciones comunes); ambos métodos consiguen 1,619/3,895 coincidencias acumuladas (41.57%). RMS penalizado 1.50195 -> 1.50019 px. No es mejora de cobertura ni validación de HKL.
- Frame 164: 62->67/103 coincidencias acumuladas en 10 particiones, pero preferencia A 9/10->8/10. En 580, sólo 6/10 particiones con consenso pudieron alinear las ramas a las etiquetas previas y 5/6 favorecen A. En 53 y 99, 10/10 favorecen A, pero son pilotos seleccionados.
- Sobre los mismos tres splits iniciales por frame y ambas ramas, el RMS condicional agrupado no mejora: nominal 1.04539 -> 1.04873 px, cross-fit 1.07302 -> 1.07559 px.
- Controles sintéticos sobre 40 plantillas reales de HKL elegidas aleatoriamente, estratificadas por rango 2/3, excluyendo pilotos: 80 controles de verdad A/B conocida con ruido i.i.d. 0.15 px por coordenada, 3 decisiones correctas, 0 erróneas, 67 sin resolución, 10 no evaluables; 80 controles con residual empírico por órbita y estrés extra de calibración, 0 correctas, 0 erróneas, 70 sin resolución, 10 no evaluables. Esto indica **falta de sensibilidad** ante ruido comparable al experimental, no precisión demostrada ni una tasa de error general igual a cero. Son proyecciones geométricas aproximadas, no simulaciones dinámicas PED.
- Control nulo exacto a=c: 122 plantillas evaluables, delta SSE absoluto máximo 1.54e-10 px²; no rompe arbitrariamente la simetría métrica exacta. 9 no evaluables.
- Separabilidad ideal: se proyecta una orientación verdadera sobre los HKL previos y se reoptimiza la otra orientación y traslación con detector ideal, sin ruido, sin restricciones de excitación para la comparación puramente ortográfica. En 131 plantillas no-piloto la mediana de la menor brecha A/B tras reoptimizar es 0.05846 px RMS; la mediana del residual observado tras ajuste físico es 0.91809 px RMS (aprox. 15.7× las medianas; mediana del cociente por patrón 15.96×). El gráfico logarítmico recorta valores inferiores a 1e-7 px por visualización. Esta brecha no es una especificación instrumental ni una incertidumbre del centroide; ilustra la escasa información métrica después de ajustar los grados de libertad nuisance.

## Archivos

- Step20_Validacion_Aspirina.html: reporte navegable offline, tabla buscable de 155 candidatos. Abrir en cualquier navegador, sin servidor.
- Step20_Validacion_Aspirina.png: gráfica de resultados, controles y TIFF originales.
- summary.json, frame_results.csv: resumen verificable.
- consensus_centers.csv, model_centers.csv: reajustes de todos los spots.
- conditional_tests.csv, frame_screen.csv, blind_tests.csv, calibrations.json, calibration_stress.csv, synthetic_controls.csv, exact_null.csv, identifiability.csv: auditoría detallada.
- Scripts de investigación localize.py, calibrate.py, evaluate.py, blind.py, controls.py, identifiability.py, report.py. No hay modificaciones ni promoción de datos en Steps 01–19.

## Reproducción opcional

El paquete contiene tablas y figuras ya calculadas. No hace falta ejecutar nada para abrir el reporte. Para reproducir, descomprimir en una carpeta nueva; colocar el raw.zip original en raw_input/raw.zip (SHA-256 ac28257f95539d1fef58c1e7c920f5e2077ca5de246a128fe7e64f26fb7cf1eb). Extraer el diagnostico_ambiguedad.zip original en actual_diagnostic/ con frames.csv y subcarpetas step04, step07, step18, step19. El paquete incluye el código común y ZIP de métrica recíproca Step02. No usar otra versión de datos con checkpoints existentes. Usar Python con NumPy, SciPy, Pillow y Matplotlib. Desde la raíz:

    python batch20/localize.py
    python batch20/calibrate.py
    python batch20/evaluate.py
    python batch20/blind.py
    python batch20/controls.py
    python batch20/identifiability.py
    python batch20/report.py

Los scripts paralelizan con hasta 8 procesos y escriben únicamente en batch20/. Durante la ejecución se usó Linux y OPENBLAS_NUM_THREADS=1 / OMP_NUM_THREADS=1. En Windows se recomienda establecer ambas variables en PowerShell antes de ejecutar. Las bibliotecas y plataforma pueden causar variaciones numéricas. Los archivos originales TIFF y diagnóstico no se duplican. Los scripts son un experimento reproducible, no pipeline certificado.

## Próxima dirección recomendada

Una calibración de detector y geometría de precesión independiente, o un modelo de error geométrico más preciso, debe reducir el error sistemático en relación con la diferencia métrica A/B. Primero demostrar recuperación de la verdad en controles con error comparable al real. Después comparar con ASTAR usando los mismos datos y métrica; finalmente intentar solución de estructura conforme al reto. Si no hay información geométrica suficiente, mantener las ramas ambiguas; no elegir arbitrariamente por diferencia de RMS.
