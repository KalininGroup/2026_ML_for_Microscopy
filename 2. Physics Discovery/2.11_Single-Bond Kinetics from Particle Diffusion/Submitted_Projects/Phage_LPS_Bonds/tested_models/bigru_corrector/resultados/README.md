# Experimento 03: recorrido, ejecución y resultados del corrector BiGRU

**A3 se entrenó y evaluó, pero no se adoptó.** El corrector pasó de 55,7723 % a 55,8895 % de acierto: ganó **0,1172 puntos porcentuales**, por debajo del mínimo de un punto establecido antes de entrenar. Además, reconoció menos posiciones con seis enlaces en dos películas. Por ello se conservó v5 como alternativa de respaldo de este experimento.

Este documento reúne el recorrido desde nuestros experimentos 01 y 02 hasta esta decisión. La solución principal del repositorio, `v6_hmm`, es otra línea de trabajo y permanece separada. El nombre histórico `v6_corrector` designa este corrector de v5; **no designa al HMM v6 de main**.

Documentación ampliada después de conocer los resultados, el 17 de diciembre de 2026. El [README del protocolo](../README.md) y la [configuración registrada](../configs/protocolo.json) se conservan sin editar. Esta ampliación no cambia los modelos, los umbrales ni los resultados originales.

## 1. Qué queríamos resolver

En el reto 2.11 se observan partículas de bacteriófagos que se desplazan sobre una membrana con LPS. El LPS contiene las estructuras a las que se unen las fibras del virus. Una partícula puede mantener varios enlaces simultáneos; estos se forman y se pierden mientras la partícula se mueve.

Recibimos **trayectorias de posiciones**, no imágenes para entrenar una red de visión. La tarea es inferir cuántos enlaces tiene cada partícula en cada observación y, en la solución completa del reto, estimar parámetros cinéticos por película. Una movilidad baja puede indicar más enlaces, pero también depende de la difusión propia de la película, de la partícula y del ruido. Por eso convertir directamente «velocidad baja» en «muchos enlaces» resulta insuficiente.

Los campos de las trayectorias identifican película, partícula y observación: `movie_id`, `track_id`, `frame`, `t_s`, `x_um` y `y_um`. Los identificadores sirven para agrupar y alinear resultados; no se introducen como variables predictoras de la red.

| Grupo público | Películas | Trayectorias | Posiciones | Información disponible |
|---|---:|---:|---:|---|
| `examples_bonds` | 3 | 1.412 | 1.109.999 | Posiciones y número real de enlaces por observación |
| `examples_kinetics` | 3 | 1.987 | 1.091.224 | Posiciones y parámetros cinéticos por película |
| `data` | 75 | 37.532 | 28.022.954 | Posiciones y condiciones documentadas; sin verdad de enlaces |
| `test` | 75 | 39.750 | 28.189.652 | Posiciones; condiciones parcialmente desconocidas |
| **Total** | **156** | **80.681** | **58.413.829** | Las 150 películas de `data` y `test` son las destinadas a predicción |

Las tres películas con enlaces conocidos son 8PXAOX, 9HV39E y BWPU3Z. Todas tienen N=6, intervalo nominal de 1 segundo y ruido estándar. Su evaluación no demuestra comportamiento equivalente con N=18, otros intervalos o ruido alto.

Al procesar los datos agrupamos por trayectoria, ordenamos por tiempo, respetamos el intervalo real entre observaciones y evitamos unir partículas diferentes. Los huecos no se interpretan como pasos de un segundo. Las posiciones se conservan en unidades físicas; normalizar cada trayectoria a varianza uno sin conservar su escala eliminaría información útil.

## 2. Cómo medimos la calidad

- **Accuracy exacto:** proporción de posiciones cuyo número de enlaces se predice correctamente. El total se pondera por posiciones, no es el promedio simple de tres porcentajes.
- **MAE:** error absoluto medio, expresado en enlaces. Menor es mejor.
- **Dentro de ±1:** proporción de errores de como máximo un enlace; es un diagnóstico y no sustituye el acierto exacto.
- **Recall de seis enlaces:** entre las posiciones que realmente tienen seis, cuántas se identifican como seis. Evita que una mejora global oculte el abandono de ese estado.
- **ECE y NLL:** describen la calidad de las probabilidades. Un ECE pequeño no demuestra por sí solo que el modelo esté bien calibrado para cualquier condición.
- **Eventos:** coincidencias de cambios de estado con distintas tolerancias temporales. Acertar estados y localizar cambios son problemas relacionados, pero no equivalentes.

Una ganancia de 0,01 en accuracy equivale a **un punto porcentual**. No debe confundirse con una ganancia de 0,01 puntos porcentuales.

## 3. Primer experimento: HMM físico propio

### Preparación y modelo

Primero exploramos los archivos, tamaños, tiempos, huecos, longitudes de trayectorias y ejemplos etiquetados. Se prepararon paquetes para Colab y controles de cobertura de las predicciones.

Implementamos un modelo oculto de Markov de tiempo continuo: el estado oculto era el número de enlaces. Su ley de difusión era `D(k) = D_anchor / k^alpha`. La observación de cada desplazamiento se modelaba mediante una distribución gaussiana bidimensional cuya varianza por coordenada era `2 * (D(k) * dt + sigma²)`.

Las transiciones se calculaban con `P(dt) = exp(Q * dt)`, usando el tiempo real transcurrido. El ajuste EM estimaba parámetros por película y calculaba probabilidades de los estados. Esta primera versión utilizaba distribución inicial estacionaria, tasas efectivas de unión/pérdida y un tratamiento simplificado del límite de un enlace; no resolvía por separado todos los mecanismos biológicos de pérdida.

### Validación y ejecución

Se reservaba una película etiquetada completa, se calibraba la relación física con las otras dos y se ajustaba la reservada usando sus posiciones sin leer sus enlaces. Dentro de cada película se separaban trayectorias completas para comparar tres inicializaciones por verosimilitud y después reajustar con todas las trayectorias.

Los notebooks cubrían exploración/preparación local, validación/calibración en Colab y ajuste/exportación de todas las películas. Durante las ejecuciones se corrigió un control de cobertura que fallaba al comparar tablas con tipos distintos; se mantuvo la exigencia de que cada clave película/trayectoria/frame tuviera exactamente una predicción. Ese error de implementación era distinto de la precisión del modelo.

### Resultado y aprendizaje

| Película | Accuracy | MAE |
|---|---:|---:|
| 8PXAOX | 39,75 % | 0,747 |
| 9HV39E | 51,94 % | 0,538 |
| BWPU3Z | 33,43 % | 0,839 |
| **Total** | **41,45 %** | **0,712** |

El modelo tendía a subestimar enlaces: el sesgo global fue aproximadamente −0,526 y el acierto dentro de ±1 fue 88,13 %. La selección por mayor verosimilitud no coincidía necesariamente con el mayor acierto de enlaces. También detectamos ajustes que alcanzaban el límite de iteraciones y una representación demasiado simple de escala, ruido y dinámica inicial.

Se generaron ajustes para las 156 películas y predicciones de entrega para las 150 de `data`/`test`. Tener cobertura completa no significaba haber resuelto la separación de `kon`, `koff` y `kdig`, ni disponer de accuracy medible para películas sin etiquetas.

## 4. Segundo experimento: modelos temporales en GPU

### Qué cambiamos

Pasamos a clasificación supervisada por posición, utilizando los `bonds` reales de las películas de entrenamiento. Comparamos una TCN base, una TCN con contexto más amplio, una TCN con penalización ordinal y una BiGRU de dos capas de 64 unidades.

Las entradas eran 13 rasgos de movimiento: `dx`, `dy`, `log1p_r2`, `log_dt`, indicador de hueco, movilidades a 5/15/45 pasos, coseno del giro, edad de trayectoria, fracción temporal de película, indicador de primer punto e indicador de observación. Se usaron ventanas con contexto y máscaras, aumento mediante rotación/reflexión y normalizadores ajustados solo con entrenamiento.

La validación externa dejaba una película completa fuera. Dentro de las otras dos se separaban trayectorias completas de entrenamiento y validación para seleccionar el candidato y las épocas. Se reajustaba con ambas películas antes de predecir la externa. La película externa no decidía pesos ni parada temprana.

### Qué modelos rindieron mejor

| Candidato | Accuracy medio de validación interna |
|---|---:|
| TCN base | 53,22 % |
| TCN con penalización ordinal | 53,22 % |
| TCN de contexto amplio | 53,53 % |
| **BiGRU** | **53,83 %** |

Estos valores son de selección **interna**; no son resultados externos comparables directamente con el 55,77 % de v5. La BiGRU fue seleccionada en las tres particiones externas.

| Película externa | Accuracy BiGRU | MAE |
|---|---:|---:|
| 8PXAOX | 47,44 % | 0,587 |
| 9HV39E | 49,14 % | 0,583 |
| BWPU3Z | 46,17 % | 0,578 |
| **Total** | **47,54 %** | **0,582** |

La BiGRU ganó unos 6,08 puntos sobre nuestro HMM inicial, pero perdió 2,805 puntos en 9HV39E. Incumplió la regla previa de no perder más de dos puntos en ninguna película. Por eso las 150 exportaciones conservaron exactamente el respaldo del experimento 01, aunque se entrenaron y guardaron los modelos GPU.

La red apenas reconocía seis enlaces y la misma cantidad de enlaces mostraba movilidades distintas entre películas. Esto motivó incorporar una estimación física específica de cada película, en vez de pedirle a la red que aprendiera una escala universal a partir de solo dos películas reales por partición.

## 5. Revisión de v5 y cambio de estrategia

Los experimentos 01 y 02 anteriores son nuestra línea experimental. Las versiones físicas v0–v5 pertenecen al trabajo del equipo; las revisamos como controles y no deben confundirse con nuestros números de experimento.

v5 incorporaba heterogeneidad de difusión por partícula y la relación `1 / D(k) = k / D_anchor + c`. Así podía adaptar la escala a cada película y trayectoria. Su `D(1)` efectivo era `1 / (1 / D_anchor + c)`, no simplemente `D_anchor`.

El control v5 publicado alcanzaba aproximadamente **55,77 %**, por encima de la BiGRU independiente. La propuesta siguiente fue conservar esa adaptación física y aprender únicamente una corrección de su distribución de probabilidades.

El ajuste v5 de una película no lee sus `bonds`. Sin embargo, las películas etiquetadas ya habían influido en el desarrollo de la familia física. Por eso «ajuste sin etiquetas» no significa que todo el proceso histórico sea independiente de ellas.

## 6. Tercer experimento: BiGRU que corrige v5

### Cambio respecto de la propuesta inicial

La propuesta inicial sugería entrenar el corrector con las otras dos películas reales. Después se pidió evitar los `bonds` durante entrenamiento. **La ejecución finalmente realizada usa supervisión sintética:** los objetivos son estados conocidos de simulaciones; las etiquetas reales quedan separadas hasta la evaluación final.

Esto no es entrenamiento sin supervisión. También implica que A1 no repite exactamente el experimento 02: cambian el origen de las etiquetas, la orientación de los pasos, el decodificador y el promedio de semillas.

### Variantes e interfaces

| Variante | Entradas por posición | Salida y finalidad |
|---|---|---|
| A0 | Posterior del v5 | Control sin red; mediana posterior |
| A1 | 13 rasgos de movimiento | Seis probabilidades aprendidas por una BiGRU independiente |
| A2 | A1 + paso normalizado + log escala de trayectoria: 15 canales | Separa cuánto aporta la normalización física |
| A3 | A2 + seis evidencias locales + seis log probabilidades v5: 27 canales | Corrige el posterior físico mediante una salida residual |

Los desplazamientos de este experimento son **salientes**, como en v5. La última observación no tiene paso saliente y recibe evidencia local uniforme. No se cruzan límites de trayectoria.

El paso normalizado usa `log(r² / (4 * dt * e * D_v5(1)))`, con protecciones numéricas en la implementación. `r²` es el desplazamiento cuadrático, `dt` el tiempo real y `e` la escala de la trayectoria estimada por v5 sin consultar etiquetas.

La salida A3 sigue `logits = log(P_v5) + corrección_BiGRU`. La última capa empieza en cero: al inicio reproduce v5. Se protege el logaritmo con un mínimo de `1e-30`, se conserva el posterior base fuera del normalizador y se permite seleccionar la **época 0**. Además de weight decay, una penalización KL de peso 0,01 limita la separación respecto de v5.

### Preparación local ejecutada

1. Se extrajeron posteriores v5, evidencias locales y escalas por trayectoria sin leer los enlaces reales. La extracción acelerada se contrastó con el paso E original.
2. Se reconstruyó el control de las tres películas. Al faltar parte de la distribución inicial original, se estimó usando solo posiciones y se comprobó la proximidad al control publicado.
3. Se prepararon las 1.109.999 posiciones reales sin objetivos de entrenamiento. Los `bonds` se guardaron en un paquete de evaluación separado.
4. Se obtuvieron perfiles físicos de 50 películas elegibles de `data`, con N=6, dt=1 y ruido estándar, sin utilizar las respuestas de los ejemplos como objetivos.
5. Se generaron 90 dominios sintéticos: tres bloques con 24 dominios de entrenamiento y seis de validación cada uno. Cada dominio incluía 64 trayectorias, con un máximo configurado de 640 pasos. En total se prepararon aproximadamente 1,924 millones de posiciones sintéticas.
6. La mitad de las simulaciones seguía la emisión de v5; la otra mitad incorporaba difusión integrada entre eventos, heterogeneidad de tasas y ruido de posición. Se incluyeron huecos y variación de perfiles. El simulador es propio y aproximado, no una réplica demostrada del generador oficial.
7. Para obtener las entradas sintéticas se ajustaba v5 a las posiciones simuladas **sin consultar sus estados verdaderos**. Estos estados sí se usaban como objetivos de aprendizaje.
8. Se comprobaron separación de trayectorias, semillas, datos, formas de tensores, inferencia y notebooks mediante pruebas técnicas CPU. Se prepararon paquetes con manifiestos y huellas SHA-256.

Los 90 dominios corresponden a 72 de entrenamiento y 18 de validación en total. Los tres bloques varían el entrenamiento sintético y se asignan a las tres películas reales para evaluar. **No es el mismo protocolo que entrenar con dos películas reales y dejar la tercera fuera.**

El control reconstruido fue 55,7723 % de accuracy y 0,474621 de MAE, frente a 55,7698 % y 0,474674 publicados. La diferencia es pequeña y quedó dentro de las tolerancias previstas; no se afirma identidad bit a bit con el ajuste histórico. Todas las comparaciones A3–A0 de esta ejecución usan el mismo control reconstruido.

### Entrenamiento en Colab

| Parámetro | Valor y función |
|---|---|
| Arquitectura | BiGRU bidireccional, dos capas, 64 unidades; contexto anterior y posterior |
| Dropout | 0,1, como regularización |
| Ventanas | Núcleo de 256 posiciones y halo de 128 por lado; el halo aporta contexto |
| Optimizador | AdamW, learning rate `3e-4`, weight decay `1e-4` |
| Batch | 32 ventanas |
| Presupuesto | Máximo 30 épocas; paciencia 6 y mejora mínima `1e-4` |
| Estabilidad | Recorte de gradiente a 1, scheduler coseno y float32; AMP desactivada |
| Pérdida | Entropía cruzada sin pesos de clase; A3 añade KL hacia v5 de peso 0,01 |
| Semillas | 20261217, 20261218 y 20261219 |
| Comparación | Tres variantes entrenables × tres bloques × tres semillas = **27 ajustes GPU** |

Los hiperparámetros se mantuvieron próximos a exp02 para estudiar la representación física y la corrección residual sin mezclar una búsqueda amplia de arquitectura. **Son decisiones de diseño, no parámetros óptimos demostrados.** Los parámetros físicos y la escala de cada trayectoria proceden del ajuste v5; los pesos neuronales se optimizan con datos sintéticos.

Los normalizadores y la parada temprana utilizan únicamente entrenamiento/validación sintéticos. Se guardan historiales y checkpoints de mejor modelo y reanudación. Para la predicción de cada variante se promedian las probabilidades de las tres semillas antes de aplicar el decodificador.

### Qué hizo cada notebook

| Notebook | Lugar | Trabajo realizado |
|---|---|---|
| [00: control y preparación](../notebooks/00_control_y_preparacion_local.ipynb) | Local | Auditar datos, reconstruir control, preparar simulaciones, separar etiquetas y crear paquetes |
| [01: entrenamiento sintético](../notebooks/01_entrenamiento_sintetico_colab.ipynb) | Colab con GPU | Verificar paquete/protocolo, ejecutar los 27 ajustes, guardar checkpoints, predecir películas reales y congelar predicciones; no necesita las etiquetas reales |
| [02: evaluación y modelo final](../notebooks/02_evaluacion_y_modelo_final_colab.ipynb) | Colab | Abrir el paquete de etiquetas tras congelar, calcular métricas/bootstrap y aplicar criterios; entrenar modelos finales solo si se acepta A3 |

La ejecución GPU se guardó como `exp03_v6_synthetic_v1` en Colab (T4). El protocolo se registró antes de entrenar en el commit `8f3231f`. En esta ejecución **no se activó el entrenamiento final condicionado a la aceptación**, porque A3 no pasó los criterios.

## 7. Resultados finales del experimento 03

### Acierto por película

Mediana posterior para todas las variantes, contrastada con el `score.py` oficial.

| Película | Posiciones | A0 = v5 | A1 | A2 | A3 |
|---|---:|---:|---:|---:|---:|
| 8PXAOX | 349.055 | 50,50 % | 47,41 % | 49,08 % | 50,50 % |
| 9HV39E | 361.964 | 57,90 % | 54,57 % | 53,53 % | 57,99 % |
| BWPU3Z | 398.980 | 58,45 % | 49,67 % | 53,30 % | 58,70 % |
| **Total** | **1.109.999** | **55,7723 %** | **50,5570 %** | **52,0473 %** | **55,8895 %** |

| Variante | MAE global | Dentro de ±1 |
|---|---:|---:|
| A0 | 0,474621 | 96,8208 % |
| A1 | 0,542939 | 95,2437 % |
| A2 | 0,517455 | 96,2676 % |
| A3 | 0,473057 | 96,8578 % |

A2 supera a A1 en unos 1,49 puntos, lo que respalda la utilidad de la información física en esta ejecución. Ambas quedan por debajo del control. A3 gana 1.301 posiciones correctas netas respecto a v5 y reduce el MAE aproximadamente un 0,33 %.

### Por qué no se aceptó A3

| Criterio establecido antes de entrenar | Resultado | Cumple |
|---|---|---|
| C1: mejora global de al menos 1 punto porcentual | +0,1172 puntos | **No** |
| C2: límite inferior del bootstrap del 95 % mayor que cero | Intervalo [+0,0318; +0,2013] puntos | Sí |
| C3: ninguna película pierde más de un punto | Ninguna pierde accuracy | Sí |
| C4: MAE global no aumenta | 0,474621 → 0,473057 | Sí |
| C5: recall seis no disminuye en ninguna película | Disminuye en dos | **No** |

El bootstrap realizó 3.000 remuestreos emparejados de trayectorias completas, estratificados por película. El intervalo describe estas películas y no la generalización a condiciones nuevas. No trata cada posición como una observación independiente.

| Película | Recall seis A0 | Recall seis A3 | Posiciones con seis acertadas: A0 → A3 |
|---|---:|---:|---:|
| 8PXAOX | 0,9496 % | 0,9496 % | 109 → 109 |
| 9HV39E | 1,0580 % | 0,6202 % | 58 → 34 |
| BWPU3Z | 41,7162 % | 40,5511 % | 23.452 → 22.797 |

A3 pierde 679 aciertos del estado seis mientras mejora otros estados. A1 y A2 no predicen seis utilizando la **mediana** en estas películas; con moda A2 sí reconoce algunos casos en BWPU3Z. La ausencia de predicciones de seis no debe generalizarse a todos los decodificadores.

### Qué ocurrió en la parte larga del entrenamiento

| Bloque evaluado en | Mejores épocas de A3, por semilla |
|---|---|
| 8PXAOX | **0, 0, 0** |
| 9HV39E | 1, 4, 7 |
| BWPU3Z | 8, 11, 15 |

En 8PXAOX sí se ejecutaron épocas con retropropagación, pero ninguna mejoró suficientemente el control en validación sintética. Las tres semillas conservaron la época cero y sus 349.055 decisiones reales quedaron iguales a v5. **No fue un entrenamiento omitido ni un fallo de ejecución.**

Incluso en simulaciones la mejora de A3 fue pequeña: el mejor accuracy de validación, promediado entre semillas, pasó de 52,8522 % a 52,8962 % en el bloque de 9HV39E y de 52,7144 % a 52,8956 % en el de BWPU3Z. El problema no puede atribuirse únicamente a transferencia sintético→real.

En 9HV39E A3 cambió 7.176 decisiones: corrigió 3.324 errores e introdujo 3.001, con una ganancia neta de 323. En BWPU3Z cambió 14.658: corrigió 7.204 e introdujo 6.226, ganando 978. La corrección recupera aciertos, pero también rompe muchos que v5 ya resolvía.

### Calibración y eventos

El ECE de A0 varía entre **0,01484 y 0,02546** por película. En A3 varía entre **0,00491 y 0,02546**. El promedio de ECE ponderado por posiciones baja de aproximadamente 0,01904 a 0,01333; es un promedio de métricas por película, no un ECE recalculado agrupando todas las posiciones. La NLL global baja de 0,98837 a 0,98621.

El siguiente F1 de eventos admite una tolerancia de ±2 frames. Las variantes **no obtienen valores idénticos**:

| Película | A0 | A1 | A2 | A3 |
|---|---:|---:|---:|---:|
| 8PXAOX | 0,2277 | 0,1849 | 0,1882 | 0,2277 |
| 9HV39E | 0,2166 | 0,2165 | 0,2257 | 0,2169 |
| BWPU3Z | 0,1273 | 0,1377 | 0,1424 | 0,1250 |

La mejora de accuracy no implica mejor localización de todos los cambios. Tampoco basta contar cambios para identificar separadamente disociación y corte enzimático.

## 8. Qué etiquetas utilizó cada etapa

| Etapa | ¿Utiliza `bonds` reales? | Uso |
|---|---|---|
| Experimento 01 | Sí, en las otras películas | Calibración física; la película externa se ajusta sin sus etiquetas |
| Experimento 02 | Sí | Entrenamiento y validación interna; exclusión de la película externa |
| Ajuste de v5 por película | No | Inferencia física a partir de posiciones; su diseño histórico sí recibió información de ejemplos |
| Preparación y entrenamiento de exp03 | **No** | Objetivos conocidos del simulador; normalización y selección solo sintéticas |
| Evaluación final de exp03 | **Sí, después de congelar** | Métricas y aplicación de criterios previamente fijados |

A0, A1, A2 y A3 del experimento 03 emplean mediana posterior como salida principal. El exp02 usaba clasificación por máximo de probabilidad. Junto con las diferencias de entrenamiento y particiones, esto impide atribuir las diferencias entre experimentos a un único cambio de arquitectura.

## 9. Decisión, alcance y comparación con main

[La decisión guardada](evaluation/decision.json) contiene `accepted: false`: A3 se conserva como experimento, sin sustituir la entrega física ni modificar las constantes `kon`, `koff`, `kdig` o `D_anchor`.

La solución principal independiente `v6_hmm` registra aproximadamente **56,48 %** global y 51,44 / 58,46 / 59,10 % en las tres películas, por encima de A3. Ese resultado pertenece al HMM de main; no es un entrenamiento final del corrector. Este documento solo modifica documentación dentro de nuestra carpeta experimental.

El corrector se diseñó para N=6, dt=1 y ruido estándar. Incluso si hubiera sido aceptado, otras condiciones conservarían el control físico. En test, la aplicación exigía una probabilidad de elegibilidad realmente disponible de al menos 0,9; no se debía inventar esa probabilidad ni extrapolar a N=18.

## 10. Límites y siguientes experimentos recomendados

Solo disponemos de tres películas con enlaces conocidos y ya influyeron en decisiones de desarrollo. Sus 1,1 millones de posiciones no equivalen a 1,1 millones de experimentos biológicos independientes. Una comprobación imparcial requiere nuevas películas etiquetadas o evaluación independiente del organizador.

La simulación tampoco garantiza reproducir los errores reales de v5. Sus trayectorias tienen un máximo de 640 pasos y llegadas en el primer tercio, mientras que las películas reales abarcan 3.600 frames. En BWPU3Z, aproximadamente el 94,3 % de posiciones pertenece a trayectorias de más de 1.000 observaciones. Las variables de edad y fracción temporal pueden quedar fuera del soporte aprendido.

La frecuencia sintética de seis enlaces en entrenamiento fue aproximadamente 3,71 %, 2,37 % y 4,43 % según bloque, frente al 14,09 % en BWPU3Z real. Esto puede contribuir a favorecer estados centrales, pero no demuestra una causa única del error.

Antes de repetir un entrenamiento grande recomendamos:

1. Comparar posiciones reales y simuladas sin etiquetas: movilidad a varios retardos, correlación de incrementos, duración, llegadas, huecos e incertidumbre de v5.
2. Mejorar el simulador: trayectorias más largas, llegadas durante toda la grabación y diversidad de ocupaciones, incluyendo suficientes estados altos, sin ajustar sus rangos a las respuestas externas.
3. Registrar una nueva prueba que controle también recall seis en validación sintética y compare una ablación de variables temporales.
4. Probar por separado mejoras de la emisión física, como ruido de localización explícito, y evaluar estabilidad e identificabilidad. No asumir que añadir un parámetro mejora el resultado.
5. Solo después estudiar una corrección más pequeña o distinta regularización. Más épocas, una red mayor o relajar KL no son mejoras demostradas por esta ejecución.

No se deben bajar ahora los umbrales de aceptación ni escoger retrospectivamente la semilla favorable usando las etiquetas reales. Un siguiente intento debe tener carpeta, protocolo y RUN_ID nuevos. No hace falta repetir estos 27 ajustes para analizar sus resultados.

## 11. Evidencia conservada y cómo revisarla

Los resultados proceden de `resultados_para_analizar.zip`, SHA-256 `30f9d1cd42dabcb3e98fb32ee122ccaf08b9a51f2aaba0487f30ce91dec01fb2`. Se comprobaron las 15 entradas del manifiesto de predicciones congeladas, cobertura y claves únicas, probabilidades válidas y correspondencia del ensemble con el promedio de semillas. Las métricas y el bootstrap se recalcularon contra los datos originales.

Los resultados de exp01 y exp02 resumidos aquí provienen de sus análisis anteriores; esta ampliación documental no vuelve a ejecutar esos entrenamientos. Sus métricas tienen protocolos distintos, por lo que la cronología no constituye una comparación controlada de una sola variable.

| Archivo o carpeta | Para qué revisarlo |
|---|---|
| [Protocolo original](../README.md) y [configuración](../configs/protocolo.json) | Hipótesis, límites y criterios fijados antes de GPU |
| [Decisiones metodológicas](../docs/DECISIONES_METODOLOGICAS.md) | Justificación de implementación y separación de información |
| [Estado local](../reports/ESTADO_LOCAL.md) | Preparación ejecutada, rutas y paquetes |
| [Control v5](../reports/control_v5.json) y [resumen sintético](../reports/synthetic_summary.json) | Reconstrucción del control y datos generados |
| [Decisión](evaluation/decision.json) | Resultado de los cinco criterios |
| [Métricas](evaluation/metrics.csv) y [scores](evaluation/scores.json) | Métricas por película/variante y matrices de confusión |
| [Estados](evaluation/by_state.csv), [segmentos](evaluation/by_segment.csv) y [eventos](evaluation/events.csv) | Diagnóstico de clases, duración/huecos y cambios |
| [Bootstrap](evaluation/bootstrap.csv) | Intervalos emparejados frente a A0 |
| [Score oficial](evaluation/official_score.csv) | Contraste con el evaluador del reto |
| [Comparación gráfica](evaluation/comparison.png) | Comparación visual del acierto |
| [Registro de ejecución](experiment.json) y [entrenamientos](training_results.json) | Configuración, firmas y resumen de los 27 ajustes |
| [Predicciones congeladas](predictions_frozen.json) | Huellas anteriores a la apertura de etiquetas |
| `folds/<película>/<variante>/<semilla>/` | Historial por época y resultado de cada ajuste |
| [Inferencia y entrega](../docs/INFERENCIA_Y_ENTREGA.md) | Reglas de exportación y respaldo físico |

Esta copia de resultados no incluye pesos `.pt`, probabilidades por posición `.npy` ni los parquet de `evaluation/official/` que contienen los `bonds` reales. Se conservaron en el ZIP original. Para reanudar entrenamiento se necesita además la carpeta completa de Drive con sus checkpoints; un ZIP de análisis no sustituye siempre a los checkpoints de reanudación.

Para revisar lo ocurrido no es necesario volver a entrenar: comenzar por `decision.json`, continuar con `metrics.csv` y `by_state.csv`, y consultar finalmente los historiales. Para reproducir la ejecución, seguir los notebooks 00 → 01 → 02 con los paquetes y firmas originales. Cambiar código, datos o configuración requiere una ejecución nueva y no debe mezclarse con este registro.
