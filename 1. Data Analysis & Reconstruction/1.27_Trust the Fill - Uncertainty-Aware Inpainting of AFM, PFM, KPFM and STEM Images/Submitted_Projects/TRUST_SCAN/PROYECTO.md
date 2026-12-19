# TRUST-SCAN — Escaneo adaptativo con incertidumbre calibrada

Reto: **1.27 "Trust the Fill"** (Data Analysis & Reconstruction), Machine Learning for Microscopy Hackathon 3.
Formulario: Problem number = 1.27 · Modalidades: SPM/AFM y SEM/TEM/STEM · Casilla "Student team" si corresponde.

## 1. Resumen en una frase
Rellenamos imágenes de microscopía con huecos, damos una incertidumbre por píxel **calibrada y explicable**, y usamos esa incertidumbre para **decidir qué líneas volver a escanear**, demostrando cuánto escaneo se puede ahorrar con el mismo error.

## 2. Problema
Los microscopios de sonda y de electrones pierden datos: líneas saltadas para ir más rápido, escaneos cortados, suciedad. Rellenar es solo la mitad: hay que saber **cuánto fiarse** de cada píxel rellenado, y esa confianza debería decirle al instrumento **dónde mirar después**.

## 3. La idea (4 módulos + 3 mejoras fijas)

### Módulo A — Relleno por conjunto de métodos
Promedio ponderado (pesos por tipo de hueco) de:
1. relleno suave (biharmónico, scikit-image);
2. proceso gaussiano / interpolación RBF;
3. interpolación entre líneas vecinas, con corrección de desfase por línea (para `scan_lines` y `cutoff`);
4. **[Mejora 1] prior de red cristalina para STEM:** se estiman los vectores de la red con la autocorrelación/FFT de la zona conocida y se rellena con el promedio de celdas unidad vecinas; la varianza entre celdas es una incertidumbre con base física;
5. **[Mejora 2] red neuronal pequeña** (U-Net o CNN chica, CPU) entrenada de forma autosupervisada sobre las zonas conocidas, como un miembro más del conjunto; varios inicios dan dispersión.

### Módulo B — Incertidumbre calibrada y explicable
- std = escala × combinación de: distancia al dato conocido más cercano, gradiente local (bordes y paredes de dominio) y desacuerdo entre métodos.
- Los pesos de la combinación se ajustan por conjunto de datos y se **muestran en una tabla** (interpretable).
- **Calibración por tipo de hueco:** se crean huecos sintéticos del mismo tipo sobre los píxeles conocidos, se mide el error y se ajusta la escala hasta que la cobertura (50/80/90/95 %) coincida con la nominal.
- Metas: `coverage_90` entre 0.85 y 0.95, `calib_error` bajo, |error|/std ≈ 1 o menos. (Metas, no resultados.)

### Módulo C — Ciclo de decisión: simulación de re-escaneo
- Se simula el escaneo con los píxeles conocidos (gemelo digital mínimo del escáner de líneas).
- Con un presupuesto de líneas, se eligen para re-escanear las más inciertas y se compara contra elegir al azar y contra espaciado uniforme.
- Salida: curva error vs. líneas medidas y una frase cuantificada: "con N % menos líneas se logra el mismo error".

### Módulo D — Visor interactivo público
Página única (`index.html`) con: original, máscara, relleno, mapa de incertidumbre, control del presupuesto de re-escaneo y la tabla de pesos. Publicada como página estática para que los jueces la abran sin iniciar sesión.

### [Mejora 3] Diagnóstico "dónde falla"
Para cada tipo de hueco: mapas de error del servidor (`save_error_maps`) y propios, con una frase honesta sobre el modo de fallo (por ejemplo, regiones grandes y `cutoff` no tienen información cercana, y la incertidumbre alta ahí es el comportamiento correcto).

## 3b. Mejoras v2 (para subir la nota, alcance fijo)
1. **Red entrenada con huecos sintéticos** (en vez de solo métodos clásicos): U-Net chica entrenada sobre las zonas conocidas de las 122 imágenes, con máscaras de los 6 tipos, un modelo por tipo de hueco. Es la palanca principal de precisión.
2. **Incertidumbre heterocedástica:** la misma red predice media y log-varianza (pérdida gaussiana), y luego se recalibra por tipo de hueco con conformal/escala. Mejora crps y calibración.
3. **Plausibilidad física medida, no solo dicha:** por conjunto, una métrica en el resumen — nitidez de paredes de dominio (PFM), forma de granos (topografía), periodicidad de la red por picos de FFT (STEM), continuidad por línea (AFM/KPFM).
4. **Regla de parada:** con la incertidumbre total se decide cuándo dejar de re-escanear ("know when to stop").
5. **Los 5 conjuntos de datos**, no un subconjunto, para mostrar generalidad.
6. **Opcional si sobra:** el mismo motor sobre el reto hermano 1.2 (otro formulario, mismo equipo).

## 4. ¿Es una copia? No
Está **inspirada** en patrones de ediciones anteriores, no copiada de un proyecto:
- ciclo de decisión autónomo (ganadores generales 2025),
- modelo interpretable (1.er lugar 2025),
- entrega interactiva en sitio web (2.º lugar 2025, Mejor Interactividad 2025),
- método reproducible (premio estudiantil 2024).

Lo propio de TRUST-SCAN es la **combinación**: incertidumbre calibrada y medida contra un servidor con verdad oculta, y usada para decidir cuánto escaneo se ahorra, con la explicación visible.
Límite honesto: en 2025 existió un proyecto de escaneo adaptativo de AFM (Smartscan, sin premio). Adaptar el escaneo no es nuevo; lo que aportamos es la calibración medida y la curva de ahorro.

## 5. Entregables (formulario Tally)
- **Código:** repo público de GitHub con README y cuaderno de Colab que corre de punta a punta.
- **Resumen:** Google Docs o PDF, máximo 2 páginas, con método, por qué es físicamente razonable y dónde falla.
- **Video:** YouTube (público o no listado), 2–3 minutos máximo.
- **Sitio:** enlace al visor (página estática).
- Todos los enlaces públicos y sin iniciar sesión. Declarar el trabajo previo al hackathon (ninguno) y citar el cliente oficial y los datos del reto.

### Guion del video (2–3 min)
1. 15 s: el problema y el reto 1.27.
2. 45 s: el método (conjunto + incertidumbre + calibración).
3. 45 s: resultados en el visor (relleno, mapa de incertidumbre).
4. 30 s: ciclo de re-escaneo y la frase de ahorro.
5. 20 s: dónde falla.

## 6. Premios a los que apunta
Mejor equipo estudiantil (MSA), Theia ("aplicación sobresaliente de IA en microscopía") y, por el visor, un premio de interactividad si existe. Sin promesas: no hay rúbrica publicada.

## 7. Orden de construcción y puntos de corte
Cada punto es una entrega válida por sí solo.
1. Datos + relleno suave + primera puntuación (corte mínimo).
2. Incertidumbre + calibración.
3. Conjunto de métodos + prior de red para STEM.
4. Red neuronal pequeña.
5. Simulación de re-escaneo.
6. Visor + diagnóstico "dónde falla".
7. Resumen, video, formulario. Hacerlo antes de las 00:59 (hora de Bolivia) del 18 de dic.

## 8. Riesgos
- Sin experiencia profunda de física del microscopio: se compensa con priors simples y diagnóstico honesto.
- El servidor de puntuación (Hugging Face) podría saturarse: guardar resultados locales.
- No se sabe cómo pesará el jurado la nota del servidor frente a la entrega.
