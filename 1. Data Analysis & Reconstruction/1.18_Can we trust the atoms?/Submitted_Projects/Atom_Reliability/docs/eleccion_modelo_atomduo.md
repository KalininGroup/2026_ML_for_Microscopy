# Por qué AtomDuo: elección de red, receta y modelo dual

Documento para Oscar (resumen de 2 páginas) y para el jurado.

**Todas las cifras de este documento son de validación**, es decir, de las imágenes que usamos para elegir el método. Se midieron con el **buscador y el evaluador oficiales del reto**. Los resultados del test final (`ladder` test, 10 imágenes `experimental` y Wei) están en `final_results/` y **no se usaron para elegir nada**.

Casi todo es una sola semilla, así que diferencias menores que 0,003 pueden ser azar.

## 1. De dónde sale cada número
Cada columna de las tablas dice entre corchetes de qué conjunto viene: **[A]**, **[B]**, **[C]**, **[D]** o **[E]**.

| Clave | Conjunto | Qué es | ¿Tiene posiciones correctas? | ¿Se usó para entrenar? |
|---|---|---|---|---|
| **[A]** | `ladder` validation, del dataset ParticleLocSeg | 1152 imágenes sintéticas: 96 escenas × 12 niveles de ruido, con el ruido que trae el reto | Sí | No |
| **[B]** | Las mismas 96 escenas de [A] con **nuestro ruido realista** | Conteo de electrones, rastro horizontal de barrido y fondo, medidos en series reales. Se parece al ruido con el que entrenamos, así que **nos favorece** | Sí | No |
| **[C]** | Serie real `in_situ_particle` de ParticleLocSeg (la llamamos `in_situ`) | Fotos reales de microscopio, las más ruidosas. Se evalúa una toma de cada dos | **No.** La referencia es el buscador oficial sobre el promedio de tomas vecinas: es aproximada | Solo en los modelos marcados con † (tomas 0 a 109, sin posiciones) |
| **[D]** | Prueba de columnas borradas sobre escenas de [B] | Borramos columnas enteras hasta el fondo y contamos cuántas vuelve a dibujar el método | Sí: sabemos qué columnas borramos | No |
| **[E]** | Prueba de columnas borradas sobre la serie real `particle_1` de ParticleLocSeg | Igual que [D], pero en fotos reales | Sí: sabemos qué columnas borramos | **Nunca** |

**Cómo leer las cifras:**
- **F1:** resume columnas perdidas e inventadas. 1 es perfecto.
- **Error:** distancia media entre cada columna encontrada y su centro real, en píxeles.
- **Repinta:** porcentaje de columnas borradas que el método vuelve a dibujar. Más bajo es mejor.

## 2. Mensaje en tres líneas
1. **La receta de entrenamiento pesa más que la red.** Con la misma ResUNet, el F1 en [B] pasa de 0,776 a 0,973.
2. **Restormer gana por poco, pero donde más importa:** es la mejor en la serie real más ruidosa ([C] 0,669; la siguiente, 0,621).
3. **Usamos dos redes porque cada una falla en un sitio distinto.** El repintado no se arregla con la arquitectura sino entrenando contra él: [E] 70 % → 12 %.

## 3. Tabla 1. Misma receta, distinta red
Todas aprenden a devolver una imagen limpia, con la misma receta y el mismo buscador.

| Red | F1 [A] | Error [A], px | F1 [B] | F1 [C] |
|---|---:|---:|---:|---:|
| **Restormer** (Zamir et al., CVPR 2022) | **0,988** | 0,316 | **0,975** | **0,669** |
| KBNet | **0,988** | 0,329 | 0,965 | 0,567 |
| ResUNet | 0,986 | **0,313** | 0,973 | 0,616 |
| NAFNet | 0,986 | 0,319 | 0,965 | 0,486 |
| U-Net | 0,977 | 0,332 | 0,961 | 0,572 |
| MambaIR | 0,970 | 0,318 | 0,967 | 0,621 |
| *Gaussiano oficial del reto (sin red)* | *0,960* | *0,459* | *0,709* | *0,310* |

**Segunda semilla:** Restormer 0,989 / 0,306 / 0,973 / 0,651; ResUNet 0,985 / 0,313 / 0,972 / 0,613. El orden se mantiene.

**Por qué Restormer:**
- Empata o gana en [A] y [B].
- Es la mejor en [C], que es justo donde limpiar hace falta.
- Su atención mira la imagen entera, no solo un vecindario, y una red cristalina se repite en toda la imagen.
- Entrenarla tarda 51 min, frente a 11 min de la ResUNet. Por eso usamos la ResUNet para probar ideas rápido.

## 4. Tabla 2. Misma red, receta básica frente a nuestra receta
**Receta básica:** la del notebook de Oscar, es decir, 99 pares de imágenes del reto y pérdida L1 suave más bordes.

| Red y forma de entrenarla | F1 [A] | F1 [B] | F1 [C] | Repinta [D] |
|---|---:|---:|---:|---:|
| ResUNet, receta básica | 0,968 | 0,776 | 0,344 | **4 %** |
| ResUNet, 6000 escenas de `training` con la pérdida básica | 0,980 | 0,787 | 0,300 | 10 % |
| **ResUNet, nuestra receta completa** | **0,986** | **0,973** | **0,616** | 18 % |
| NAFNet, receta básica | 0,968 | 0,731 | 0,308 | 8 % |
| NAFNet, nuestras escenas con solo pérdida L1 | 0,980 | 0,780 | sin medir | 8 % |
| **NAFNet, nuestra receta** | **0,986** | **0,969** | **0,494** | 19 % |

**Lectura:**
- **Más imágenes no bastan:** [B] pasa solo de 0,776 a 0,787. Lo que sube [B] y [C] es el ruido realista y la pérdida por columnas.
- **El precio:** la red aprende a completar el patrón cristalino y repinta más ([D] 4 % → 18 %). Por eso existen el paso contra el repintado (Tabla 4) y la marca verde o roja.

## 5. Tabla 3. Qué aporta cada mejora de la receta
Las mejoras se midieron en orden, cada una sobre la red que usábamos en ese momento, así que **no se suman entre sí**.

| # | Mejora | Qué cambia | Efecto medido | Dónde |
|---|---|---|---|---|
| 1 | **Pérdida por columnas** | Además de parecerse a la imagen limpia (L1), castiga perder, inventar y mover columnas | F1 0,780 → 0,944; repinta más, 8 → 16 % | [B], [D] |
| 2 | **Entrenar con defectos** | Quita y mueve columnas en el 80 % de las escenas de entrenamiento | Repinta 54 → 21 % | Columnas borradas en escenas de validación (prueba temprana, 15 dic) |
| 3 | **Ruido realista** | Conteo de electrones, rastro horizontal y fondo | F1 0,944 → 0,958 | [B] |
| 4 | **Peso bajo de la pérdida por columnas** (0,03) | Menos presión por dibujar columnas | F1 0,982 → 0,985; repinta 24 → 21 % | [A], [D] |
| 5 | **Lacunaridad en la pérdida** (José Omar Arzabe Maure) | La imagen limpia debe repartir sus huecos como la original | F1 +0,011 (2 semillas) | [B] |
| 6 | **Restormer** en lugar de NAFNet | Atención sobre toda la imagen | F1 0,969 → 0,978 | [B] |
| 7 | **Mitad del entrenamiento sin rastro horizontal** | Que la red no confunda grano parejo con columnas | F1 0,979 → 0,988 en [A]; 0,633 → 0,674 en [C] | [A], [C] |
| 8 | **Tomas reales sin posiciones** | Ajuste fino con tomas de `in_situ` y `grain_boundary` | F1 0,668 → 0,732 en tomas de [C] no usadas | [C] |
| 9 | **Columnas borradas en tomas reales** | Se borran columnas a mano en esas tomas y se castiga redibujarlas | Repinta 70 → 12 % | [E] |
| 10 | **Revisión con la imagen cruda** | 20 señales por columna dan una probabilidad: verde o rojo, nunca borra | De 43 columnas repintadas en 288 pruebas, solo 2 quedan en verde | 288 pruebas sintéticas de columnas borradas (`erased_columns_flags.csv`) |

**Probado y descartado:**
- promediar varias redes del mismo tipo;
- dimensión fractal en la pérdida (ubica peor que la lacunaridad);
- FRC y distancia entre vecinos;
- PCA y BM3D, que fallan con ruido real;
- escenas 3D, que solo sirven para visualizar;
- mapa de ediciones (va al anexo);
- huecos de Delaunay, con una precisión del 0,7 %.

## 6. Tabla 4. Por qué dos redes
| | Red que limpia, sola | Red que localiza, sola | Promedio de las dos, sin el paso 9 | **AtomDuo** (promedio + paso 9) |
|---|---:|---:|---:|---:|
| F1 [A] | 0,988 | 0,989 | **0,992** | **0,992** |
| Error [A], px | 0,316 | **0,264** | 0,275 | 0,273 |
| F1 [B] | 0,975 | 0,962 | **0,976** | 0,975 |
| F1 [C] | 0,669 | 0,479 | 0,688 † | 0,687 † |
| Repinta [E] | 63 % | 59 % | 70 % | **12 %** |

† Entrenó con otras tomas de esa misma serie, sin posiciones.

**Cómo se combinan:** las dos salidas se normalizan y se **promedian píxel a píxel, mitad y mitad**. Esa imagen pasa al buscador oficial, sin cambios.

**Lectura:**
- **La red que localiza ubica mejor** (0,264 frente a 0,316 px), porque va directo a la posición sin reconstruir intensidades. Pero se cae con ruido real: 0,479 en [C].
- **La red que limpia resiste el ruido real**, pero ubica peor.
- **El promedio toma lo mejor de cada una:** el F1 más alto, casi la precisión de la que localiza y la resistencia de la que limpia.
- **El promedio no arregla el repintado** (70 %). Lo arregla el paso 9: 12 %, por debajo del gaussiano oficial, que repinta 18 % en [E].

**Cautela:** el borrado del entrenamiento y el de la prueba se parecen, así que parte de la mejora puede ser que la red reconozca el truco. En otra foto real (BiFeO3, Zenodo 4555979), con otro tipo de borrado, mejora menos: 73 → 47 %.

## 7. Frente a modelos publicados
| Modelo | F1 [A] | F1 [B] | Repinta [D] |
|---|---:|---:|---:|
| U-Net de los autores del dataset | **0,992** | 0,754 | 36 % |
| AtomSegNet (publicado, afinado) | 0,991 | 0,840 | 32 % |
| **AtomDuo** | **0,992** | **0,975** | **10 %** |

Los modelos publicados igualan a AtomDuo en [A], pero caen con ruido parecido al real y repintan tres veces más. Ojo: [B] es nuestro ruido y nos favorece.

## Fuentes
- `docs/reto_1.18_leaderboard.md`: 72 modelos medidos en [A], [B], [C] y [D].
- `docs/reto_1.18_unificacion.md` §5: mejoras en orden.
- `docs/reto_1.18_mapa_y_fisica.md` §8: paso 9.
- `entrega/WRITEUP.md` §5.
- `entrega/validation_results/erased_columns_bench.csv`: [D] y [E].
