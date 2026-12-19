# Pregunta al consejo (específica)
El diagnóstico sugiere que la imagen contiene la información y que falla decidir DÓNDE CORTAR (qué píxeles son carburo) en una imagen de un espécimen nuevo, sin etiquetas.
1) ¿Es correcta esa lectura del diagnóstico?  2) ¿Cómo se podría elegir el corte sin etiquetas? Máximo 2 ideas, cada una implementable en menos de 60 líneas, con criterio numérico de refutación.  3) ¿Vale la pena intentarlo ahora, sí o no, y por qué? Es legítimo responder que no.

## El reto (oficial)
Microscopy Hackathon 3, reto "Know when to stop". De imágenes de microscopio electrónico (SEM) de una fundición de alto cromo hay que estimar la fracción de área de carburo eutéctico, dar una confianza, y decidir: aceptar, pedir otra vista (cada vista cuesta) o abstenerse.
Vistas por región: detector BSE o SE, con dwell bajo (0,3-0,5 µs) o alto (10 µs, unas 25 veces más caro). Se empieza con BSE de dwell bajo.
Éxito: un compromiso útil error-coste-cobertura frente a media de entrenamiento, siempre bajo, siempre alto, mejoras al azar con igual presupuesto y una puerta de calidad. No hay puntuación única. Se deja fuera un espécimen entero. "Un método debe reconocer los casos difíciles, no descartar casi todo". "5 puntos" es la tolerancia para llamar errónea a una parada, no una meta.
Entregables: método ejecutable, gráfico error-coste-cobertura, explicación de 1-2 páginas, video de ~2 minutos, código abierto. Las máscaras de referencia son aproximadas (clasificador WEKA + corrección experta usando SE y BSE). Plazo: unas 45 horas.
Equipo: 3 estudiantes sin experiencia previa en ML ni microscopía, con asistentes de IA; CPU, sin GPU (numpy, scipy, scikit-learn).

## Datos
3 especímenes (AsCast: como se fundió; Q980_0h_WC y Q980_9h_AC: con tratamientos térmicos distintos), 4 regiones cada uno (aumento Overview o Detail x ataque químico Nital o Vilella). En total 12 máscaras y 48 imágenes de 1024x1024. Existe además el dataset completo: 774 imágenes de las mismas muestras con otros microscopios y voltajes.

## Método principal (B)
Random forest por píxel, 14 rasgos multiescala pasados a rango 0-1 dentro de cada imagen, entrenado con los especímenes de entrenamiento; fracción = píxeles con probabilidad > 0,5; riesgo = duda media del bosque.

## Resultados
Evaluación final (entrena con 2 especímenes, prueba el tercero; ejecutada UNA vez y ya vista; no es del todo independiente porque el desarrollo usó los 3): constante 14,26 puntos de error; B barata 11,82; B cara 11,13; un método no supervisado (mezcla gaussiana por imagen) 12,01.
Desarrollo (entrena con 1 espécimen): constante 15,36; B 13,96. Píxel a píxel (IoU): mismo espécimen 0,69 (7,2 puntos de error de fracción); otro espécimen 0,59 (14,0).
Diagnóstico usando las máscaras (no alcanzable en uso real): eligiendo en cada imagen el corte que maximiza el IoU, el error sería 4,1 con solo la intensidad suavizada, 6,0 con B entrenado en otro espécimen y 2,5 con B entrenado en el mismo.
Probado sin éxito: umbral de Otsu; 5 reglas para decidir cuándo pedir otra vista (ninguna supera a elegir al azar); datos extra de otras condiciones; usar SE y BSE juntas; corregir la prevalencia sin etiquetas; autoentrenamiento; predecir la fracción desde el histograma; mezclar con la media.

## Resultados por región en la evaluación final
| espécimen | aumento | ataque | dwell bajo (µs) | verdad % | B barata % | B cara % | riesgo de B | no supervisado % |
|---|---|---|---|---|---|---|---|---|
| AsCast | Detail | Nital | 0,3 | 62 | 28 | 27 | 0,39 | 18 |
| AsCast | Detail | Vilella | 0,5 | 46 | 37 | 37 | 0,33 | 52 |
| AsCast | Overview | Nital | 0,3 | 41 | 31 | 27 | 0,39 | 52 |
| AsCast | Overview | Vilella | 0,5 | 33 | 26 | 22 | 0,36 | 49 |
| Q980_0h_WC | Detail | Nital | 0,3 | 42 | 42 | 41 | 0,38 | 53 |
| Q980_0h_WC | Detail | Vilella | 0,5 | 40 | 41 | 38 | 0,34 | 36 |
| Q980_0h_WC | Overview | Nital | 0,3 | 22 | 35 | 33 | 0,42 | 46 |
| Q980_0h_WC | Overview | Vilella | 0,5 | 27 | 30 | 28 | 0,39 | 25 |
| Q980_9h_AC | Detail | Nital | 0,3 | 28 | 39 | 38 | 0,52 | 33 |
| Q980_9h_AC | Detail | Vilella | 0,5 | 19 | 41 | 38 | 0,42 | 34 |
| Q980_9h_AC | Overview | Nital | 0,3 | 21 | 37 | 34 | 0,53 | 21 |
| Q980_9h_AC | Overview | Vilella | 0,5 | 22 | 36 | 31 | 0,47 | 17 |

Con 3 especímenes, diferencias de 1-2 puntos pueden ser azar. Nada debe ajustarse usando los resultados de la evaluación final.
