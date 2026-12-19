

1) **Más sólida: C.** Es la única que matiza que la máscara es aproximada, así que el 4,1 es un techo optimista. Detecta el sesgo de prevalencia en la tabla: AsCast se subestima y Q980_9h_AC se sobreestima. Fija criterios de refutación antes de mirar y valida solo con el desarrollo. Propone un tope de 3 horas y deja el resto para los entregables. D también es sólida: es la más rigurosa sobre el oráculo y la contaminación de la evaluación final.

2) **Mayor punto ciego: E.** Dice que "lectura correcta, incluso conservadora" y que el techo de la recompensa es "enorme". Pasa por alto que el oráculo usa las máscaras, que Otsu y otros 7 intentos ya fallaron, y que la evaluación final ya está vista. Su idea A aprende un umbral a partir de solo 8 imágenes de 2 especímenes. A tiene un punto ciego parecido. Su refutación es "MAE > 11,82", pero ese número viene de la evaluación final, y el ajuste con ese resultado es justo lo que se prohíbe. B (la idea de A) no es de la misma familia, pero su criterio de éxito sí.

3) **Lo que pasaron por alto TODAS:**
- Los umbrales óptimos por imagen podrían ser casi constantes, o depender del espécimen. Solo C y E lo mencionan como dato que falta, y ninguna lo mide antes de proponer nada.
- Ninguna cuestiona que la verdad sea aproximada y que el error de 11 puntos pueda ser en parte ruido de etiqueta.
- Ninguna señala que el reto premia no abstenerse en casi todo. Con n=3 especímenes, un "no" sin evidencia nueva también es una apuesta.
- Ninguna propone la comparación de coste honesta: el "no" cuesta horas ahorradas, el "sí" cuesta contaminación.
- Ninguna considera usar el IoU real, solo el error de fracción.
