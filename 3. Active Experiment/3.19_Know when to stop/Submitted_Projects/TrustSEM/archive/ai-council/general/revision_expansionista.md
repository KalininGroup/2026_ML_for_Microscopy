

1) **La más sólida es E.** Es la única que desmonta la conclusión más peligrosa del lote: que el "oracle" de 4,1 puntos implica un umbral recuperable en producción (maximizar IoU ≠ minimizar error de fracción, y el corte óptimo se calcula *con* la máscara). Además detecta la contaminación de la evaluación final y la no independencia de las 48 vistas. A y B montan su plan sobre ese techo de 4,1 como si fuera alcanzable.

2) **Mayor punto ciego: A.** Su "hallazgo" de discrepancia entre tabla y resumen es un error aritmético: la media de |verdad−B barata| de las 12 filas es ~11,7, coherente con 11,82. Esa falsa alarma distorsiona su análisis, y su recomendación (a) —recalibrar el corte por región con CV sobre 3 especímenes— es exactamente el ajuste oportunista que E prohíbe.

3) **Pasado por alto por todas:** sustituir la duda del bosque por un score de dominio (distancia en rasgos o histograma al conjunto de entrenamiento) como puerta de calidad, y predecir el *beneficio* de la vista cara (value of information), no el error. Nadie analiza por qué fallaron las 5 reglas: fallan si predicen dificultad adquirible... es decir, si predicen error en vez de ganancia. Con 12 regiones eso solo puede ilustrarse, jamás validarse.
