

1) **La más sólida: E.** Es la única que separa lo verificado de lo inferido sin salirse de las cifras. Además cita un contraejemplo concreto: AsCast Detail Nital y Q980_0h Detail Nital tienen riesgo 0,39 y 0,38, pero errores muy distintos. También recuerda que la evaluación final ya está contaminada. Avisa de que el IoU óptimo no equivale al mínimo error de fracción, y de que el techo de 4,1 puede no ser recuperable sin máscara. D queda cerca por su plan operativo y su honestidad.

2) **Mayor punto ciego: A.**
- Afirma que la tabla y el resumen "no cuadran". Es un error probable de lectura: las medias por espécimen (entrena con 2, prueba el tercero) no tienen por qué coincidir con el MAE sobre las 12 regiones.
- Trata el oracle de 4,1 como una brecha real de umbral y propone calibrar un corte por región. Eso es inviable sin etiquetas.
- Propone el GMM como "fallback" mirando la tabla final. Eso es ajustar con resultados ya vistos, lo que el prompt prohíbe.

B también ajusta mirando la tabla (mezcla B+GMM, umbral de riesgo 0,42), aunque dice que validaría en desarrollo.

3) **Lo que pasaron por alto TODAS:**
- Un abstenerse con costes explícitos y la regla de decisión que el reto exige. Ninguna propone cómo puntuar la parada: error aceptado frente a cobertura frente a coste, con la tolerancia de 5 puntos como criterio de "parada errónea".
- Con solo 12 regiones y 3 especímenes, falta incertidumbre estadística: intervalos por bootstrap de espécimen y una prueba de que el modelo supera a la constante.
- Todas dejan sin resolver cómo se compara con el azar a igual presupuesto en el gráfico. D lo menciona, pero no lo concreta.
- Nadie propone una verificación mínima de que el código se ejecuta de principio a fin desde cero.
- Nadie plantea que el sesgo por espécimen pueda ser un artefacto de máscaras aproximadas. Solo B lo roza.
