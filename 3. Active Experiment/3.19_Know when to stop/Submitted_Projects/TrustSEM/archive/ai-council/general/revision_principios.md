

1) **Más sólida: D.** Es la única que convierte la pregunta en un plan ejecutable y honesto para 3 novatos con CPU: congela el método, propone un primer paso concreto y barato (curva error-cobertura por riesgo con validación cruzada leave-one-out y 1000 permutaciones, solo numpy), exige reproducibilidad y trata el resultado negativo como entregable legítimo, sin calibrar sobre la tabla final.

2) **Mayor punto ciego: B.** Su mejor idea (promediar B+GMM y el umbral de riesgo 0,42) nace de leer la tabla final ya vista —justo lo prohibido—; decir "validar en pliegues de desarrollo" no limpia el origen de una idea minada sobre n=12. Es el consejo más tentador y el más expuesto a un falso positivo.

3) **Pasaron por alto TODAS:** operacionalizar la rúbrica oficial. Ninguno traduce a números "siempre bajo"/"siempre alto" (las políticas extremas que definen si el método es útil) ni convierte la tolerancia de 5 puntos en un gate reportable (cuántas de las 12 paradas quedan dentro de tolerancia). Todas prometen curvas y honestidad, pero ninguna compromete el entregable contra los comparadores extremos ni contra la puerta de calidad que es, literalmente, el criterio de éxito.
