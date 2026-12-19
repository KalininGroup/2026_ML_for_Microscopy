

**El fallo grave es confundir incertidumbre del bosque con capacidad de decidir cuándo parar.** Estáis evaluando un estimador de fracción, pero el reto exige una política de adquisición y abstención.

**Verificado en las cifras aportadas:** AsCast–Detail–Nital tiene verdad 62 %, predicción barata 28 % y riesgo 0,39. Q980_0h_WC–Detail–Nital tiene verdad 42 %, predicción 42 % y riesgo 0,38. Riesgos prácticamente iguales acompañan resultados radicalmente distintos. Además, las 5 reglas ensayadas no superan al azar. **Inferido:** la duda media no detecta adecuadamente el error sistemático entre especímenes. Llamarla «confianza» sin calibración sería engañoso; tampoco basta con que identifique algunas imágenes difíciles: debe anticipar dónde comprar otra vista ayuda.

**La vista cara no resuelve el problema dominante.** Verificado: el error agregado pasa de 11,82 a 11,13, con adquisición de dwell alto unas 25 veces más cara. En AsCast–Overview–Nital, la predicción pasa de 31 % a 27 % frente a verdad 41 %. **Inferido:** estáis pagando por reducir ruido cuando una parte importante del fallo parece ser transferencia entre condiciones o especímenes. No hay evidencia aportada de que la mejora media justifique ese coste.

**La evaluación “final” ya no permite una afirmación limpia de generalización.** Verificado: el desarrollo utilizó los 3 especímenes y sus resultados finales ya se observaron. Congelar ahora evita más contaminación, pero no borra la anterior. Tampoco hay 48 observaciones independientes: las vistas comparten regiones y especímenes. **Desconocido decisivo:** cuánto influyeron esas observaciones en la selección del método y del protocolo.

**El diagnóstico con cortes óptimos invita a una conclusión incorrecta.** Obtener 4,1 con intensidad suavizada no demuestra que exista un umbral recuperable sin máscara. Además, maximizar IoU no equivale a minimizar error de fracción. **Inferido:** puede orientar investigación futura, no justificar otra búsqueda oportunista ahora.

**Con las horas restantes:**

- Congelad método, reglas y separación de datos. Documentad explícitamente la contaminación; ningún umbral nuevo debe salir de esta tabla.
- Auditad correspondencia de vistas y máscaras, registro espacial, definición de carburo y cálculo de costes. **Desconocido decisivo:** si el coste de mejorar incluye la vista inicial y qué representa exactamente «B cara».
- Priorizad la curva error–coste–cobertura y todos los comparadores oficiales, mostrando también paradas erróneas y resultados por espécimen. No ocultéis fallos mediante abstención masiva.
- Si ninguna política supera al azar, declaradlo. Entregad una política ejecutable con esa limitación, no una promesa de confianza.
- Reservad tiempo para reproducibilidad, explicación y vídeo: una demostración honesta del límite encontrado vale más que otra variante seleccionada sobre datos ya vistos.
