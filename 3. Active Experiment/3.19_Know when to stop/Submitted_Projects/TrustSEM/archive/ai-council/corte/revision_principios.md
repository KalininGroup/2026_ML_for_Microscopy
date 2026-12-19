

**1) La más sólida es A.** Es la única que (a) confirma el diagnóstico con los números correctos —oráculo 4,1/6,0 frente a 11,8 reales—, (b) da dos ideas realmente implementables en <60 líneas con refutación numérica prefijada (MAE > 11,82) y (c) responde "sí" con coste acotado y plan de fallback honesto. E la complementa bien: su "dato decisivo" (dispersión de los cortes de oráculo y su correlación con estadísticos sin etiquetas) es exactamente el experimento que decide la viabilidad antes de invertir.

**2) El mayor punto ciego está en D.** Solo ofrece UNA idea cuando pedían dos, y esa idea (umbral por gradiente de borde) es la más frágil: el propio D admite que confundirá carburo con relieve de ataque o ruido, justo lo que los datos muestran (Nital vs Vilella cambian la apariencia). Su "no" es rígido y no propone el chequeo barato que C y E sí sugieren.

**3) Todas pasaron por alto lo mismo.** El "corte óptimo por imagen" ajusta un umbral libre por imagen: 12 parámetros para 12 imágenes. El 4,1 es un techo memorizado, no evidencia de que exista una regla de pocos parámetros. Nadie cuantificó cuánto del salto 4,1→11,8 es recuperable con una regla de 1-2 parámetros, que es la pregunta real.
