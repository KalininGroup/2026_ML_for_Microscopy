

**Lo que no se entiende**

1. **¿Qué significa "error" en la tabla?** La columna "verdad %" vs "B barata %" sugiere error absoluto en puntos porcentuales (ej. AsCast Detail Nital: verdad 62, B barata 28 → error 34). Pero el resumen dice "constante 14,26 puntos de error; B barata 11,82". Esas cifras no cuadran con la tabla (la media de |verdad-B barata| en la tabla es ~14,5, no 11,82). **Verificado**: la tabla y el resumen usan métricas distintas o agregan distinto. **Inferido**: el "error" del resumen es MAE sobre las 12 regiones; la tabla muestra predicciones puntuales.

2. **¿El "riesgo de B" (0,33–0,53) es incertidumbre calibrada o solo entropía media del bosque?** Si no está calibrado, la regla "pedir otra vista si riesgo > umbral" no tiene base. **Verificado**: el texto dice "riesgo = duda media del bosque" — sin calibración mencionada.

3. **¿Por qué el método no supervisado (mezcla gaussiana) gana en 4/12 regiones y pierde en 8?** No hay análisis de cuándo falla cada uno. **Inferido**: el no supervisado no usa etiquetas, pero a veces acierta más que el supervisado entrenado en otro espécimen.

**Lo obvio que nadie dice**

- **El oracle (diagnóstico con máscaras) demuestra que el problema es el corte de probabilidad, no los rasgos**: con solo intensidad suavizada y corte óptimo por imagen, error 4,1. El RF entrenado en mismo espécimen llega a 2,5. **La brecha real es la decisión de umbral**, no el modelo.
- **Las 5 reglas para pedir otra vista "no superan a elegir al azar"** → el disparador de coste (dwell alto) está roto. Sin eso, no hay "saber cuándo parar", solo "parar ya".
- **Entrenar con 1 espécimen y probar en otro da 14 puntos de error (IoU 0,59)**. Eso es el escenario real (especimen nuevo). El método B barata (11,82) usa 2 para entrenar — **no es el mismo setup**.
- **45 horas, 3 novatos, CPU only**. Cualquier cosa que requiera ajuste fino, ensambles complejos o búsqueda de hiperparámetros es irreal.

**Qué preguntaría un jurado no experto**

1. "Si el oracle con intensidad suavizada da error 4,1, ¿por qué no entregan ese corte fijo por imagen como baseline y ya?"
2. "¿Cómo van a calibrar el 'riesgo' para que pedir otra vista no sea aleatorio?"
3. "El espécimen retenido: ¿tiene mismo aumento/ataque que la tabla? Si no, ¿cómo generalizan?"
4. "¿El video y la explicación de 1-2 páginas muestran **decisiones** (cuándo pedir vista cara, cuándo abstenerse) o solo curvas?"

**Dato decisivo que falta**: ¿Cuál es la distribución de coste real? "Dwell alto unas 25× más caro" — pero ¿cuál es el presupuesto total por región? Sin eso, la curva error-coste-cobertura es decorativa.

**Con las horas que quedan**: (a) calibren el corte de probabilidad por región usando validación cruzada leave-one-specimen-out; (b) descarten "pedir otra vista" si no hay regla que gane a azar — entreguen "aceptar/abstenerse" con riesgo calibrado; (c) usen el método no supervisado como fallback barato para regiones donde el RF falla sistemáticamente (Overview bajo Nital/Vilella); (d) filmen el video mostrando la tabla de decisiones, no el código.
