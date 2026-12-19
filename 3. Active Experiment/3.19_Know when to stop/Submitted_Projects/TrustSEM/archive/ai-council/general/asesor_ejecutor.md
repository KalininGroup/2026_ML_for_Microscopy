

**EL EJECUTOR: qué hacer con ~45 h, 3 personas, CPU**

**Lo que creo que se pasa por alto (inferido, salvo donde se indique)**

1. **El entregable es el reto, no el RMSE.** Verificado: no hay puntuación única, y lo que se pide es un compromiso error-coste-cobertura que sepa reconocer casos difíciles. Con las cifras dadas, B (11,82) apenas supera a la constante (14,26). Además, 5 reglas de "pedir otra vista" no superan al azar. Un resultado negativo bien documentado es entregable, y puede ser más sólido que un método que parece funcionar.

2. **El riesgo de B sí parece informativo en una dirección, y no se ha explotado.** En la tabla, Q980_9h_AC tiene el riesgo más alto (0,42-0,53) y es donde B falla más: predice 36-41% frente a una verdad de 19-28%. Los demás especímenes tienen un riesgo de 0,33-0,42. Es una observación sobre una sola tabla y sobre 12 puntos, y la ya vista evaluación final no debe usarse para ajustar nada. Aun así, sugiere la hipótesis "abstenerse si el riesgo es alto". Esa hipótesis se tiene que fijar y validar en desarrollo, con validación cruzada dejando fuera un espécimen. No se puede calibrar un umbral con la tabla final.

3. **Hay un sesgo sistemático de espécimen.** B sobreestima en Q980 y subestima en AsCast. El diagnóstico dice que el corte por imagen daría 4,1 con la intensidad suavizada. Eso indica que el problema es la calibración del umbral entre imágenes, no los rasgos. Probaron corregir la prevalencia sin etiquetas, y no funcionó. Eso se acerca a un límite estructural de los datos: con 3 especímenes, un cambio de dominio no se puede aprender.

4. **La pregunta de fondo es qué significa "abstenerse" aquí.** Si un método que se abstiene en el 100% es trivialmente "seguro", cuenta la cobertura. El gráfico debe mostrar la curva error frente a cobertura variando el umbral de riesgo, con la línea del azar con igual presupuesto. No hace falta una cifra única.

**Plan (primer paso concreto)**

- **Lunes 9:00, persona 1:** con la validación cruzada dejando un espécimen fuera, ya existente en desarrollo, calcular la curva error-cobertura ordenando por riesgo de B. Comparar con el orden aleatorio, 1000 permutaciones. Es solo numpy y no necesita entrenar nada nuevo. Si la curva no supera al azar, se reporta tal cual.
- **Persona 2:** gráfico final y código limpio y ejecutable (`py_compile`, un script que reproduzca la tabla). Reproducibilidad por encima de mejoras marginales.
- **Persona 3:** explicación de 1-2 páginas y guion del vídeo. Estructura: qué se intentó, qué falló y por qué, y qué se puede afirmar con 3 especímenes. Incluir la limitación de que la evaluación final se ejecutó una vez, no es del todo independiente y las diferencias de 1-2 puntos pueden ser azar.

**Sin camino claro (lo digo sin rodeos)**
- Mejorar los rasgos: no hay evidencia de que sea el cuello de botella (6,0 frente a 11,8 sugiere que el problema es el corte).
- Más modelos o datos extra: ya se probó sin éxito.
- Decidir "pedir otra vista" con una regla que supere al azar: 5 intentos fallidos. No dedicar más de unas 4 h.

**Dato decisivo que falta:** el coste real de la vista cara (aquí solo se dice "unas 25 veces" el dwell) y si B cara tiene un beneficio medible por región. En la tabla, el beneficio es de 0-4 puntos, comparable al azar.

**Recomendación:** congelar el método, dedicar ≤8 h a la curva de abstención con validación cruzada y el resto a un entregable honesto y reproducible.
