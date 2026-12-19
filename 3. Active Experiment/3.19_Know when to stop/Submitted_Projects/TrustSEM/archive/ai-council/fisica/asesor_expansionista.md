[0m
> consejero · mimo-v2.6-pro
[0m
**Lo infravalorado hoy es el 5,0 pp.** Verificado: el conteo ciego de píxeles oscuros con Otsu a 20 kV BSE ya rinde 5,0 pp de error, frente a los 11,82 pp del random forest (verificado, LOFO). El hallazgo físico simple le gana al modelo ML por más del doble, y está enterrado bajo "exploración". Ese es el titular de la entrega, no un apartado.

**a) Orden de las próximas horas.**
1. **Convertir la idea 4 en algo concreto y barato: anclar el umbral por imagen.** Verificado que dentro de cada imagen los píxeles oscuros siguen al carburo con pendiente ~1 y solo cambia el desfase; inferido: el mapeo gris→carburo solo necesita estimar el intercepto, y el valle de Otsu ya es un estimador de ese intercepto. Criterio escrito antes de ejecutar: en las 12 regiones internas, dejar-una-muestra-fuera, el anclaje por imagen debe bajar por debajo de 11,82 pp **y** reducir la dispersión imagen-a-imagen (0,2 interno; 0,5 apartada). Si no cumple ambos, se archiva y no se menciona como logro.
2. **"Dos tonos" (eta) como regla de las tres decisiones**, probada ahora sobre el desfase estimado, no solo sobre el error del RF. Criterio: superar al azar en interno y no reconocer solo la muestra (ya se sabe que esa trampa existe).
3. **Solo si sobra tiempo:** quitar surcos + lisura, acotado a AsCast (donde el pareado 20 kV solo gana 50 %: la brecha mayor que queda).

**b) Sobre 4 y 5.** La 4: sí, en su forma anclada, con tope de dos horas y sin tocar la prueba apartada. La 5: sí, entregar las tres decisiones con regla declarada experimental. Un programa que siempre acepta incumple literalmente el título del reto ("know when to stop"); una regla honesta y sin validar, con su criterio escrito, es más valiosa que la cobardía disfrazada de prudencia.

**c) Diferenciador.** "Saber cuándo parar está en la imagen, no en el modelo": una puerta de calidad física previa a medir (separación de dos tonos + régimen de superficie) más una recomendación accionable al microscopista — BSE a 20 kV, donde el conteo simple rinde 5,0 pp. Verificado con máscaras sobre 12 campos; inferido que en condiciones nuevas rendirá algo peor: decirlo así. Mensaje: señal se compra con electrones, no con hiperparámetros.

**d) Los fracasos son activos.** Contarlos como método: reglas que no superaron al azar, la señal muerta en 24 imágenes nuevas (p=0,22), rasgos sin rango que empeoran la muestra (16,0→19,8). El jurado premia robustez; una frontera explícita de lo que no funciona es lo que hace creíble la frontera de lo que sí.

**Falta un dato decisivo:** si eta predice el desfase por imagen (y no solo el error del RF). Sin esa correlación, la regla de paro es una hipótesis con mecanismo plausible, no una señal.
