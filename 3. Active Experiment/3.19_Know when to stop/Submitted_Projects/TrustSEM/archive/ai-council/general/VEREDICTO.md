

# Veredicto del presidente

**COMPROBACIÓN DE PREMISA.** Sí se cuestionó la pregunta. C, D y E sostienen que el objetivo no es mejorar el estimador de fracción, sino entregar una política de parada, coste y abstención. Les doy la razón: las tres variantes están a ~1 punto entre sí, lo que con 3 especímenes es ruido.

## 1) En qué coincide el consejo
- **Congelar el método.** Más rasgos, modelos o datos extra no tienen camino claro (ya se probó sin éxito).
- **La vista cara no compensa.** Cuesta ~25 veces más y el error pasa de 11,82 a 11,13.
- **El error dominante es un sesgo por espécimen.** B subestima AsCast y sobreestima Q980_9h; no es ruido de imagen.
- **Un resultado negativo bien documentado es entregable legítimo.** La prioridad es gráfico, reproducibilidad, memoria y vídeo.
- **Nada nuevo debe salir de la tabla final ya vista.**

## 2) En qué choca y quién tiene razón
- **¿El techo de 4,1 prueba que el cuello de botella es el umbral?** A, B y D dicen que sí; E dice que no, y E tiene razón. Ese corte se calcula con la máscara, y maximizar IoU no es minimizar error de fracción. Sirve como diagnóstico, no como plan.
- **¿Probar la mezcla B+GMM?** B la propone; tres revisores la rechazan, y tienen razón. La idea nace de leer 12 filas de la tabla final, y validarla en desarrollo no limpia ese origen. Como mucho, trabajo futuro.
- **¿La tabla y el resumen no cuadran?** A lo afirma y se equivoca. He rehecho la suma: los errores de B barata suman 140, media 11,67, coherente con 11,82 por redondeo.
- **¿El riesgo sirve como confianza?** B, C y D ven señal; E la niega. Ambos aciertan en parte: el riesgo alto señala a Q980_9h, pero no ve el peor fallo (AsCast Detail Nital, 34 puntos de error con riesgo 0,39). Es un detector parcial de espécimen raro, no una confianza calibrada, y así debe llamarse.

## 3) Puntos ciegos que detectaron las revisiones
- **Rúbrica sin operacionalizar.** Nadie tradujo a números los comparadores oficiales ni la tolerancia de 5 puntos.
- **Techo de la escalada.** Elegir a posteriori la mejor de las dos vistas ganaría solo ~1,33 puntos de media (cifra de gpt-6-astra; mi recuento coincide). El problema no es solo "no sabemos cuándo escalar": escalar apenas puede ayudar.
- **Protocolo sin definir.** No se sabe qué entrega "pedir otra vista", si el coste incluye la vista inicial ni qué presupuesto hay por región.
- **Faltan intervalos y ejecución desde cero.** Nadie pidió intervalos por espécimen ni comprobar que el código corre de principio a fin.
- **Las 5 reglas predecían error, no beneficio.** Con 12 regiones, una regla que prediga la ganancia de la vista cara solo puede ilustrarse, no validarse.

Añado tres cálculos propios sobre la tabla redondeada; son diagnóstico retrospectivo, no base de ajuste:
- **B casi no sigue a la verdad.** Predice entre 26 y 42 mientras la verdad va de 19 a 62, y su correlación con ella entre las 12 regiones es nula o ligeramente negativa. Normalizar los rasgos a 0-1 dentro de cada imagen podría estar borrando la señal de cuánta fase hay; es una hipótesis sin verificar.
- **La ventaja sobre la constante depende de la partición.** Una constante con la media global de las 12 (inalcanzable en uso real) daría ~10,5, mejor que B. La constante oficial sale a 14,26 porque las medias por espécimen difieren mucho (aprox. 45, 33 y 22). B aporta poco más que no depender de esa media.
- **Paradas dentro de 5 puntos.** B barata 3 de 12, B cara 3 de 12 (todas en Q980_0h), no supervisado 5 de 12, constante 0 de 12 (la más cercana queda a ~5,4). Este recuento es el que debe encabezar la entrega.

## 4) Recomendación
Congelar B y no añadir variantes. Entregar la tesis que los datos sostienen:
1. **Parar casi siempre tras la vista barata.** Lo respaldan el techo de ~1,33 puntos y el coste de 25×.
2. **Presentar la abstención por riesgo como puerta de calidad parcial.** Se valida solo en los pliegues de desarrollo, contra abstención al azar a igual cobertura, y se muestra su fallo en AsCast.
3. **Declarar los límites sin adornos.** B apenas supera a la constante; hay 3 especímenes; la evaluación final está contaminada; las máscaras son aproximadas.

Reparto: una persona en la figura y los comparadores, otra en la reproducibilidad desde cero, otra en la memoria y el vídeo. Preguntar hoy a la organización qué entrega y cuánto cuesta exactamente "pedir otra vista".

**DISIDENCIA MÁS FUERTE (B, mimo).** B y el no supervisado fallan en direcciones opuestas, y promediarlos cuesta minutos. La observación tiene base: en mi recuento el no supervisado sigue mejor a la verdad que B, salvo en la fila catastrófica. La rechazo como método porque la hipótesis se extrajo de la evaluación final, y con 3 especímenes un acierto en desarrollo no distinguiría señal de azar. Además desplazaría horas del entregable, que es lo que se juzga. Cabe en la memoria como observación post-hoc etiquetada, no como resultado.

## 5) LO PRIMERO
Escribir un único script que, desde cero, regenere la tabla de las 12 regiones y la figura error-coste-cobertura con los cinco comparadores oficiales: media de entrenamiento, siempre bajo, siempre alto, mejora al azar a igual presupuesto y puerta de calidad. Debe incluir el recuento de paradas dentro de 5 puntos. Todo lo demás (memoria, vídeo, conclusiones) se escribe a partir de esa figura.
