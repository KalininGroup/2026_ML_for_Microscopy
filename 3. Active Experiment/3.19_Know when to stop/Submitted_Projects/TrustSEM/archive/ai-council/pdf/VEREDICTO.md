[0m
> consejero_web · claude-fable-5-2
[0m
# Veredicto del presidente

No abrí ninguna URL para este veredicto: juzgo solo con las respuestas y revisiones. Lo que cito de la web es lo que los asesores dicen haber visto, no una comprobación mía.

## Comprobación de premisa
Nadie cuestionó la pregunta de frente, pero tres observaciones la tocan:
- **E** cuestionó la premisa de que "lo negativo y honesto gusta": no encontró ningún ganador con resultado central negativo.
- **La revisión de mimo** señaló que contar píxeles oscuros en BSE da 10,7 pp frente a 11,82 pp del bosque. Si fueran comparables, un método trivial gana al ML. Con lo dado no se sabe si lo son, porque parecen conjuntos de imágenes distintos.
- **Nadie comprobó si el PDF es lo que más pesa.** A afirma que en la edición anterior solo se evaluaba el video, pero no lo verificó; el video quedó sin diseñar.

## 1) En qué coincide el consejo
- La tesis va en la primera línea, con cifras: 11,82 frente a 14,26 pp, la vista cara no compra precisión (11,13 pp a 25x; mejora 6 y empeora 6) y el programa no sabe cuándo parar (14,3 frente a 13,8 pp, p=0,67).
- "No independiente: n = 3 muestras, 12 campos" debe ir pegado a la cifra principal, no al final.
- La figura error-coste-cobertura contra los 5 controles es innegociable, porque el reto la pide.
- Faltan el IoU (0,69 y 0,59), la tabla por muestra, la cobertura aceptada, las paradas erróneas y los ejemplos de vistas útiles y de errores con confianza.
- MicroNet se queda en una línea ("no concluyente, cambio doble") y el método se comprime.
- Hace falta un párrafo literal de "qué demuestra y qué no", la declaración de IA visible y un enlace público probado.

## 2) En qué choca y quién tiene razón
- **¿El negativo favorece (A, C, D) o no hay evidencia (E)?** Tiene razón E, aunque sea minoría. Lo que sí respalda la honestidad es el texto del reto, no los precedentes. Escribid "hipótesis puesta a prueba y no confirmada", sin presumir de ello.
- **¿La física como titular (C) o como exploratoria (E, B)?** Tienen razón E y B. Está confundida (modo, voltaje, muestra) y el bosque no la aprovecha. Aun así merece su sitio, porque responde a "significado físico".
- **¿Decidir por umbral de confianza (D)?** D se equivoca: es justo la señal que vuestros datos refutan. Tampoco vale "el reto no tiene solución"; solo podéis decir que vosotros no la encontrasteis con estos datos.
- **¿Cómo leer p=0,67?** No es "igual al azar" ni "hallazgo de potencia estadística" (C). La fórmula correcta es "no detectamos diferencia; con n tan pequeño no podemos excluir un efecto modesto".
- **¿Sacrificar la figura pareada (B) o ponerla segunda (A)?** Si no caben las dos, manda la de error-coste-cobertura. Del pareado conservad al menos el panel predicho frente a real, que muestra el mecanismo (26-42 % frente a 19-62 %).
- **¿Quién fue 2.º en 2025, H-065 o H-068?** A, C y E dicen H-065, y la revisión de mimo lo confirmó; D lo confundió. No afecta al PDF.

## 3) Puntos ciegos que detectaron las revisiones
- **Espacio:** nadie dio un presupuesto por sección, ni una primera página que se sostenga sola.
- **Coherencia:** nadie dijo cómo comprobar que las cifras del PDF coinciden con el notebook y el README.
- **Plazo:** A vio 23:59 EST en el sitio, que es más tarde que las 20:00 de Bolivia. Mantened las 20:00 como margen propio.
- **Plantilla no leída:** se recomendó imitar el PDF de DeepScan Pro sin que nadie lo abriera. No lo uséis como modelo.
- **Mejora principal sin incertidumbre:** los 2,4 pp (11,82 frente a 14,26) no tienen intervalo ni prueba pareada. Llamadla "modesta y no independiente".
- **Controles:** nadie preguntó si "siempre barata" o la "puerta de calidad" del starter ya son la mejor política. La figura debe dejarlo ver.
- **Búsqueda:** se limitó a los sitios del grupo organizador. No hay evidencia de otros hackathons ni listas de finalistas.

## Disidencia más fuerte (C)
C propone abrir con la física: "sabemos qué adquirir (BSE, más voltaje), aún no cuándo parar". Es la disidencia más fuerte porque es lo único que apunta a un resultado positivo y encaja con lo que se sabe de la rúbrica.

La rechazo como titular por tres razones:
- Es exploratoria y está confundida.
- Se midió en otro conjunto de imágenes (277 BSE).
- Vuestro propio modelo no la aprovecha (12,1/11,5/12,7).

Abrir con ella sería sobreafirmar justo donde el jurado sabe más. La acepto en parte: dadle un bloque propio con los modos de fallo (surcos de ataque, matriz rugosa) y la frase "hipótesis para el siguiente experimento".

## 4) Recomendación
Orden del PDF:
1. Título y resumen de tres frases: tesis, cifras y "n = 3, no independiente".
2. Micrografías pequeñas (barata, cara, máscara) y método en pocas líneas.
3. Figura error-coste-cobertura contra los 5 controles, con un pie que interprete.
4. Tabla por muestra: MAE, IoU, cuántas regiones acepta, pide cara o se abstiene, y paradas erróneas.
5. "¿Sabe parar? No": 45+ señales, ninguna confirmada en 24 imágenes nuevas; aclarad que esas 24 no se usaron para elegir nada. Añadid el panel predicho frente a real.
6. Física exploratoria, con la confusión declarada en la misma frase.
7. Qué demuestra y qué no, declaración de IA y enlace con hash de commit.

Otras decisiones:
- **Pasada de vocabulario:** borrad "detecta", "robusto", "generaliza", "la vista cara ayuda" y "causa".
- **Regla para el operador:** con esta evidencia no se justifica pagar la vista cara ni automatizar la parada.
- **Video:** el mismo arco en 2 minutos (problema, cifra, "no sabe parar y por qué", límite), con ensayo cronometrado.
- **Cierre:** cotejad cada cifra del PDF contra el notebook y abrid el enlace desde una sesión sin iniciar. Según E, sin acceso público la entrega puede quedar inelegible.

## 5) Lo primero (una sola cosa)
Generad ahora la tabla por muestra de la política, con MAE, IoU, número de regiones aceptadas, enviadas a vista cara y abstenidas, y paradas erróneas, y metedla en el PDF. Es el único requisito oficial que aún falta. También decide si el jurado ve una política que "reconoce los casos difíciles" o una que acepta o descarta todo. Todo lo demás es recorte y redacción.
