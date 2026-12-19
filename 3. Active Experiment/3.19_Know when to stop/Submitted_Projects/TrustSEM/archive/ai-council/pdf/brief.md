# Consulta al consejo: ¿qué debe ir en el PDF de 2 páginas? (17 dic, entrega hoy 20:00 Bolivia)
Sé REALISTA: separa lo que sabes (hechos dados abajo) de lo que supones. No inventes datos sobre el jurado ni sobre otros participantes.

## El reto (oficial, Machine Learning for Microscopy Hackathon 3, reto 3.19 "Know when to stop")
Medir la fracción de área de carburo eutéctico en SEM de fundición de alto cromo (12 regiones, 3 muestras) y decidir por región:
aceptar, pedir otra vista (cuesta ~25x más) o abstenerse. Entregables: video de ~2 min, resumen de 1-2 páginas, enlace público al código con README.
El jurado usa una rúbrica NO publicada; se sabe que valora comprensión del dominio, significado físico y robustez de la solución.
El reto pide: gráfica error-coste-cobertura comparada con los 5 controles del starter (media de entrenamiento, siempre barata, siempre cara,
mejoras al azar con el mismo presupuesto, puerta de calidad); informar MAE en puntos porcentuales (pp), IoU si existe, cobertura aceptada,
paradas erróneas, rendimiento por muestra; ejemplos de vistas útiles y de errores con confianza; "explicar qué demuestra y qué no la evidencia".
Dice también que un método debe reconocer los casos difíciles, no descartar casi todo.

## Lo que logramos (verificado)
- Bosque aleatorio por píxel con vista barata: 11,82 pp en la prueba apartada (media de entrenamiento 14,26). No independiente: n = 3 muestras, 12 campos.
- Vista cara: 11,13 pp a 25x el coste; mejora 6 regiones y empeora 6; las mismas 3 de 12 regiones cumplen 5 pp con ambas.
- Las predicciones siguen a la muestra de entrenamiento más que a la imagen (rango 26-42 % frente a 19-62 % reales).
- Más de 45 señales de "cuándo parar" probadas; ninguna se confirmó en 24 imágenes nuevas. El programa implementa las 3 decisiones pero NO es mejor que el azar (14,3 vs 13,8 pp, p=0,67); se declara experimental.
- Física (exploratoria): contando píxeles oscuros, BSE 10,7 pp vs SE 28,4 vs InLens 32,1; el error baja con el voltaje (5/10/20 kV: 18,9/12,4/5,0), pero nuestro bosque NO lo aprovecha (12,1/11,5/12,7 en 277 imágenes BSE). Modos de fallo: surcos de ataque (AsCast), matriz rugosa (templadas).
- MicroNet (red preentrenada de microscopía) con el mismo bosque: peor (19,66 vs 13,96 interno), con un cambio doble que impide generalizar.
- Entrega: PDF de 2 páginas, notebook que recalcula el resultado, repo público. Equipo de estudiantes de ingeniería (primer hackathon de ML y microscopía). Todo hecho con ayuda de IAs, declarado.

## Estado actual del PDF
Estructura: título y resumen; micrografías de una región (barata, cara, máscara); problema y método; tabla de resultados; figura error-coste-cobertura (3 paneles);
figura pareada de las 12 regiones y predicho-vs-real; "¿puede saber cuándo parar?" (no); por qué; física; límites y conclusión. Falta: IoU (0,69 dentro de una muestra, 0,59 entre muestras) y tabla por muestra de la política.

## Preguntas
1. ¿Qué debe priorizar el PDF para un jurado de hackathon de microscopía/ML, y qué recortarías? Orden recomendado de secciones.
2. ¿Qué pensaría un jurado de un resultado principalmente negativo e honesto? ¿Cómo enmarcarlo sin sobreafirmar ni esconderlo?
3. ¿Qué falta que un jurado esperaría ver (de los requisitos oficiales o de buenas prácticas de hackathon/papers cortos)?
4. Riesgos concretos de credibilidad en lo que ya tenemos (frases, cifras, afirmaciones).
5. Algo que un equipo estudiantil suele olvidar y que Claude (el asistente) debería añadir.

6. **INVESTIGA EN INTERNET (tienes lectura y búsqueda web).** Busca proyectos de hackathons de microscopía pasados (ediciones anteriores del
   mismo hackathon y similares: ML para microscopía, ciencia de materiales, imagen científica) e incluye a los GANADORES y también a los
   FINALISTAS o que casi ganaron: de retos parecidos a este (incertidumbre, decidir cuándo adquirir más datos, segmentación con pocas muestras) y de otros.
   Para cada uno que encuentres: URL real que ABRISTE, qué premio o mención tuvo, y cómo lo entregó (formato del resumen o póster, longitud, figuras,
   video, cómo lo cuenta, si muestra resultados negativos o límites). Sitio oficial de esta edición: https://kaliningroup.github.io/mic_hackathon_3/ ;
   la edición anterior tiene repositorio público: https://github.com/KalininGroup/mic_hackathon_2 (mira sus carpetas de proyectos); empieza por ahí y por el propio sitio.
   Reglas: NO inventes proyectos, premios, jurados ni enlaces. Marca "visto en la página" frente a "de memoria". Si no encuentras ganadores o no hay
   entregas públicas, dilo claramente. Extrae PATRONES que un equipo estudiantil pueda aplicar a su PDF y a su video, y qué NO copiar.
