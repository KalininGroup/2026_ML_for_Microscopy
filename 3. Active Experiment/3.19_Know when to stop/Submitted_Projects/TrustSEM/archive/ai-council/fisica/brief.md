# Pregunta para el consejo (reto de microscopía de materiales, 16 dic)

**Reto 3.19 "Know when to stop"** (hackathon de ML para microscopía). Medir la fracción de área de carburo en imágenes SEM
de fundición de alto cromo y decidir por región: aceptar, pedir otra vista (otro dwell o detector; NO otro voltaje) o
abstenerse. El jurado valora comprensión del dominio, significado físico y robustez. Entregables: código, resumen de 1-2
páginas, video de 2 min. Plazo real: unas 24 horas, con una persona y asistentes de IA.

## Estado actual (verificado)
- Método: random forest por píxel, 14 rasgos multiescala, cada uno convertido a rango dentro de su imagen; vista BSE barata, 10 kV.
- 12 regiones, 3 muestras. Dejando una muestra fuera: 11,82 pp de error (adivinar la media: 14,26). No independiente.
- **El programa SIEMPRE acepta.** Calcula un riesgo pero no decide. Ninguna regla para pedir otra vista o abstenerse superó
  al azar o solo reconocía la muestra. Una señal que pasó en interno falló en 24 imágenes nuevas (p=0,22).
- La predicción varía poco con la imagen dentro de una muestra (dispersión 0,2 en interno; 0,5 en la prueba apartada).
- Añadir rasgos sin rango sigue mejor cada imagen (correlación 0,62 frente a 0,25) pero empeora una muestra (16,0 -> 19,8).
- La prueba apartada ya se usó una vez: no puede usarse para elegir nada.

## Exploración física (con máscaras; con umbral de gris Otsu, NO con el random forest)
- Las 774 imágenes del dataset completo son solo 12 campos fotografiados en muchas condiciones.
- Error al contar píxeles oscuros: BSE 10,7 · SE 28,4 · InLens 32,1 pp.
- BSE por voltaje: 5 kV 18,9 · 10 kV 12,4 · 20 kV 5,0 pp. Pareado por campo: 20 kV gana a 5 kV en 88 % de 86 pares y a
  10 kV en 68 % de 92 (en la muestra AsCast, solo 50 %).
- Dos fallos distintos: AsCast tiene surcos negros de ataque rodeando el carburo y matriz lisa; las templadas tienen matriz
  rugosa (el carburo es 1,4-2 veces más liso que la matriz).
- Sin máscara, en BSE: imágenes con "dos tonos" bien separados (eta de Otsu) tienen menos error (rho -0,51; 5 de 6 grupos).
- Dentro de una imagen, los píxeles oscuros siguen al carburo con pendiente ~1; cambia el desfase de imagen a imagen.

## Ideas sobre la mesa
1. "Dos tonos" como señal de duda, probada sobre el error del random forest.
2. BSE a 20 kV como "otra vista" (recomendación al microscopista; el banco del reto no ofrece ese voltaje). La persona
   quiere que sea un DIFERENCIADOR, algo nuevo que llame la atención.
3. Quitar surcos + usar lisura antes de contar.
4. Corregir el desfase de cada imagen (propuesto por un modelo; aún sin forma concreta de estimarlo).
5. Hacer que el programa tome las tres decisiones con una regla declarada experimental, aunque no esté validada.

## Lo que se pregunta
a) ¿Qué probar en las próximas horas, en qué orden y con qué criterio de éxito escrito antes? b) ¿Qué decidir sobre 4 y 5?
c) ¿Cuál debe ser el diferenciador de la entrega, sin sobreafirmar? d) ¿Cómo contar lo que no funcionó?
