# Saber cuándo parar: qué puede y qué no puede decir una vista SEM barata

**Reto 3.19** · Copia en español de la versión del 16 de diciembre de `SUMMARY_EN.md`, para entenderlo y revisarlo. Se entrega la versión en inglés. **No incluye lo del 17 de diciembre** (regla N1 de dos modos, comparación en 114 teselas: bosque 15,31 pp frente a N1 7,79 pp, exploratorio; promedio oficial de la política de tres decisiones: 13,46 pp y 75 % de aceptadas erróneas): eso está en `SUMMARY_EN.md`, en el PDF y en `FROZEN_NUMBERS.md`.

## La pregunta
¿Cuánta área ocupan los carburos en una fundición de alto cromo, y vale la pena pagar una segunda imagen unas 25
veces más cara? Hay 12 regiones de 3 muestras (4 por muestra). El error se mide en puntos porcentuales (pp):
si la verdad es 40 % y predices 30 %, el error es 10 pp. El coste es un estimado (tiempo por píxel × píxeles).

## El método
Un *random forest* (muchos árboles de decisión) decide píxel por píxel si es carburo, mirando 14 medidas del
píxel y su entorno. Cada medida se convierte en su posición dentro de la propia imagen (*rank normalization*),
para que importen menos las diferencias de brillo entre muestras. La fracción es el porcentaje de píxeles
marcados. **Decisión: quedarse con la imagen barata**, porque ninguna regla para pedir otra le ganó al azar.

## Cómo se evaluó
Se entrena con dos muestras y se prueba en la tercera. Todo se fijó por escrito antes y la prueba final se corrió
una vez. **Aviso:** no es independiente, porque durante el desarrollo ya habíamos usado las tres muestras.

## Resultados (error en pp, menor es mejor)
| Método | Error | Coste |
|---|---|---|
| Adivinar la media del entrenamiento | 14,26 | 1× |
| **Nuestro método, imagen barata** | **11,82** | 1× |
| Nuestro método, imagen cara | 11,13 | ≈25× (20–33× según la región) |
| Agrupamiento sin etiquetas | 12,01 | 1× |

## Lo que sí muestra
Con la imagen barata le ganamos a la media en las 3 muestras (en una, por muy poco). La imagen cara cuesta ≈25×
y solo mejora 0,7 pp.

## El hallazgo principal: el número sigue más a los datos de entrenamiento que a la foto
![Predicho contra real](../submission/pred_vs_real.png)

**Cómo leer la figura:** cada punto es una región. Si acertáramos, caería sobre la línea punteada.

- En las pruebas internas (entrena 1 muestra, prueba 2) nuestras respuestas cambian 0,2 veces lo que cambia la verdad,
  y su altura depende de con qué muestra se entrenó (panel B). En la prueba apartada es 0,5, todavía débil (panel A).
  Solo 3 de 12 regiones caen a menos de 5 pp.
- **Por qué:** comparar cada medida solo dentro de su propia foto (*rank normalization*) protege contra cambios de
  brillo, pero también borra parte de la diferencia entre una foto con muchos carburos y otra con pocos.
- Al quitarlo, la respuesta se mueve, pero a menudo al revés: error 14,0 → 19,1.
- Al **añadir** medidas sin rango junto a las otras, sigue mejor cada región (panel C; correlación 0,62 en vez de 0,25) y el error interno baja a 12,7,
  pero empeora en la muestra AsCast (16,0 → 19,8). No cumplió la regla que escribimos antes, así que no se adopta.
- La física: en estas imágenes (electrones retrodispersados) el carburo rico en cromo se ve más oscuro que el hierro
  porque su número atómico medio es menor. Pasa en las 12 regiones, pero el tono cambia de una a otra, y por eso un
  umbral fijo no sirve.

## ¿Sabe cuándo parar? No, con lo que probamos
- Con la imagen barata, rechazar la mitad más dudosa no se distingue del azar (12,4 frente a 14,0).
- Con la cara sí baja (8,2 frente a 13,2), pero porque se queda con la **muestra fácil**.
- Una señal pareció buena en pruebas internas. La probamos en 24 imágenes que no habían servido para elegirla: mejora de 0,9 pp,
  **p = 0,22. No se confirmó.**
- Nital se fotografió a 0,3 µs y Vilella a 0,5 µs: el ataque y el tiempo van juntos. Rechazar Nital da 11,7, pero no se
  puede saber cuál de los dos pesa, ni es una regla validada.

Por eso aceptamos todo y mostramos el riesgo **sin decir que sea confianza**.

## Lo que dice la física de las imágenes (exploratorio; contando píxeles oscuros, no con nuestro programa)
El dataset completo son **los mismos 12 campos** fotografiados muchas veces. Error al contar (mediana): BSE 10,7, SE 28,4, InLens
32,1. Con BSE, subir el voltaje ayuda: 5 kV 18,9 · 10 kV 12,4 · **20 kV 5,0** (en la misma zona, 20 kV gana a 10 kV en el
68 %; en AsCast solo 50 %). Hay dos fallos distintos: surcos negros del ataque (AsCast) y fondo rugoso (templadas).
**Idea por probar:** la "otra vista" que valdría la pena pedir es BSE a más voltaje; el reto no la ofrece.

## Las tres decisiones, programadas y probadas
El programa puede aceptar, pedir la imagen cara o abstenerse, usando si la foto se separa bien en dos tonos. En las
pruebas internas responde el 54 % y se equivoca 14,3; aceptando todo, 14,0; decidiendo al azar, 13,8. **No funciona
mejor que el azar** (p = 0,67). Queda como experimental; la medida principal sigue aceptando todo.

![Error frente a cobertura](../benchmark/results/error_vs_cobertura.png)

## Cuánto probamos
81 ejecuciones registradas (78 internas, 3 de la prueba apartada). Con 12 regiones y tantos intentos, un resultado
bueno aislado puede ser suerte.

## Palabras que te pueden preguntar
- **Baseline:** método simple de referencia contra el que comparas.
- **Leave-one-specimen-out:** probar en una muestra que el modelo no vio al entrenar.
- **IoU:** cuánto se solapa la zona predicha con la real (1 = perfecto).
- **Spearman / Pearson:** si dos cosas suben y bajan juntas (de −1 a 1).
- **Abstenerse:** no dar respuesta cuando no hay confianza.
- **p (valor p):** probabilidad de ver un resultado así por pura suerte. Pedíamos 0,05 o menos.
