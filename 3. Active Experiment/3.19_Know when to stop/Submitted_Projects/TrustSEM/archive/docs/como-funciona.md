# Cómo funciona (explicado sin saber ML)
Tenemos fotos de microscopio electrónico (SEM) de un hierro con mucho cromo. Queremos saber **qué % de la foto es carburo** (zonas duras), **cuánto fiarnos** y si **aceptar, pedir una foto mejor o abstenernos**.

![Arriba, tres fotos; abajo, sus máscaras (la respuesta de referencia)](imagenes-muestra.png)

## Palabras
- **Región:** una zona de la muestra. Hay 12. **Espécimen:** una muestra. Hay 3, con 4 regiones cada una.
- **SE / BSE:** dos detectores que ven distinto. **low / high:** poco o mucho tiempo por píxel (high = mejor y ~25× más cara).
- **Máscara:** la respuesta de referencia, hecha por los autores del dataset con WEKA y corrección de expertos. Es aproximada.
- **pp:** puntos porcentuales. Verdad 40 %, respuesta 46 % → error 6 pp.
- **Cobertura:** en cuántas regiones aceptamos la medición.

## Nuestro sistema
1. Un *random forest* mira cada píxel (brillo, bordes, textura a varias escalas) y decide si es carburo. Se llama **B**.
2. La fracción es la proporción de píxeles marcados.
3. El "riesgo" es cuánto duda el bosque. Hasta ahora **no sirve para ordenar** qué regiones están mal.

## Por qué cuesta
Cada espécimen tiene distinta cantidad real de carburo (≈45 %, 32 %, 22 %). Medimos píxel a píxel: dentro de un mismo espécimen B se equivoca ≈7 pp; en uno distinto, ≈14. El problema principal es **pasar de una muestra a otra**.

## Qué afirmamos y qué no
Los "5 pp" del reto son la tolerancia para llamar "error" a una medición, no una meta. Nuestro resultado es modesto y en parte negativo, y el reto pide justamente explicar qué demuestra la evidencia y qué no.
