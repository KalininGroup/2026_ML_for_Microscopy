# ARBOL rama B - nvidia_b (rama cerrada por regla de parada: 2 hijos seguidos sin avance)

Regla parada rama B: P5 (distingue imágenes dentro de una muestra) avanza si p <= 0,10; hallazgo si p <= 0,05. Solo P2 no cuenta.
Corrección física respetada: el carburo es MÁS OSCURO que la matriz en BSE en las 12 regiones (no "polaridad invertida en AsCast").

Árbol (nodo = una ejecución del banco):
```
raíz: medir / dudar / pedir
└── B. saber cuándo dudar (raíz) ........................ CERRADA (B10 y B11 sin avance)
    ├── B1-B9 (deepseek): cerradas (ver ARBOL.md común)
    ├── B10 (nvidia_b): separacion/bimodalidad histograma dos modos como riesgo .... CERRADO: P5=0,536
    └── B11 (nvidia_b): dwell de la vista actual como riesgo ........................ CERRADO: P5=0,144, P2=0,126
```

## Nodo B10 (padre = B raíz; distinto de B8 p=0,31): CERRADO (refutado)
- Cambio: riesgo = 1/(1+separación histográfica modo-oscuro(carburo)/modo-brillante(matriz)). Fracción = fracción oscura en Otsu.
- Resultado: MAE=13,80 pp; P5=0,536 (>0,10). Spearman riesgo-error mixto (+0,40/0,00/-0,20/0,00/-0,20/+0,40). No ordena el error dentro de la muestra.

## Nodo B11 (padre = B raíz; distinto de B1-B10): CERRADO (refutado)
- Cambio: riesgo alto para bajo dwell (Nital 0,3 µs ruido vs Vilella 0,5 µs); umbral 0,4 µs. Usa replay.available (dwell_s). Fracción = fracción oscura en Otsu.
- Resultado: MAE=13,80 pp; P5=0,144 (>0,10), P2=0,126 (>0,10). Spearman mixto (+0,00/-0,45/+0,89/-0,45/+0,89/0,00). No ordena consistentemente el error dentro de la muestra.

## Mejor nodo
Ninguno avanza la rama B (ningún P5 <= 0,10, ninguno <= 0,05). B11 se acerca más (P5=0,144) pero no cumple el criterio de avance. Mejor MAE entre los dos: 13,80 pp (base 13,96), sin relación con la señal de duda.

## Problema principal descubierto
El predictor de fracción rastrea el espécimen, no la cantidad de carburo dentro de una muestra (predicción casi constante por espécimen; correlación predicción/verdad por grupo ~ -0,15 a +0,55 según señal, base +0,25). Como la fracción no sigue el carburo de cada imagen, ninguna señal calculable solo de la imagen actual (histograma, dwell) logra ordenar el error dentro de una muestra (P5 no significativo). No se halló una señal de duda validada para saber cuándo parar.

## Rama que no seguí (la seguiría otra IA)
Una señal que combine el dwell (metadato de adquisición) con nitidez de interfaz fase-fase (ancho de zona dudosa entre carburo oscuro y matriz brillante) o con el desacuerdo entre la vista barata y la cara usando el mismo modelo, probada con varias semillas; o tratar Nital y Vilella como regímenes separados con modelos de riesgo propios. Queda por explorar si el error sistemático por espécimen (deriva) puede corregirse con calibración affine por espécimen de entrenamiento sin tocar el retenido.

## Verificado (ejecutado en banco interno)
- B10: P5=0,536, P2=0,605, MAE=13,80 pp.
- B11: P5=0,144, P2=0,126, MAE=13,80 pp.
- Carburo más oscuro que la matriz en BSE (asunción usada, consistente con PROMPTAZO/HALLAZGOS).

## Inferido (no ejecutado)
- La falla común de B10/B11 es que la fracción no varía con el carburo real dentro de la muestra, así que el riesgo no puede predecir qué imagen está mal medida.
- Una duda válida probablemente requiere que la fracción rastree primero el carburo (rama A), antes de poder dudar de ella (rama B).

## Desconocido
- Si alguna señal de duda supera P5 <= 0,10 con más semillas o con vista cara incluida; el banco interno no lo confirmó.
- Rendimiento en el espécimen retenido (externo no se corre en rama B).
