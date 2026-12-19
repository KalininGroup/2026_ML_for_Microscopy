# ARBOL sonnet_c: rama C, segunda mirada (pedir otra vista, imagen por imagen)

Punto de partida: deepseek_c (C4 13,11; C5 13,18) solo reconoce la muestra: su umbral (13,0) se eligió sabiendo
qué muestras se benefician. Aquí: el umbral se fija SOLO con el entrenamiento, dentro de `fit`.

Nota técnica del banco (leída en harness.py): en modo interno `fit` recibe UNA sola muestra (4 regiones), así que
no hay validación cruzada entre muestras dentro de `fit`; se usa dejar-una-región-fuera dentro de esa muestra.
Con 2 muestras (modo externo) se usaría `pliegues_internos` (entre muestras).

## Nodos (contador de ejecuciones del banco: 0)

### C6 (padre: A2 base, rama C; hermano de C4/C5)
- Cambio (UNO): puerta por región con regla aprendida en entrenamiento. En `fit`: con dejar-una-región-fuera se
  mide, para cada región de entrenamiento, delta = err(alta) - err(baja) y el ruido s de su bse_low
  (s = desviación robusta (MAD) del residuo a - gauss(a,1) de la imagen normalizada 1/99 %, o sea ruido relativo al
  contraste). Se ajusta recta delta = a + b·s por mínimos cuadrados con esas regiones. En `decidir`: se mide s en la
  bse_low, y se pide bse_high solo si a + b·s < 0 (la recta predice que la alta ayuda). Sin umbral escogido a mano.
- Sentido físico: si el ruido de disparo domina el error de la vista barata, más dwell ayuda; si no, la alta no
  aporta (o sobre-segmenta). El umbral sale del punto donde, en entrenamiento, la ganancia cambia de signo.
- Refutación: MAE >= que el mejor de siempre-baja/siempre-alta del mismo bosque (13,20), o no mejor que el azar
  de igual número de altas (se compara con la media de las altas pedidas por muestra), o que pida alta a todo/nada
  (entonces es un control disfrazado: no cuenta como puerta por imagen).
- Qué contará como éxito imagen a imagen: que dentro de cada muestra de prueba las altas pedidas tengan delta
  medio menor que las no pedidas (se mira en filas.csv de forma posterior, no se usa para ajustar).
- RESULTADO (ejecución 1; el primer intento falló por un error de código, 14 vs 15 rasgos, sin llegar a resultados):
  MAE 13,97 (AsCast 17,05 · Q980_0h 10,29 · Q980_9h 14,57); 12 de 24 altas;   coste medio 5,66M. Mis forests no usan
  datos extra, igual que la referencia A2 (baja 13,96 / alta 13,20, medida también sin extra según el coordinador):
  la comparación es directa.
  Controles Otsu del banco: azar 15,02 ± 0,40. Contra el azar Otsu "gana", pero no contra mi propio bosque
  (siempre-alta 13,20): no avanza como puerta.
- DIAGNÓSTICO (medido en filas.csv): la puerta es casi todo-o-nada por grupo. Altas pedidas por grupo de 4:
  4, 3, 4, 1, 0, 0. En los dos grupos de prueba Q980_9h la regla elige conjuntos opuestos: en uno pide las 3 de
  mayor "ruido" y deja la de menor (Detail_Vilella, 0,049); en el otro pide SOLO esa de menor ruido. El signo de la pendiente
  delta~ruido cambia con la muestra de entrenamiento: con 4 puntos la recta es inestable. Medido: eso. Supuesto:
  que el ruido relativo no tiene una relación única con la ganancia de la vista cara.
- DECISIÓN: cerrar la idea de "ruido + recta de 4 puntos". Hijo distinto: usar un hecho de adquisición por imagen
  que no depende de la muestra y que SÍ varía dentro de cada una: el dwell de la vista barata (0,3 µs Nital /
  0,5 µs Vilella), visible en replay.available. Ojo: va confundido con el ataque (Nital/Vilella).

### C7 (padre: C6)
- Cambio (UNO): la señal pasa a ser el dwell de bse_low (0,3 o 0,5 µs). En `fit` (dejar-una-región-fuera) se
  calcula el delta medio de cada clase de dwell presente en entrenamiento; se pide alta si el delta medio de SU
  clase es < 0. Sin umbral ni recta.
- Sentido físico: menos tiempo por píxel = más ruido de disparo, y la vista cara debería ayudar más.
- Refutación: MAE >= 13,20 (siempre-alta) o que los deltas de clase tengan signos contrarios según la muestra
  de entrenamiento (entonces no hay regla estable).
- RESULTADO (ejecución 2): MAE 13,74 (AsCast 17,92 · Q980_0h 9,72 · Q980_9h 13,58); 20 de 24 altas; coste medio
  9,16M (siempre-alta ~10,5M). P2 p=0,82; P5 p=0,87 (el riesgo = delta aprendido, que solo toma 2 valores por grupo).
  Deltas medios de entrenamiento por clase (impresos por fit): 0,3 µs: -3,35 / -2,08 / -1,10; 0,5 µs: -1,72 /
  -1,01 / +0,68 (según con qué muestra se entrena).
- DIAGNÓSTICO (medido): en 4 de 6 grupos de entrenamiento ambas clases tienen delta negativo, así que la regla
  degenera en "siempre alta" (control disfrazado). Solo cuando se entrena con la muestra que ya sabemos que la alta
  estorba (el único grupo con 0,5 µs positivo, +0,68 pp) se salta la 0,5 µs: 4 altas omitidas en 2 grupos, y en
  esas 4 regiones el error sigue siendo 6-27 pp. Signo coherente entre grupos: las dos clases son negativas en 4
  de 6, pero el signo de la 0,5 µs cambia con la muestra: no hay regla estable (criterio de refutación cumplido).
  Además 0,3 µs vs 0,5 µs va confundido con Nital/Vilella: aunque funcionara no se separaría el dwell del ataque.
  Supuesto (no medido): que los deltas de dejar-una-región-fuera (dentro de una muestra) se parecen a los deltas
  entre muestras; el banco interno no permite comprobarlo dentro de `fit`.
- DECISIÓN: C6 y C7 son 2 hijos seguidos sin avance: CIERRO la rama C (regla de parada). Total: 2 nodos con
  resultado (+1 invocación que falló por un error de código antes de dar resultados).

## Árbol (resultado de cada nodo)
```
C. cuándo pedir
├── C1-C3 (previos) .............. no
├── deepseek_c: C4 13,11 / C5 13,18 ... reconocen la muestra (umbral elegido con conocimiento)
└── sonnet_c
    ├── C6 recta delta~ruido, ajustada en entrenamiento ... 13,97 (12/24 altas): signo inestable; no avanza
    └── C7 delta medio por clase de dwell ................. 13,74 (20/24 altas): casi siempre-alta; no avanza
```
Referencias del mismo bosque (sin extra): siempre-baja 13,96 · siempre-alta 13,20 (coste 25x).

## Mejor nodo
Ninguno avanza. C7 (13,74) es el más bajo pero pierde frente a siempre-alta (13,20) con el 87 % de su coste.
No hay hallazgo (no llega a MAE <= 12, ni cumple la rama C: menor error que azar a igual número de altas;
no medí el azar con mi propio bosque, solo los controles Otsu del banco, que no son comparables).

## Problema principal descubierto
Aprender la puerta con una sola muestra de entrenamiento (así funciona el banco interno: `fit` ve 4 regiones)
da reglas que cambian de signo según qué muestra se use. Con cualquier señal por imagen (ruido relativo, dwell)
la regla aprendida o degenera en "siempre alta" o en una selección que no concuerda entre grupos. Coincide con
el diagnóstico de deepseek_c: no he encontrado una señal por imagen que, fijada solo con entrenamiento,
decida cuándo la vista cara ayuda. Esto es evidencia con 2 señales, 6 grupos y 12 regiones; no prueba que no exista.

## La rama que no seguí pero seguiría otro
Medir, en la validación EXTERNA solamente (no dentro de `fit`), el delta cruzado entre muestras con 2 muestras de
entrenamiento (`pliegues_internos` solo da validación entre muestras con 2 muestras): una puerta calibrada con deltas
ENTRE muestras. En el banco interno es imposible (1 muestra); el tamaño del entrenamiento es el límite. También:
puerta basada en el desacuerdo bse_low-se_low con un bosque SE (propuesta de deepseek_c, no tocada por mí).

## Verificado / inferido / desconocido
- Verificado (salida del banco): C6 13,97; C7 13,74; altas pedidas por región (filas.csv); deltas de clase.
- Inferido: que la regla "dwell" degenera en siempre-alta por deltas negativos en entrenamiento; que el signo de
  la 0,5 µs depende de la muestra.
- Desconocido: si el delta cruzado entre muestras sigue el delta intra-muestra; si una señal imagen a imagen
  existe con >3 muestras; efecto del dwell separado del ataque químico; comparación con azar usando mi propio bosque.
