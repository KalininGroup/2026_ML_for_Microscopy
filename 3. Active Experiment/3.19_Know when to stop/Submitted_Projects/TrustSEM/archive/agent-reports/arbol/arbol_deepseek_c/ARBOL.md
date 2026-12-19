# ARBOL — rama C (pedir otra vista) de deepseek_c

Base: A2 (`claude_code_r2.py`, bosque por píxel multiescala, rasgos por rango intra-imagen). MAE interno:
bse_low 13,96 · bse_high 13,20. Controles del banco (Otsu): media 15,36 · siempre alta 14,41 · azar al mismo
nº de altas 14,76 ± 0,50. Comparación justa de mi puerta: contra el MISMO bosque siempre-alta (13,20) y
siempre-baja (13,96), no solo contra el Otsu.

## Dato de partida (medido, del banco interno ya visto, dos pares de semillas)
`delta = error_alto - error_bajo` por espécimen (negativo = la alta ayuda):
  - Q980_0h_WC: -1,3 pp · Q980_9h_AC: -2,4 pp (la alta AYUDA a los templados).
  - AsCast: +1,7 pp (la alta ESTORBA al as-cast, sobre todo en sus regiones Overview +3 a +5 pp).
La separación es por ESPÉCIMEN (tratamiento térmico), no por imagen individual.

## Dibujo del árbol (rama C)

```
C. cuándo pedir
├── C1 puerta por ambigüedad ..... 13,44 vs 13,51 al azar: no
├── C2 puerta por estabilidad ..... no supera al azar
├── C3 SE como desacuerdo ......... no (SE sola 23-31 pp)
└── deepseek_c
    ├── C4 puerta por ruido (umbral 13,0) ..... 13,11 pp: gana al azar, PERO reconoce la muestra
    └── C5 puerta por "valle" (umbral 0,25) ... 13,18 pp: igual mecanismo (reconoce la muestra)
```

## Resultados de cada nodo (verificado, salida del banco)
- **C4** (ruido de la barata > 13,0 → pedir alta): MAE 13,11 · AsCast 0 mejoras / Q980_0h 6 / Q980_9h 6 ·
  coste medio 5,66M (la alta sola 10,49M). Gana a siempre-alta (13,20) y al azar (14,76) a ~54% del coste.
- **C5** (valle del histograma > 0,25 → pedir alta): MAE 13,18 · AsCast 0 / Q980 6+6. Mismo patrón: la puerta
  reconoce AsCast y no le pide la alta.

## Diagnóstico (medido + supuesto)
- Medido: ambas puertas piden alta a Q980 (6 de 8 por espécimen) y NUNCA a AsCast. La ganancia sale entera de
  no gastar la alta en AsCast (que la empeora +1,7 pp) y sí en Q980 (que la mejora). Por eso las dos dan ~13,1-13,2.
- Supuesto: el ruido y el valle son dos caras del mismo hecho físico — el as-cast es más grueso/liso, el templado
  más fino/ruidoso —, así que CUALQUIER señal de "calidad de imagen" (ruido, valle, gradiente) separa AsCast de
  Q980. Probé las tres en análisis libre: rho con delta -0,50, -0,53, -0,50, todas confundidas con el espécimen.

## Mejor nodo
C4 (13,11 pp). No es un hallazgo por la regla (MAE > 12 pp), y además su ventaja es **reconocer la muestra**:
elegí el umbral 13,0 sabiendo que AsCast queda por debajo y Q980 por encima. Con n=3 (un solo as-cast) no se
puede afirmar que "imagen ruidosa → la alta ayuda" sobreviva a un espécimen nuevo.

## Problema principal descubierto
El valor de la vista cara lo decide el ESPÉCIMEN (tratamiento térmico), no la imagen individual. Una puerta
por-región (lo único que permite el `decidir` del banco, que no ve las demás regiones) solo puede batir al azar
si su umbral separa as-cast de templado, es decir, reconociendo el espécimen. No existe aquí una señal
generalizable de "esta imagen concreta mejorará con más señal", por la misma razón que en la rama B ninguna
señal de imagen ordena el error dentro de una muestra: la dificultad la marca el espécimen, y n=3 no deja
calibrarlo.

## La rama que yo no seguí pero seguiría otro
Aprovechar la OTRA vista barata, **se_low**, como detector complementario: pedir bse_low + se_low (ambas
baratas) y decidir la alta por DESACUERDO entre las fracciones de ambos detectores (topografía vs composición).
No la seguí porque el desacuerdo entre detectores/umbrales ya está refutado (B3, B8, C3) y el SE estima mal
(23-31 pp). Otro podría reabrirla con un bosque sobre SE en vez de umbrales, aunque el patrón de C4/C5 sugiere
que también acabaría reconociendo el espécimen.

## Verificado / inferido / desconocido
- **Verificado**: C4 = 13,11 y C5 = 13,18 (salida del banco, 2 ejecuciones). La alta ayuda a Q980 y estorba a
  AsCast (dos pares de semillas: 12345 y semilla1). El umbral de C4 se eligió conociendo las muestras.
- **Inferido**: que ruido, valle y gradiente son intercambiables porque todos reflejan el estado de tratamiento
  térmico; que ninguna señal de imagen generalizable decide cuándo pedir otra vista.
- **Desconocido**: si la relación "imagen ruidosa/valle ancho → la alta ayuda" vale para un 4º espécimen
  (imposible con n=3, un solo as-cast).

**Frase física para el resumen:** el beneficio de gastar más tiempo de dwell no depende de la calidad de una
imagen concreta sino del estado metalúrgico del espécimen (el as-cast ya tiene contraste de sobra y la alta lo
sobre-segmenta; el templado, más fino, sí gana señal); como ese estado no se puede leer en una sola imagen sin
haber visto antes el espécimen, pedir otra vista no mejora de forma generalizable sobre el azar en este conjunto.
