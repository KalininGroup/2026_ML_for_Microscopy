# ARBOL — rama B (dudar) de deepseek

Base: A2 (`claude_code_r2.py`, bosque por píxel multiescala, rasgos por rango intra-imagen, bse_low,
EXTRA=0, SEED=12345) → MAE interno 13,96 pp, dispersión pred/verdad 0,20, correlación intra-muestra +0,25.
Su predicción es casi constante dentro de cada muestra: **error de una región ≈ |verdad − nivel_entrenado|**.

## Dibujo del árbol (rama B, desde la base)

```
B. saber cuándo dudar
├── B1..B7 (previos) ......................... cerradas: no ordenan el error (ARBOL común)
└── deepseek
    ├── B8   desacuerdo base vs alt (bug muestreo) .... P5 p=0,188 → refutado
    ├── B8b  B8 corregido (mismo muestreo) ............ P5 p=0,314 → refutado (rama cerrada)
    └── criba libre (sin banco, P5 exacto sobre errores fijos):
         mean p=0,124 · p95 p=0,066 · dwell/Nital p=0,112 · distancia-a-entrenamiento p=0,102-0,257
```

## Resultados de cada nodo (verificado, salida del banco / criba)
- **B8** (dos bosques con muestreo intercalado; bug): MAE 14,19; riesgo=|f_alt−f_base|, Spearman por grupo
  −0,80 +0,80 +0,20 +0,40 +1,00 +0,60; abstenerse 50 %: 11,47 (P2 p=0,102) · **P5 p=0,188**.
- **B8b** (mismo muestreo, base = A2 exacto, MAE 13,96): Spearman −0,80 +1,00 −0,80 +0,40 +1,00 +0,60;
  abstenerse 50 %: 13,08 (P2 p=0,336) · **P5 p=0,314**. El desacuerdo entre un estimador "plano" (invariante
  al contraste) y otro "móvil" (rasgos locales sin rango) NO ordena el error dentro de la muestra.
- **Criba libre** (reproduce `senal.py` exacto sobre los 24 errores fijos de la base; no gasta banco):
  - Techos: oráculo por fila P5 p=0,0001; **oráculo de imagen** (error medio por ROI) P5 p=0,0036;
    oráculo |verdad−media_entrenada| P5 p=0,0003. → *P5 sí es alcanzable si se estima la fracción*.
  - Señales no supervisadas: `p95` (brillo) P5 p=0,066 (límite, con ~15 señales cribadas = probable azar
    por comparaciones múltiples, y confundido con el espécimen); `dwell/Nital` P5 p=0,112; `mean` P5 0,124;
    distancia de apariencia global a la distribución de entrenamiento (L1/L2/brillo) P5 0,102–0,257 (no).

## Mejor nodo
Ninguno alcanza P5 ≤ 0,10. El "mejor" resultado es el diagnóstico estructural (criba): el techo de una
señal de imagen (error medio por ROI) es P5 p=0,0036, pero acercarse exige estimar la fracción real de cada
región, y esa estimación (misión "medir") no se consigue entre especímenes.

## Problema principal descubierto
El error de una región lo decide |verdad − nivel que enseñó la muestra de entrenamiento|, y el signo
(Detalle vs General peor) se invierte según qué muestra entrenó. Una señal de imagen es determinista por
región, así que solo puede predecir la "dificultad media" de cada región; pero la dificultad depende de la
**fracción real** (Detalle/General), que ninguna señal sin máscara sigue de forma robusta entre especímenes.
La causa física: **la polaridad del contraste carburo/matriz se invierte entre especímenes** (en AsCast los
carburos salen brillantes y su Detalle_Nital, 62 % de carburo, es la imagen más clara), así que el brillo o
la textura no indican cantidad; el estimador "móvil" (rasgos sin rango) también se queda plano en AsCast,
justo donde están los errores mayores (AsCast_Detail_Nital: 33,6 pp de media).

## La rama que yo no seguí pero seguiría otro
El metadato de adquisición **dwell/ataque (Nital 0,3 µs vs Vilella 0,5 µs)** es el predictor más fuerte
conocido (abstenerse de Nital → 11,73 pp a cobertura 50 %; P5 p=0,112, no significativo). Otro seguiría por
ahí: tratar Nital y Vilella como modelos separados, o usar `replay.available` (dwell) como regla de decisión
(aceptar Vilella, dudar de Nital), aunque no pasa P5 con n=3.

## Verificado / inferido / desconocido
- **Verificado**: B8 MAE 14,19; B8b MAE 13,96 y P5 p=0,314; los techos y cribas anteriores (salida del banco
  y de scripts libres). 2 ejecuciones del banco (B8, B8b), 0 de corrección sobre el externo.
- **Inferido**: que el desacuerdo de estimadores no ordena el error porque el "móvil" no sigue a AsCast;
  que p95 es un falso positivo por comparaciones múltiples (no prerregistrado).
- **Desconocido**: si alguna señal sobreviviría a una muestra nueva (n=3; imposible de confirmar aquí).

**Frase física para el resumen:** el error de la fracción no lo marca el aspecto de una imagen concreta sino
el nivel que enseñó la muestra de entrenamiento y la polaridad del contraste carburo/matriz del espécimen
retenido; sin calibrar esa polaridad (inalcanzable sin máscara), ninguna señal de imagen avisa de qué imagen
concreta está mal medida, y solo el metadato de adquisición (dwell de Nital vs Vilella) roza una señal débil.
