# RESULTADO — raíz "autonomía con incertidumbre de forma" (17 dic ~04:15)

## Árbol de nodos ejecutados (banco interno, 24 filas; menor error es mejor; base B = 13,96 pp)
Todos los números son P2/P5 de `senal.py` (P5 = permuta el riesgo DENTRO de la muestra, detecta mediciones, no muestras).

```
raíz: ¿una señal de forma predice cuándo desconfiar de la medida (U-Net / objetos)?
├── D1 entropía por objeto sobre la segmentación U-Net ............ VIVA (mejor nodo)
├── D2 estabilidad de la fracción U-Net al umbral (0,3–0,7) ........ REFUTADA  P5 p=0,245
├── D3 conformal leave-one-specimen-out (dentro del entrenamiento) . REFUTADA  P5 p=0,280
└── D4 abstención por muestra completa ........................... descriptivo (ver abajo)
```

### D1 — entropía por objeto (hipótesis física confirmada en el banco, pendiente de imágenes nuevas)
Señal: ambigüedad `4p(1-p)` promediada DENTRO de los objetos conectados de la máscara U-Net
(no por píxel suelto). Mismo modelo/entrenamiento que `unet_u1.py`; solo cambia cómo se agrega el riesgo.

| semilla | MAE todo | aceptadas (50 %) | P2 (p) | P5 (p) | ganancia |
|---|---|---|---|---|---|
| 12345 | 14,47 | 5,83 | 0,002 | **0,001** | 8,6 pp |
| 1 | 16,14 | 7,82 | 0,005 | **0,038** | 8,3 pp |
| 2 | 14,83 | 6,84 | 0,004 | **0,036** | 8,0 pp |
| 3 | 12,08 | 6,36 | 0,024 | 0,124 | 5,7 pp |

**Pasa P5 en 3 de 4 semillas** y con ganancia grande en las cuatro. Es la primera señal del proyecto que
supera P5 (el riesgo ordena el error DENTRO de una misma muestra). La misma señal sobre el bosque B no
funciona (P5 p=0,214): la incertidumbre informativa viene de la U-Net que mira FORMA, no del clasificador por píxel.

**Cuidado (no lo vendas como demostrado):**
- Semilla 3 NO pasa P5 (p=0,124) aunque la ganancia siga siendo grande (5,7 pp): el orden dentro de la
  muestra no se distingue del azar en esa semilla. La señal es frágil a la semilla.
- El entrenamiento U-Net es NO determinista en GPU: repetir la misma semilla da MAE 13,5–16,1. La medida
  U-Net es inestable (dispersión por grupo 1,0–2,0 frente a 0,20 de B); el "riesgo" se calcula sobre una
  medida que a veces es peor que B.
- El precedente S9 (dispersión entre árboles) pasó 3/4 semillas internas y NO se confirmó en imágenes nuevas.
  D1 corre el mismo riesgo. **Pendiente de confirmar en imágenes nuevas.**

### D2 — estabilidad al umbral (REFUTADA)
`(p>0,3)−(p>0,7)` sobre el mapa U-Net: aceptadas 8,63 pp, P2 p=0,053, P5 p=0,245. Reconoce la muestra, no la medición.

### D3 — conformal LOO por espécimen (REFUTADA)
Nonconformidad calibrada dejando una región fuera DENTRO del entrenamiento (n=4, un espécimen): P2 p=0,346, P5 p=0,280.
Con 3 muestras no intercambiables no hay garantía de cobertura (declarado) y, como heurística, no ordena.

### D4 — abstención por muestra (descriptivo; n=3, sin p)
Riesgo medio por muestra (todas las semillas): AsCast 0,34–0,40 (error 22–26 pp) > Q980_9h 0,24–0,30 > Q980_0h 0,22–0,24.
La señal agrega correctamente y marca AsCast como la muestra de la que desconfiar. No se puede validar (n=3).

## Caminos NUEVOS descubiertos (no probados; potencial)
1. **Incertidumbre agregada por objeto, no por píxel.** La frontera entre "ambigüedad por píxel" (refutada, B2) y
   "entropía por objeto" (D1) es una idea nueva con apoyo físico: en AsCast los carburos son grises medios/varillas
   finas y la U-Net duda de objetos enteros, no de píxeles sueltos. Generalizar a `objetos_o1.py` (la máscara ya
   filtrada) y a entropía por objeto de TAMAÑO grande es barato.
2. **Conjuntos/MC-dropout de la U-Net** (incertidumbre espacial de verdad) — sin probar; necesita más GPU.
3. **Riesgo cruzado entre U-Net y bosque B** (desacuerdo de forma) como señal de confianza — sin probar.
4. **Abstención por muestra** vía riesgo medio (D4): la política natural es "si la muestra parece AsCast, abstente
   de toda la muestra", no de una región. Con n=3 solo se puede describir.

## Mejor nodo y cómo repetirlo
`candidatos/unet_risk_r1.py` (importa `unet_u1`; riesgo = entropía por objeto). Repetir:
```
SEED=12345 python trabajo-3.19/harness.py trabajo-3.19/candidatos/unet_risk_r1.py --interno
```
3 semillas: SEED=1,2,3 (ya guardadas en `resultados/unet_risk_r1_s*`). Figuras en `figuras/`
(seeds_summary.png, error_coverage_entropy.png, risk_vs_error.png). Preregistro en `PREREGISTRO.md`.

## Qué invertir las próximas horas y por qué
1. **Confirmar D1 en imágenes nuevas** (como se hizo con S9 en `PREREGISTRO-DISPERSION.md`): 24 imágenes 5/20 kV que
   no sirvieron para elegir la señal. Es el único test que separa una señal real de una suerte por comparaciones
   múltiples (ya van ~45 señales probadas). Es lo más importante.
2. **Estabilizar la medida U-Net** (más pasos, media de 3 semillas, o ensemblar U-Nets): la señal solo vale si la
   fracción subyacente es fiable; hoy la U-Net sola oscila 12–16 pp.
3. **Entropía por objeto sobre la máscara filtrada de `objetos_o1`** (barato, no necesita GPU): si la señal D1
   sobrevive al filtro de objetos, se puede tener una señal de forma sin U-Net.

## Lo que no sé
- Si D1 sobrevive a imágenes nuevas (espero que no, por el precedente S9; pero su base física —forma, no píxel— es
  distinta y es la apuesta honesta de esta raíz).
- Por qué la semilla 3 falla: ¿mejor U-Net = menos señal, o la señal es ruido? No lo sé con 24 filas.
- Si el "riesgo por objeto" generaliza a otros materiales/microscopios (los rasgos de forma dependen de la escala).
- Cómo fijar un UMBRAL de riesgo para decidir aceptar/abstenerse sin sobreajustar (hoy solo informo el orden, no la
  política): con n=3 muestras no hay datos para calibrarlo.

## Honestidad
Nada de lo anterior sustituye al método B (13,96 pp interno) como medida entregada. D1 es una señal de "cuándo
desconfiar" prometedora y físicamente motivada, PERO: 1/4 semillas falla, la medida U-Net es inestable, y 24 filas
con ~45 intentos previos hacen muy probable un falso positivo. Solo se llama "demostrado" si se confirma en imágenes
nuevas; por ahora es evidencia exploratoria.
