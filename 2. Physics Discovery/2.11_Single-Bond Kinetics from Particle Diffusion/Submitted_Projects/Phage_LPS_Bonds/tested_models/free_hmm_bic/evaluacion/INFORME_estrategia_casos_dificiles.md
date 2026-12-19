# Casos difíciles del HMM gaussiano libre y estrategia para mejorarlo

Reto 2.11 · continuación de `INFORME_hmm_libre_bic.md` · 17-12-2026

---

## Resumen

| | Base (HMM libre + BIC del repo) | **Estrategia (V3d)** | HMM físico v2 (repo, datos reales) |
|:--|--:|--:|--:|
| Acierto exacto, dt = 1 s (gemelos) | 45,0–45,8 % | **54,5 %** | 55,0 % |
| ±1, dt = 1 s | 91,4–91,9 % | **96,8 %** | 96,3 % |
| Error absoluto medio (MAE), dt = 1 s | 0,64 | **0,49** | 0,49 |
| Error \|log10\| de `kon` / `koff+kdig` / `D_anchor`, dt = 1 s | 0,16 / 0,13 / 0,045 | **0,067 / 0,073 / 0,011** | 0,024 / 0,029 / 0,018 |
| Acierto exacto, dt = 5 s (películas reales) | 37,7 % ¹ | **40,3 %** (V3db2) | — |
| Tiempo de ajuste por película (dt = 1 s, 1 núcleo) | ~8–9 min (K = 1…8, 3 arranques) | **2–4 min** (un solo ajuste) | — |

¹ Para la base se tomó la mejor de 4 combinaciones (vecinas o libres, nombrado por orden o por ley), eligiéndola con la verdad. Es una base optimista.

**La estrategia sube el acierto exacto unos 9 puntos a dt = 1 s y deja al HMM libre a la altura del HMM físico v2, con un ajuste 2 a 4 veces más rápido.** Las ganancias salen de atacar los dos casos difíciles que más pesan:

1. **Partículas más lentas o más rápidas que la media.** Concentran la mitad de los errores grandes. Se resuelven con una escala de D por traza.
2. **Niveles altos (k = 5–6) y orden de los estados.** Se mejoran imponiendo la escalera D_a/(k + δ) en lugar de dejar K varianzas libres.

Quedan tres casos difíciles que el modelo libre no puede resolver: k = 6, los fotogramas justo en un cambio de k y dt = 5 s.

Cifras sobre los tres gemelos simulados de las películas con `bonds` (validados contra los datos reales en el informe anterior) y sobre las tres películas reales submuestreadas a dt = 5 s. **Faltan datos reales a dt = 1 s;** el comando para comprobarlo está en la sección 6.

---

## 1. Casos difíciles: dónde se equivoca el modelo base

Se cruzó el error de cada posición con rasgos calculados a partir de la verdad. Modelo base: HMM libre del repo con K = 6, transiciones vecinas y marginales (`casos_dificiles.py`). Medias de los tres gemelos a dt = 1 s:

| Caso | % de posiciones | Acierto base | % de los errores | % de los errores de ≥ 2 enlaces |
|:--|--:|--:|--:|--:|
| **k verdadero = 5 o 6** | 24,5 | 34 % y 21 % | 31 | **50** |
| **Traza con D < 0,8× o > 1,25× la media** | 21,1 | 29 % y 31 % | 27 | **49** |
| A 0–1 fotogramas de un cambio de k | 19,0 | 40 % | 21 | 26 |
| Tramo sin huecos de ≤ 15 pasos | 6,3 | 38–43 % | 7 | 9 |
| Nivel que dura ≤ 5 fotogramas | 4,3 | 34–38 % | 5 | 8 |
| Primer o último par de fotogramas de la traza | 0,6 | 43–53 % | 1 | 1 |

**Cómo se equivoca:**

- **Por nivel.** Sobreestima k en los niveles bajos (sesgo +0,58 en k = 1) y lo subestima en los altos (−1,15 en k = 6). Los estados libres no coinciden con los niveles reales.
- **Por partícula.** Las partículas lentas salen con +0,8 enlaces de más y las rápidas con −0,85 de menos. Es un error sistemático de **toda la traza**, no ruido.

A dt = 5 s (datos reales) aparece un caso más: el ajuste libre con K = 6 **colapsa estados**. En 8PXAOX casi todo k ≥ 3 queda en un solo estado. Además, el resultado depende mucho del arranque: el acierto de 9HV39E cambia de 29 % a 40 % según la inicialización. También hay más cambios de ±2 enlaces dentro de un mismo paso (3–9 %).

## 2. Estrategia: un remedio por caso

El código está en `hmm_libre_plus.py`. Se mantiene un HMM gaussiano no supervisado que nunca lee `bonds`.

| # | Cambio | Caso que ataca |
|:--|:--|:--|
| 1 | **No cortar en los huecos:** el paso de s fotogramas usa M^s y varianza s·v. La distribución inicial solo se aplica al aterrizaje | tramos cortos, k = 1 al inicio |
| 2 | **Estado de salida:** probabilidad x_j de dejar la superficie; las trazas que terminan antes del final de la película la usan | k = 1 al final de la traza |
| 3 | **Escala de D por traza:** e = D_traza/D_película, integrada sobre 5 valores (ln e ∈ [−0,4, 0,4]) con pesos aprendidos | partículas lentas o rápidas |
| 4 | **Escalera semi-libre:** v_j = c/(j + δ), 2 parámetros en lugar de K. El estado j es j enlaces por construcción | k altos, estados colapsados, nombrado |
| 5 | **δ fijo en 0,24**, calibrado con los ejemplos | δ aprendido sale sesgado a la baja |
| 6 | **K = N**, sin barrido de BIC | el K de BIC no es N; ahorra 8 ajustes |
| 7 | **Saltos de ±2 cuando dt ≥ 5 s** | cambios de dos enlaces dentro de un paso |

Se probó también una **emisión por par de estados**: el paso usa la media de las varianzas de los estados inicial y final, para el desenfoque cuando k cambia dentro del fotograma. **No mejoró** (diferencias de 0,7 puntos como máximo) y es 3,7 veces más lenta, así que se descartó.

## 3. Resultados de la ablación

![Ablación](figuras/fig4_ablacion.png)

**dt = 1 s (gemelos), acierto exacto / ±1 (media de los tres):**

| Variante | Qué añade | Exacto | ±1 | MAE |
|:--|:--|--:|--:|--:|
| Base, K de BIC | — | 45,8 % | 91,9 % | — |
| Base, K = 6 | — | 45,0 % | 91,4 % | 0,64 |
| V1 | huecos + salida | 47,2 % | 92,6 % | 0,61 |
| V2 | V1 + escala por traza | 53,0 % | 95,2 % | 0,52 |
| V3 | V2 + escalera, δ aprendido | 53,3 % | 95,6 % | 0,51 |
| **V3d** | **V2 + escalera, δ = 0,24** | **54,5 %** | **96,8 %** | **0,49** |
| V4 | V1 + escalera, sin escala por traza | 46,0 % | 91,1 % | 0,64 |

Por gemelo, V3d da 51,3 %, 54,8 % y 57,6 %. La escala por traza es la mejora decisiva: +5,8 puntos sobre V1. La escalera sola no basta (V4), pero sumada a la escala corrige el gemelo más difícil (8PXAOX: 47,8 % con δ aprendido → 51,3 % con δ fijo).

**dt = 5 s (películas reales):**

| Variante | 8PXAOX | BWPU3Z | 9HV39E | Media | ±1 |
|:--|--:|--:|--:|--:|--:|
| Base K = 6 (mejor de 4, elegida con la verdad) | 34,4 | 38,3 | 40,4 | 37,7 | 85,3 |
| V3d (solo vecinas) | 29,2 | 32,0 | 40,5 | 33,9 | 79,7 |
| V3b2 (saltos ±2) | 34,2 | 43,6 | 42,0 | 39,9 | 87,0 |
| **V3db2 (saltos ±2, δ = 0,24)** | **35,3** | **43,2** | **42,3** | **40,3** | **87,5** |

A dt = 5 s, la condición imprescindible es **permitir saltos de ±2**: sin ellos la escala y la escalera empeoran el resultado.

**Otros escenarios (dt = 1 s):**

| Escenario | Base | Estrategia |
|:--|--:|--:|
| Pocos datos (como C14, 60 mil pasos) | 50,5 % (K de BIC = 4) | **59,9 %** (V3d) |
| N = 18, acierto exacto | 29,4 % (K de BIC = 6) | **34,3 %** (V4d, K = 18) ² |
| N = 18, por rangos {1, 2, 3, 4–6, 7+} | 57,9 % | **63,9 %** |
| Ideal (sin variación entre partículas, δ = 0) | 54,9 % (K = 6) | 54,1 % (V3, δ aprendido) |

² Con K = 18 la variante con escala por traza tardaba más de 15 minutos en este entorno. Solo se ajustó la versión sin escala (V4d), así que es una cota inferior de la estrategia.

El escenario ideal muestra el límite: si no hay variación entre partículas, la estrategia no gana nada, porque la base ya rinde lo máximo. También muestra un riesgo: **un δ fijo equivocado cuesta caro.** Con δ = 0,24 cuando el verdadero es 0, el acierto cae a 46,9 % (variante V3db2). Por eso δ debe calibrarse con películas de verdad conocida. Si no hay ninguna, conviene dejarlo libre (V3).

## 4. Qué casos difíciles mejoraron

![Casos difíciles](figuras/fig5_casos_dificiles.png)

| Caso (gemelos, dt = 1 s) | Base | V3d | Cambio |
|:--|--:|--:|--:|
| Traza con D < 0,8× la media | 29,0 % | 53,1 % | **+24,1** |
| Traza con D > 1,25× la media | 30,8 % | 52,8 % | **+22,0** |
| Primeros 2 fotogramas de la traza | 53,3 % | 92,7 % | +39,4 |
| Últimos 2 fotogramas de la traza | 42,9 % | 76,7 % | +33,8 |
| Tramo sin huecos de ≤ 5 pasos | 38,4 % | 57,2 % | +18,8 |
| k = 1 | 51,5 % | 69,0 % | +17,5 |
| k = 5 | 33,7 % | 45,7 % | +12,0 |
| Lejos de cualquier cambio de k (> 15 fotogramas) | 48,0 % | 62,0 % | +14,0 |
| **k = 6** | 21,0 % | 22,5 % | +1,5 |
| **Justo en un cambio de k (0 fotogramas)** | 39,5 % | 44,2 % | +4,7 |
| **Nivel de ≤ 2 fotogramas** | 33,6 % | 38,8 % | +5,2 |

- **Escala por traza:** el acierto ya no depende de si la partícula es lenta o rápida (53 % en los extremos, 56 % en el centro). La escala estimada por traza tiene una correlación de 0,73–0,82 (en log) con la verdadera.
- **Sesgo por nivel:** se reduce (k = 1: +0,58 → +0,33; k = 6: −1,15 → −0,95), pero no desaparece.

**Siguen difíciles:**

- **k = 6:** su D difiere solo un 17 % de la de k = 5 y dura pocos segundos.
- **Fotogramas en un cambio de k y niveles muy breves:** el paso mezcla dos niveles.
- **dt = 5 s.**

Los tres son límites de información de los datos más que del ajuste. Lo único que puede moverlos es usar más estructura física: transiciones atadas a dos tasas (kon, koff + kdig), que es lo que hace el v2.

## 5. Cinética como subproducto

Con K = N y estados que son enlaces, las transiciones esperadas permiten estimar las tasas:

| | `kon` | `koff + kdig` | `D_anchor` |
|:--|--:|--:|--:|
| Base, gemelos dt = 1 s | 0,157 | 0,125 | 0,045 |
| **V3d, gemelos dt = 1 s** | **0,067** | **0,073** | **0,011** |
| V3d, reales dt = 5 s (SAUJ7P, FZKVZK, X6BIQ3) | 0,27 | 0,18 | 0,034 |
| HMM físico v2 (repo, reales dt = 1 s) | 0,024 | 0,029 | 0,018 |

`D_anchor` llega al nivel del v2. Las tasas mejoran a la mitad, pero siguen de 2 a 3 veces peor que el v2, y a dt = 5 s no son fiables. Para la cinética, el v2 sigue siendo la referencia.

## 6. Cómo entrenarlo (configuración recomendada)

`etiquetar_plus.py` aplica V3d, o V3db2 si dt ≥ 5 s, a la carpeta `public/` del reto. Escribe `bonds/<movie_id>.csv` en el formato de entrega y un CSV con `D_anchor` y las tasas:

```bash
cd hmm_libre_bic/evaluacion
python etiquetar_plus.py C:/ruta/public salida_plus --sets examples_bonds          # valida contra la verdad
python etiquetar_plus.py C:/ruta/public salida_plus --sets data,test --procs 8     # todas las películas
```

Se comprobó sobre las tres películas reales a dt = 5 s, con los mismos números de la tabla.

**Reglas de entrenamiento que salen de este trabajo:**

1. **No usar BIC para elegir K:** usar K = N. Es más exacto y ahorra 7 de cada 8 ajustes.
2. **Integrar siempre una escala de D por traza.** Es la mejora más grande (+6 puntos) y la que corrige los errores grandes.
3. **Imponer la escalera v_j = c/(j + δ)** con δ calibrado en las películas con verdad (0,24; dejando una fuera da 0,22–0,26). Si no hay películas para calibrar, aprender δ.
4. **No cortar en los huecos;** modelar la salida y aplicar la distribución inicial solo al aterrizaje.
5. **A dt ≥ 5 s, permitir saltos de ±2.**
6. **Decodificar con marginales, por la mediana.** Frente a la moda, difiere menos de 0,5 puntos a dt = 1 s y gana hasta 1,2 a dt = 5 s.
7. **Para N = 18,** entregar k con K = 18 y la escalera, y evaluar también por rangos.

## 7. Siguiente paso sugerido

La estrategia lleva el modelo libre hasta donde el modelo libre puede llegar. Para k = 6, los cambios de k y dt = 5 s, el siguiente salto es **juntar esto con el v2**:

- usar las transiciones del v2 (expm(Q·dt) con kon y koff + kdig) en lugar de transiciones libres;
- usar la emisión D_a/(k + δ) con escala por traza de esta estrategia en lugar de D_anchor/k + ruido.

Debería mejorar los niveles altos y quitar el factor de calibración de `D_anchor` del v2.

## 8. Archivos

| Archivo | Qué hace |
|:--|:--|
| `casos_dificiles.py` | rasgos por posición y tabla de errores por caso difícil |
| `hmm_libre_plus.py` | el modelo mejorado (huecos, salida, escala por traza, escalera, emisión por par) |
| `correr_plus.py` | ablación de variantes en gemelos y reales; reanudable |
| `analizar_plus.py` | tablas `resultados/plus/*.csv` y figuras 4 y 5 |
| `etiquetar_plus.py` | configuración recomendada sobre `public/`; escribe los bonds en formato de entrega |
| `resultados/casos_dificiles/` | errores por caso del modelo base y matrices de confusión |
| `resultados/plus/` | ablación, casos comparados, escala recuperada y N = 18 por rangos |
