# v0 — HMM de nacimiento-muerte (reto 2.11, Single bond kinetics)

Primera versión completa y puntuada. Este documento explica **todo** lo que hace el código,
con las ecuaciones, los hiperparámetros, los resultados con `score.py` y las decisiones
discutibles, para que el equipo pueda revisar que esté bien hecho o proponer cambios.

Archivos de esta carpeta:

| archivo | qué hace |
|---|---|
| `hmm_pelicula.py` | ajusta el HMM a **una** película y escribe sus parámetros y sus bonds |
| `correr.py` | lanza `hmm_pelicula.py` sobre un conjunto de películas en paralelo (reanudable) |
| `armar_v0.py` | evalúa con `score.py` en los ejemplos, calibra y escribe la carpeta `submission/` |

---

## 1. Qué hay que resolver

Para cada una de las 150 películas (75 en `data/`, 75 en `test/`):

1. **Bonds**: el número de enlaces k (1…N) de la partícula en **cada fila** de cada trayectoria.
2. **Constantes** de la película: `kon`, `koff`, `kdig` (1/s) y `D_anchor` (µm²/s).

`score.py` puntúa los bonds con acierto exacto y error absoluto medio, y las constantes con
el error absoluto medio en log10, con un suelo `EPS` (1e-4 para las tasas, 1e-3 para D_anchor).
También puntúa `n_binders` (N) por acierto exacto si viene en las respuestas.

Datos: `x_um`, `y_um` en µm; `t_s` en s. dt = 1 s en la mayoría de las películas, 0,2 s en C10 y 5 s en C11.
N = 6 en 13 condiciones y N = 18 en C01 y C03. En `test/` la condición (y por tanto N) no se da.

## 2. El modelo

El README del reto da el proceso con el que se generaron los datos. Lo traducimos a un
**modelo oculto de Markov (HMM)**:

- **Estado oculto**: $k_t \in \{1,\dots,N\}$ enlaces en la fila $t$. El estado $0$ es absorbente:
  la partícula se va y la trayectoria termina.
- **Dinámica** (cadena de Markov en tiempo continuo, generador $Q$):

$$k \to k+1 \;\text{a tasa}\; \lambda_k = k_{on}c\,(N-k), \qquad k \to k-1 \;\text{a tasa}\; \mu_k = (k_{off}+k_{dig})\,k$$

  Se estiman dos tasas efectivas por película: `kon_c` $= k_{on}c$ y `koff_kdig` $= k_{off}+k_{dig}$.
  **En v0, $c$ se toma constante en toda la película** (ver §8).

- **Transición entre dos filas** separadas por $s$ fotogramas (s > 1 cuando hay un hueco de detección):

$$A^{(s)} = \exp(Q\,s\,\Delta t)\big|_{1..N,\;1..N}$$

  Se usa la exponencial de matriz (no $I + Q\Delta t$): así salen los saltos de ±2 que sí aparecen
  en los datos (≈0,04 % de los pasos) y los huecos se tratan sin interpolar. La matriz **no se
  renormaliza**: lo que falta para sumar 1 es la probabilidad de haberse ido, así que "seguir
  visible" también es información.

- **Final de la trayectoria**: si la última fila está a más de `MARGEN_FIN = 10` fotogramas del
  final de la película, la partícula **se fue** y se multiplica por

$$P(\text{irse en un } \Delta t \mid k) = \exp(Q\Delta t)_{k,0}$$

  que en la práctica solo es grande para k = 1 (y algo para k = 2). Medido en los ejemplos:
  ninguna trayectoria termina con k ≥ 3, y ninguna reaparece con otro `track_id`.
  Si la trayectoria llega al final de la película, no se añade nada (la cortó la grabación).

- **Emisión**: la fila $t$ emite el desplazamiento del paso que **sale** de ella,
  $(\Delta x, \Delta y)$ de $t$ a $t+1$, gaussiano isótropo con varianza por coordenada

$$v_k = \frac{2\,D_{anchor}}{k}\,s\,\Delta t + \text{off}$$

  $D_{anchor}/k$: con k anclas la partícula difunde como el promedio de k LPS.
  `off` $= 2\sigma^2$ junta el ruido de localización y el *wobble* alrededor de las anclas.
  No se multiplica por $s$ porque el ruido está en las posiciones, no en el paso.
  La última fila de cada trayectoria no emite.

- **Estado inicial** $\pi$: probabilidad de k en la primera fila observada. Se **aprende**.
  No es exactamente "k = 1": la partícula aterriza con 1 enlace, pero puede ganar otro antes
  del primer fotograma (en los ejemplos, entre 0,5 % y 5 % de las trayectorias empiezan con k = 2).

Parámetros que se ajustan por película: `kon_c`, `koff_kdig`, `D_anchor`, `off` y $\pi$.

## 3. Ajuste: Baum-Welch (EM), película por película

No hay un modelo entrenado con todas las películas: cada película tiene sus propias constantes
y se ajusta solo con sus trayectorias. **Nunca se usa la columna `bonds`** (el mismo código
sirve para `data/`, `test/` y los ejemplos).

**Arranque** (físico): los primeros pasos de cada trayectoria son con k ≈ 1, así que

$$v_0 = \tfrac12\,\overline{r^2}\ \text{(pasos 1–4, de 1 fotograma)},\quad
\text{off}_0 = \min(0{,}05,\ 0{,}5\,v_0),\quad D_0 = \frac{v_0-\text{off}_0}{2\Delta t}$$

`kon_c` = `koff_kdig` = 0,01 s⁻¹, y $\pi_0$ = 0,95 en k = 1 (el resto repartido).

**Paso E**: forward-backward con escalado, trayectoria a trayectoria. Da las marginales
$\gamma_t(k) = P(k_t = k \mid \text{trayectoria})$, las transiciones esperadas $\xi_t(i,j)$
y la log-verosimilitud.

**Paso M**:

- Tasas (máxima verosimilitud de un proceso de saltos), con los pasos de 1 fotograma:

$$\texttt{kon\_c} = \frac{\sum_k N^{\uparrow}_k}{\Delta t\sum_k T_k\,(N-k)}, \qquad
\texttt{koff\_kdig} = \frac{\sum_k N^{\downarrow}_k}{\Delta t\sum_k T_k\,k}$$

  $T_k$ = número esperado de pasos en k (el tiempo en segundos es $\Delta t\,T_k$),
  $N^{\uparrow}_k$ y $N^{\downarrow}_k$ = subidas y bajadas esperadas.
  Las salidas (trayectorias que se van) cuentan como una bajada desde k = 1.
- Emisión, exacta: minimiza $\sum_k W_k \log v_k + R_k/(2v_k)$ sobre $\log D$ y $\log\text{off}$
  (Nelder-Mead), con $W_k = \sum_t \gamma_t(k)$ y $R_k = \sum_t \gamma_t(k)\,r_t^2$,
  **solo pasos de 1 fotograma**.
- $\pi$ = media de $\gamma$ en la primera fila.

**Parada**: cambio relativo de todos los parámetros < 0,2 %, o 4 vueltas seguidas sin mejorar la
verosimilitud, o 80 vueltas. **Se devuelven los parámetros de la vuelta con mayor verosimilitud**
(ver §8, punto 3).

## 4. Bonds: decodificación por marginales

No se usa Viterbi (la secuencia completa más probable): las métricas son **por fila**.

- Para el acierto exacto, lo óptimo es la **moda** de $\gamma_t$.
- Para el error absoluto medio, la **mediana** de $\gamma_t$.

Se probaron las dos con `score.py` y se eligió la **mediana** (gana por poco en las dos métricas, §6).

## 5. Constantes: calibración y reparto de koff / kdig

1. **N**: en `data/` y en los ejemplos sale de `conditions.csv`. **En `test/`, v0 usa N = 6 para todas**
   (probablemente ~10 de las 75 son N = 18; ver §8). Se entrega también como `n_binders`.
2. **Calibración**: las tasas del EM salen sesgadas hacia abajo. Se corrigen con la media geométrica
   de verdad/estimado en las 3 películas de `examples_kinetics`:

| | factor |
|---|---|
| kon = kon_c × | 1,584 |
| koff + kdig = koff_kdig × | 1,407 |
| D_anchor × | 1,201 |

   **Excepción dt = 0,2 s (C10): las tasas no se calibran** (D_anchor sí). En `data/`, las tasas crudas
   de C10 (mediana kon_c 0,0135, koff_kdig 0,0135) coinciden con las de C09 (dt = 1 s, mismos ajustes
   conocidos) ya calibradas (0,0136 y 0,0137): con fotogramas más finos se pierden menos transiciones.
   Con dt = 5 s (C11) se aplica la calibración de dt = 1 s, aunque sus tasas crudas salen aún más bajas
   (mediana 0,0043 y 0,0059): probablemente se quedan cortas, pero no hay con qué medirlo.
3. **Reparto**: una trayectoria no distingue soltarse de cortar (las dos bajan k en 1), solo ve la suma.
   v0 reparte con la fracción mediana de los ejemplos: **kdig = 54,8 % y koff = 45,2 %** de la suma.
   (Fracciones en los ejemplos: 0,548, 0,733 y 0.)

## 6. Resultados con `score.py` (ejemplos con verdad conocida)

**Bonds** (`examples_bonds`, 3 películas, 1,11 M filas):

| método | acierto exacto | MAE |
|---|---|---|
| "siempre 3" (baseline) | 0,254 | 1,129 |
| HMM anterior (Viterbi, emisión por mínimos cuadrados) | 0,424 | 0,701 |
| **v0, moda** | 0,479 | 0,600 |
| **v0, mediana (entregado)** | **0,481** | **0,596** |

Por película (mediana): 8PXAOX 0,435 / 0,675 · 9HV39E 0,538 / 0,513 · BWPU3Z 0,468 / 0,602.

**Constantes** (`examples_kinetics`, 3 películas; error medio en log10). "Calibrado" se mide
**dejando una película fuera** (factores y fracción calculados con las otras dos), que es lo honesto:

| | kon | koff | kdig | D_anchor |
|---|---|---|---|---|
| mediana constante (baseline) | 0,137 | 0,168 | 0,685 | 0,074 |
| v0 sin calibrar | 0,197 | 0,266 | 0,566 | 0,079 |
| **v0 calibrado (dejando uno fuera)** | **0,141** | 0,290 | 0,707 | **0,046** |

Estimaciones crudas por película:

| película | vueltas | kon_c | koff_kdig | D_anchor | off | tiempo |
|---|---|---|---|---|---|---|
| 8PXAOX | 9 | 0,00852 | 0,00903 | 0,423 | 0,029 | 23 s |
| 9HV39E | 9 | 0,00754 | 0,00909 | 0,545 | 0,028 | 24 s |
| BWPU3Z | 24 | 0,00462 | 0,00216 | 0,402 | 0,009 | 66 s |
| SAUJ7P | 8 | 0,00769 | 0,01169 | 0,500 | 0,032 | 21 s |
| X6BIQ3 | 11 | 0,00664 | 0,00847 | 0,345 | 0,011 | 28 s |
| FZKVZK | 20 | 0,00444 | 0,00299 | 0,545 | <0,001 | 55 s |

Verdad de `examples_kinetics`: SAUJ7P kon 0,0169, koff+kdig 0,0205, D 0,668 ·
X6BIQ3 0,00822, 0,0106, 0,401 · FZKVZK 0,00648, 0,00381, 0,608.

## 7. Hiperparámetros

| | valor | de dónde sale |
|---|---|---|
| estados | k = 1…N, y 0 absorbente | README |
| N en test | 6 (v0) | decisión provisional |
| `MARGEN_FIN` | 10 fotogramas | análisis de cómo terminan las trayectorias |
| arranque off | min(0,05; 0,5·v0) µm² | 0,05 medido en 9HV39E |
| arranque tasas | 0,01 s⁻¹ | orden de magnitud de los ejemplos |
| arranque π | 0,95 en k = 1 | casi todas aterrizan con 1 enlace |
| vueltas EM | máx. 80; tol 0,2 %; 4 sin mejorar | — |
| emisión M-step | Nelder-Mead, xatol = fatol = 1e-6, 400 iter. | — |
| suelos | prob. ≥ 1e-300; tasas ≥ 1e-6; π ≥ 1e-6 | numéricos |
| decodificador | mediana de γ | elegido con `score.py` |
| calibración | ×1,584 · ×1,407 · ×1,201 | 3 películas de `examples_kinetics` |
| fracción kdig | 0,548 | mediana de los 3 ejemplos |

Lo único ajustado mirando la nota es el decodificador, la calibración y la fracción de kdig.

## 8. Supuestos discutibles y problemas conocidos (para revisar)

1. **c(t) constante.** El README dice que c cae porque las partículas digieren LPS, y que `kon` se
   define con c = 1 (inicio de la película). v0 estima un `kon·c` **promedio**, por eso hace falta
   calibrar kon. El sesgo es mayor en SAUJ7P (×2,2), la película con más digestión; pero FZKVZK,
   sin digestión (kdig = 0), también sale ×1,46, así que c(t) no lo explica todo.
   Propuesta v1: estimar kon·c(t) por ventanas de tiempo y extrapolar a t = 0.
2. **Sin variación por partícula.** El README dice que cada partícula sortea sus tasas ±20 %. v0 usa
   las mismas tasas para todas. Propuesta: promediar el forward-backward sobre una rejilla de factores.
3. **El EM no es monótono.** Tras 2–4 vueltas la verosimilitud **baja** un poco y las tasas derivan hacia
   abajo. El paso M de la emisión es exacto, así que la causa probable es el paso M de las tasas
   (es una aproximación de tiempo continuo, ignora los pasos con hueco y las dobles transiciones).
   Mitigación: se devuelven los parámetros de la vuelta con mayor verosimilitud. **Conviene revisarlo.**
4. **`off` inestable.** Va de ~0,03 µm² a casi 0 según la película (FZKVZK). Con el *wobble* y la
   variación por partícula, el modelo puede estar usando `off` para compensar otras cosas.
5. **Calibración y fracción de kdig con 3 películas**, todas N = 6, dt = 1 s, ruido estándar.
   No sabemos si valen para dt = 0,2 o 5 s, N = 18 o ruido alto. Con 3 ejemplos, koff y kdig
   calibrados salen **peor** que sin calibrar.
6. **N = 6 en todo test.** Probablemente ~10 películas de test son N = 18 y saldrán mal.
   Propuesta v1: ajustar con N = 6 y N = 18 y elegir por verosimilitud, validándolo antes en las
   75 películas de `data/`, donde N se conoce.
7. **Pasos independientes.** El HMM supone que los desplazamientos son independientes dado k. La
   anticorrelación de pasos consecutivos es pequeña (σ ≈ 0,035 µm frente a √(off/2)), lo que sugiere
   que el *wobble* tiene memoria entre fotogramas. Si es así, la emisión está mal especificada.
8. **dt = 5 s (C11): `off` muy grande.** En una película de prueba (Z94R8U) sale off ≈ 0,60 µm²
   (≈ 0,03 con dt = 1 s) y D_anchor ≈ 0,23. El ruido de localización no debería depender de dt:
   con pasos largos k puede cambiar dentro del paso y el *wobble* entra entero, y el modelo lo
   mete en `off`. No hay ejemplos con verdad para dt ≠ 1 s, así que no se puede validar.
   Idea: fijar `off` con las películas de dt = 1 s de la misma condición base.
9. **dt = 0,2 s (C10): `off` → 0 y el EM llega al límite de 80 vueltas** (~15 min por película).
   Los parámetros apenas cambian al final, pero no está del todo convergido.
10. **Convención de la emisión**: la fila t emite el paso t → t+1 con el estado de t.
   La alternativa (emitir con el estado de t+1, o con una mezcla si k cambia dentro del paso) no se probó.

## 9. Cómo correrlo

Requisitos: Python ≥ 3.9 con `numpy scipy pandas pyarrow`.

```bash
export P1_DATOS=/ruta/a/Phage_tracking_kinetics_hackaton/public   # o poner esa carpeta en ./datos
python3 correr.py examples_bonds    --procs 6
python3 correr.py examples_kinetics --procs 6
python3 armar_v0.py --solo-evaluar                 # puntúa con score.py, no escribe la entrega
python3 correr.py data --procs 14
python3 correr.py test --procs 14 --N-test 6
python3 armar_v0.py                                # escribe submission_v0/
```

Una película suelta:

```bash
python3 hmm_pelicula.py <tracks/ID.parquet> <N> <dt_s> <n_frames> <carpeta_salida>
```

Salida por película: `params/<ID>.json` (parámetros, verosimilitud, historia del EM, tiempo) y
`bonds/<ID>.parquet` (`track_id, frame, moda, mediana`). Todo es reanudable: las películas con
`.json` ya escrito se saltan.

Coste: 20–70 s por película en un núcleo (dt = 1 s); unas 5 veces más con dt = 0,2 s.
Las 150 películas en un portátil de 16 núcleos tardan alrededor de una hora.

## 10. Qué revisar (lista para el equipo)

- [ ] ¿La emisión y su convención (§2) son correctas? ¿Los huecos están bien tratados?
- [ ] ¿El estado absorbente y el factor de salida al final de la trayectoria son correctos?
- [ ] ¿Las fórmulas del paso M (§3) son las de máxima verosimilitud? ¿Por qué el EM no es monótono (§8.3)?
- [ ] ¿Estamos de acuerdo con la mediana como decodificador?
- [ ] ¿Calibrar con 3 películas es razonable, o es mejor no calibrar koff / kdig?
- [ ] ¿Qué política seguimos con kdig (repartir con 0,548, o algo mejor)?
- [ ] ¿Se puede comprobar el supuesto de pasos independientes (§8.7) en `examples_bonds`?
- [ ] Prioridad para v1: ¿N en test, c(t) o variación por partícula?
