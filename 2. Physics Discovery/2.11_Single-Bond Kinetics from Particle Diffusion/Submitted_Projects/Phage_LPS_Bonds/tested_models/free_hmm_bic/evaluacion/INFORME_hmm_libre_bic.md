# ¿Es apto el reto 2.11 para un HMM gaussiano libre con selección por BIC?

Evaluación del repositorio `Hackathon-ML`, entrenamiento del modelo y comparación con lo esperado.
Fecha: 16-12-2026.

---

## Veredicto

**Apto con límites claros.** El HMM gaussiano libre + BIC sirve para una tarea y media de las cuatro que pide el reto:

| Tarea | ¿Sirve? | Evidencia principal |
|:--|:--|:--|
| Etiquetar k por posición, N = 6, dt = 1 s | **Sí, a nivel del HMM físico v0** | 42–48 % exacto y 88–94 % a ±1 (gemelos simulados); 37–49 % y 84–93 % en datos reales (resultados del repo) |
| Estimar `D_anchor` | **Sí** | error \|log10\| medio 0,016 en las 3 películas con constantes reales (v2: 0,018) |
| Estimar `kon` y `koff + kdig` | **No** | salen bajas (0,5–0,7 veces la verdad); error \|log10\| medio 0,17–0,30 (v2: 0,024–0,029) |
| Decidir N (6 o 18) con el K de BIC | **No** | con N = 6 y todos los supuestos cumplidos, BIC elige K = 4; con N = 18 elige K = 6 |
| Etiquetar con N = 18 o con dt = 5 s | **Débil** | N = 18: 29 % exacto; dt = 5 s real: 24–37 % exacto |

Frente a las referencias del repositorio, el mejor HMM libre queda **7 a 10 puntos por debajo del HMM físico v2** (55,0 %) y alrededor del **78 % del techo medido** (58,9 %). La distancia no es del método de ajuste: en un mundo simulado donde se cumplen todos sus supuestos, el mismo modelo con K = 6 llega a 54,9 %. Se pierde por tres cosas que los datos tienen y el modelo no: la variación de D entre partículas, los huecos de detección y una ley de movilidad distinta de la que dice el README.

---

## 1. Qué hay en la carpeta

| Carpeta | Contenido | Estado |
|:--|:--|:--|
| `Reto_2.11_analisis_completo.md` | análisis de los 4 datasets, HMM físico y HMM libre + BIC sobre datos reales a dt = 1 s | completo, sus números se usan aquí como referencia |
| `hmm_libre_bic/hmm_libre/` | `hmm_libre_bic.py` + `bdhmm.py` (forward-backward vectorizado) y sus resultados en CSV | funciona; ver revisión abajo |
| `Single_bond_kinetics/` | HMM físico v0, v1, v2 (la entrega), resumen, figuras y entregas en ZIP | v2: 55,0 % exacto, 96,3 % a ±1 |

**Los datos crudos del reto (`public/`, trazas en parquet) no están en la carpeta.** Lo único real que se pudo usar para entrenar son las 6 películas de ejemplo submuestreadas cada 5 fotogramas (dt = 5 s), que quedaron en el historial de git de `Single_bond_kinetics` (commit `9e03cfd`, ruta `salidas/sub5/datos/`). Las tres de `examples_bonds` traen la columna `bonds` (verdad) y las tres de `examples_kinetics` tienen constantes conocidas. Para dt = 1 s se usaron gemelos simulados validados contra los datos reales (sección 3.2).

**Revisión del código original del HMM libre** (`hmm_libre_bic.py`, `bdhmm.py`):

- Una sola inicialización por K. El propio análisis ya sospechaba mínimos locales; aquí se confirma (sección 4.5).
- Decodifica con Viterbi. Para una métrica por posición conviene la moda de las marginales posteriores (+2 a 3 puntos medidos).
- Corta las trazas en cada hueco de fotograma. Con 1–4 % de fotogramas perdidos, los tramos quedan en unas decenas de pasos y cada uno vuelve a empezar desde la distribución inicial.
- No modela el final de la traza (la salida desde k = 1), así que no puede ver la pérdida de enlaces desde k = 1.
- Nombra estados con D(k) = D₁·k^-0,9. Funciona, pero la ley que mejor describe los datos es otra (sección 2).
- El conteo de parámetros del BIC es correcto para las dos variantes (vecinas: K + 2(K−1) + K−1; libres: K + K(K−1) + K−1).

---

## 2. ¿Cumplen los datos los supuestos del modelo?

Medido en las trazas reales con `bonds` (pasos con k constante, dt = 5 s), más las tablas a dt = 1 s del repositorio:

| Supuesto del HMM libre | Medida | ¿Se cumple? |
|:--|:--|:--|
| Paso gaussiano isotrópico en cada estado | curtosis por k: 2,81–3,23 (gaussiana = 3) | **Sí** |
| Pasos independientes dado el estado | corr(dx_t, dx_t+1) con k fijo: −0,011 a +0,014 | **Sí** |
| Estados discretos con D propio | D(k) escalonado e igual a dt = 1 y dt = 5 s | **Sí** |
| Cadena de Markov con saltos de ±1 | tasa de subida por sitio libre y de bajada por enlace planas en k; saltos ≥ 2: ~2 % de los cambios a dt = 1 s, 3–9 % a dt = 5 s | **Sí a dt = 1 s**, peor a dt = 5 s |
| Mismo D para todas las partículas en un estado | cada partícula tiene su escala (±17–20 %, el v2 la mide en 0,167) | **No**: infla K |
| Niveles separables | D baja 46 % de k = 1 a 2, pero solo 15 % de 5 a 6, con permanencias de 10–60 s | **Solo k = 1–3** |
| Trazas continuas | 66–86 % de las trazas tienen huecos (1–4 % de fotogramas perdidos) | **No**: el modelo corta |

**Hallazgo nuevo: la ley de movilidad.** Si D = D_anchor/k, como dice el README, el producto k·D(k) sería plano. No lo es: sube y se satura (figura 1). Se ajustaron tres leyes a la D medida con los enlaces reales:

| Ley | Error (rmse en log D), dt = 1 s | Parámetros |
|:--|:--|:--|
| D_a/k + ruido | 0,025–0,030 | ruido igual a dt = 1 y 5 s, así que no es ruido |
| D₁·k^-α (la del repo) | 0,014–0,015 | α = 0,89–0,92 |
| **D_a/(k + δ)** | **0,004–0,006** | **δ = 0,19–0,27** |

D_a/(k + δ) deja un error unas 3 veces menor que la ley de potencia. Físicamente equivale a sumar en serie el arrastre propio de la partícula al de sus k anclas. Dos señales lo apoyan: el factor de calibración de `D_anchor` que necesitó el v2 (1,219) coincide con 1 + δ, y el simulador v4 del equipo (rama en git) ya usa esta forma. Para el HMM libre importa al nombrar estados y al estimar `D_anchor` = D_estado1·(1 + δ).

![Ley de movilidad](figuras/fig1_ley_movilidad.png)

---

## 3. Entrenamiento

### 3.1 Qué se entrenó

- **Motor:** el `bdhmm.py` del repositorio, sin cambios.
- **Añadido** (en `evaluacion/hmm_libre_eval.py`): 3–4 arranques por K (el original, uno que parte en dos el estado más ocupado de la solución con K−1 y escaleras al azar); decodificación por marginales; nombrado de estados con D_a/(k + δ), δ = 0,24; y una proyección física que ajusta `kon·c` y `koff + kdig` sobre las transiciones esperadas del HMM libre con K = N, incluida la salida al final de la traza.
- **K = 1…8**, transiciones vecinas (k → k±1) y libres, BIC = −2·logL + p·ln(n).
- **Datos:**
  - Reales a dt = 5 s: las 6 películas de ejemplo (66–79 mil pasos cada una).
  - Simulados a dt = 1 s (y su versión a dt = 5 s): tres gemelos de las películas con `bonds`, con sus tasas, D_a, δ, número de trazas y huecos medidos, variación por partícula de ±20 % y caída de c(t). Más cuatro escenarios de control: *ideal* (se cumplen todos los supuestos), *ideal + D por partícula*, *N = 18* y *pocos datos* (como C14).

### 3.2 ¿Son creíbles los gemelos simulados?

Sí. Reproducen lo que se mide en los datos reales:

| | Ocupación k = 1…6 | D(k) a dt = 1 s (µm²/s) |
|:--|:--|:--|
| 8PXAOX real | 0,076 · 0,190 · 0,298 · 0,269 · 0,134 · 0,033 | 0,455 · 0,253 · 0,178 · 0,135 · 0,110 · 0,092 |
| 8PXAOX gemelo | 0,075 · 0,192 · 0,294 · 0,266 · 0,140 · 0,033 | 0,466 · 0,258 · 0,179 · 0,138 · 0,112 · 0,095 |

Y el HMM libre se comporta igual sobre el gemelo y sobre la película real:

- **A dt = 1 s**, frente a los resultados reales del repositorio: BIC elige K = 5 en 8PXAOX y 9HV39E en los dos casos. En BWPU3Z elige 8 en la real y 6 en el gemelo. La exactitud con Viterbi queda a 4,3 puntos o menos (8PXAOX: 37,3 % real, 41,6 % gemelo; 9HV39E: 48,8 % y 45,9 %).
- **A dt = 5 s**, frente a las trazas reales submuestreadas: con transiciones libres BIC elige K = 3, 3 y 4 en las tres reales y en las tres simuladas. La exactitud con K = 6 queda a menos de 6 puntos, y la cota con mapeo de la verdad a menos de 1,5.

Por eso los resultados a dt = 1 s de los gemelos se toman como estimación de lo que daría el modelo en los datos completos.

---

## 4. Resultados

### 4.1 Curvas de BIC

![Curvas de BIC](figuras/fig2_curvas_bic.png)

| Datos | K elegido por BIC (vecinas) |
|:--|:--|
| Real dt = 1 s (repo) | 5, 5, 8 |
| Gemelos dt = 1 s | 5, 5, 6 |
| Real dt = 5 s (6 películas) | 3–4 |
| Gemelos dt = 5 s | 4–5 |
| Ideal (N = 6, todo se cumple) | **4** |
| Ideal + D por partícula | 5 |
| N = 18 | **6** |
| Pocos datos (60 mil pasos) | 4 |

Las curvas son planas alrededor del mínimo. Entre el K elegido y su vecino más cercano la diferencia es de 1 a 30 unidades de BIC en 350–400 mil pasos, del mismo orden que lo que mueve la inicialización (sección 4.5).

### 4.2 Etiquetado contra la verdad

Con el K que elige BIC y transiciones vecinas:

| Datos | 8PXAOX exacto / ±1 | BWPU3Z exacto / ±1 | 9HV39E exacto / ±1 |
|:--|:--|:--|:--|
| Real dt = 1 s (repo: 1 arranque, Viterbi) | 0,373 / 0,838 | 0,414 / 0,888 | 0,488 / 0,926 |
| Gemelo dt = 1 s, Viterbi | 0,416 / 0,884 | 0,420 / 0,881 | 0,459 / 0,922 |
| **Gemelo dt = 1 s, marginales** | **0,445 / 0,910** | **0,447 / 0,906** | **0,483 / 0,939** |
| Real dt = 5 s, marginales, nombres por ley | 0,237 / 0,644 | 0,368 / 0,853 | 0,343 / 0,789 |
| Gemelo dt = 5 s, marginales, nombres por ley | 0,278 / 0,704 | 0,317 / 0,797 | 0,362 / 0,822 |

![Exactitud frente a las referencias](figuras/fig3_exactitud.png)

- **Marginales en vez de Viterbi:** +2,4 a 2,9 puntos a dt = 1 s; menos a dt = 5 s.
- **Nombrar por ley o por orden:** a dt = 1 s, con K cerca de N, el orden directo (estado j = j enlaces) gana por 3–5 puntos. A dt = 5 s, con K = 3–4, la ley evita errores grandes cuando hay pocos k = 1–2. En BWPU3Z real sube de 18,9 % a 36,8 %.
- **Forzar K = N = 6** da casi lo mismo que el K de BIC a dt = 1 s (44,6–45,7 % en los gemelos).
- **Escenario ideal con K = 6 y marginales: 54,9 % exacto y 96,2 % a ±1.** Es el nivel del v2: cuando los supuestos se cumplen, el modelo libre alcanza al físico.

### 4.3 ¿El K de BIC indica N?

No. BIC cuenta **cuántos niveles de movilidad se distinguen** con esos datos, no cuántos enlaces hay:

- Con N = 6 y todos los supuestos cumplidos elige 4, porque los niveles 4, 5 y 6 se confunden.
- La variación de D entre partículas añade estados (4 → 5).
- Con N = 18 elige 6.
- Con dt = 5 s baja a 3–4, y con pocos datos a 4.

Esto confirma y explica lo que ya decía la sección 6.5 del análisis original.

### 4.4 Cinética desde el HMM libre

En las tres películas con constantes reales (dt = 5 s), error \|log10\|:

| Película | kon (vecinas / libres) | koff + kdig | D_anchor |
|:--|:--|:--|:--|
| SAUJ7P | 0,22 / 0,25 | 0,29 / 0,35 | 0,016 / **0,006** |
| FZKVZK | 0,11 / 0,35 | 0,05 / 0,29 | 0,033 / **0,018** |
| X6BIQ3 | 0,19 / 0,09 | 0,23 / 0,25 | 0,090 / **0,023** |
| Media | 0,17 / 0,23 | 0,19 / 0,30 | 0,046 / **0,016** |
| HMM físico v2 (repo) | 0,024 | 0,029 | 0,018 |

`D_anchor` = D del estado más rápido × (1 + δ), con transiciones libres, llega al nivel del v2. Las tasas salen sistemáticamente bajas: 0,5–0,7 veces la verdad en las reales a dt = 5 s y 0,7 en los gemelos a dt = 1 s (mediana). El HMM libre suaviza los cambios rápidos de nivel y cuenta menos transiciones de las que hay.

### 4.5 Estabilidad del ajuste

En 196 ajustes con K > 1:

- En el **55 %**, otro arranque superó al original (ganancia mediana: 4 unidades de logL; máxima: 290).
- En **6 de 28** curvas, el K que elige BIC cambia según se use solo el arranque original o el mejor de varios.
- En 9 de 28 curvas la logL todavía baja al añadir un estado, algo imposible en el óptimo global. Quedan mínimos locales aun con 3–4 arranques.

Conclusión práctica: el K de BIC es frágil y no debe tomarse como dato físico.

---

## 5. ¿Se acerca a lo esperado?

| Método | Exacto | ±1 |
|:--|--:|--:|
| Azar (1 de 6) | 0,17 | — |
| Ventana deslizante de D (repo) | 0,41 | — |
| HMM libre + BIC, datos reales, versión original (repo) | 0,37–0,49 | 0,84–0,93 |
| **HMM libre + BIC mejorado (gemelos dt = 1 s)** | **0,45–0,48** | **0,91–0,94** |
| HMM físico v0 (repo) | 0,48 | — |
| HMM físico v2, la entrega (repo) | 0,55 | 0,96 |
| Techo medido con gemelos del v2 (repo) | 0,59 | — |

- **Respecto a lo que reportaba el repositorio para el HMM libre:** se reproduce, con el mismo K en 2 de 3 películas y exactitud a unos 4 puntos. Decodificar con marginales suma 2,4–2,9 puntos. Los arranques múltiples casi no mueven la exactitud, pero estabilizan la elección de K.
- **Respecto a la verdad:** acierta el k exacto en casi la mitad de las posiciones y queda a ±1 en más del 90 %. Los errores caen donde la física lo obliga: niveles altos con diferencias de D del 15–20 %.
- **Respecto a la entrega del equipo (v2):** queda por debajo. Para el producto final conviene el HMM físico; el libre sirve como contraste y diagnóstico.

---

## 6. Recomendaciones

1. **No usar el K de BIC para decidir N.** Mantener lo que ya propone el análisis: curtosis, frenado tras aterrizar y el clasificador de condiciones.
2. **Si se usa el HMM libre:** 3 o más arranques por K (incluido partir el estado más ocupado), decodificación por marginales, transiciones vecinas a dt ≤ 1 s, y nombres por ley cuando K < N.
3. **Probar D(k) = D_a/(k + δ) en la emisión del HMM físico v2.** Es el cambio más prometedor que sale de esta evaluación: debería quitar el factor de calibración de `D_anchor` (1,219 ≈ 1 + δ) y ajustar mejor los niveles altos. El simulador v4 del equipo ya usa esa forma.
4. **Usar el HMM libre como control cruzado de `D_anchor`:** D_estado1·(1 + δ) con transiciones libres dio 0,016 de error, sin calibración.
5. **Confirmar con los datos completos.** Con la carpeta `public/`, `correr_reales.py --public <ruta> --sets examples_bonds` repite el análisis a dt = 1 s.

> **Continuación:** los casos difíciles y una estrategia que sube el acierto a ~54,5 % a dt = 1 s están en
> `INFORME_estrategia_casos_dificiles.md`.

## 7. Limitaciones

- Lo único real entrenado aquí está a dt = 5 s (submuestreo). Las cifras a dt = 1 s salen de gemelos simulados, validados contra los datos reales a dt = 5 s y contra los resultados reales del repositorio a dt = 1 s.
- δ y las tasas de los gemelos salen de 3 películas, todas con N = 6, ruido estándar y dt = 1 s.
- El entorno de trabajo no tenía `pyarrow`. Se escribió un lector de parquet mínimo (`parquet_min.py`); sus lecturas reproducen las D(k) por nivel que publica el análisis original.

---

## 8. Archivos y cómo reproducir

Carpeta `hmm_libre_bic/evaluacion/`:

| Archivo | Qué hace |
|:--|:--|
| `hmm_libre_eval.py` | entrenamiento con arranques múltiples, BIC, decodificación, nombrado por ley, evaluación y cinética |
| `simular_peliculas.py` | simulador con verdad conocida (Gillespie exacto, ±20 % por partícula, D_a/(k + δ), huecos, c(t)) |
| `correr_reales.py` | extrae las películas sub5 del historial de git y las entrena; con `--public` usa los datos completos |
| `correr_simulaciones.py` | gemelos y escenarios de control, dt = 1 s y `--dt5`; reanudable |
| `resumen_y_figuras.py` | tablas `resultados/tabla_*.csv` y figuras `figuras/*.png` |
| `parquet_min.py` | lector de parquet en Python puro (por si no hay `pyarrow`) |
| `resultados/real_dt5/` | BIC, evaluación y cinética de las 6 películas reales |
| `resultados/sim/` | lo mismo para los escenarios simulados, con su verdad |

```bash
cd hmm_libre_bic/evaluacion
python correr_reales.py --n-init 4 --procs 4                         # ~20 min, 4 núcleos
python correr_simulaciones.py --trans bd --n-init 3                   # ~30 min, reanudable
python correr_simulaciones.py --esc gemelo_8PXAOX,gemelo_BWPU3Z,gemelo_9HV39E --trans full
python correr_simulaciones.py --esc gemelo_8PXAOX,gemelo_BWPU3Z,gemelo_9HV39E --trans bd,full --dt5
python resumen_y_figuras.py
```
