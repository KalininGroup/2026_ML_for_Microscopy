# v5 — la ley de difusión corregida

**Esta es la entrega final.** Los resultados están en [`resultados/`](resultados/).

## Por qué existe esta versión

Todo el reto se apoya en que una partícula con `k` enlaces difunde como `D_anchor / k`. La v2 la
daba por buena y le sumaba un término constante `off`:

```
var(k) = 2 · D_anchor · dt · s · e / k  +  off
```

Al medir esa ley directamente — MSD sobre tramos en los que el número **verdadero** de enlaces no
cambia, en las tres películas de `examples_bonds`, ajustando frente al desfase de 1 a 4 fotogramas
para separar la difusión del término constante — resulta que **no se cumple**. Si fuese exacta,
`k · D(k)` sería constante, y sube entre un 14 % y un 23 % de `k = 1` a `k = 6`:

| `k · D(k)` | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 |
|---|---|---|---|---|---|---|
| 8PXAOX | 0,450 | 0,510 | 0,536 | 0,544 | 0,537 | 0,552 |
| 9HV39E | 0,550 | 0,612 | 0,633 | 0,643 | 0,655 | 0,627 |
| BWPU3Z | 0,399 | 0,436 | 0,453 | 0,457 | 0,466 | 0,467 |

El efecto aguanta si se exige que los tramos de `k` constante duren 5, 10 o 20 fotogramas, así que
no es un sesgo de selección. La desviación está sobre todo en `k = 1`: con un solo enlace la
partícula difunde **más despacio** de lo que predice la ley.

Una fricción constante en serie describe bien los datos:

```
1 / D(k) = k / D_anchor + c        ->   var(k) = 2 · dt · s · e / (k / D_anchor + c)
```

Ajusta esos puntos con un desvío máximo del 0,4 al 3,0 %. Son **los mismos cinco parámetros** que
la v2 (`c` ocupa el lugar de `off`), así que el paso E, el paso M y SQUAREM no cambian, y las
verosimilitudes de las dos versiones se pueden comparar directamente.

## Lo que gana

**Verosimilitud: gana en 6 de 6 películas de ejemplo**, con una mediana de +30,3. Mismo número de
parámetros, así que no es flexibilidad añadida.

**`D_anchor` sin calibrar**, contra la verdad de `examples_kinetics`:

| | verdad | v2 | v5 |
|---|---|---|---|
| SAUJ7P | 0,668 | 0,531 (×1,26) | **0,665 (×1,00)** |
| FZKVZK | 0,608 | 0,520 (×1,17) | **0,630 (×0,96)** |
| X6BIQ3 | 0,401 | 0,326 (×1,23) | **0,401 (×1,00)** |

El factor de calibración de `D_anchor` pasa de **1,22 a 0,99**: deja de hacer falta. Eso confirma
que ese factor no corregía un sesgo del estimador, como sostenía la v2, sino esta ley equivocada.

## La segunda consecuencia: la calibración sobra

La v2 corregía sus estimaciones con tres factores sacados de las películas de ejemplo. Con la ley
nueva **esos factores dejan de hacer falta**, y aplicarlos hace daño.

Los factores de la v5 son 1,05 / 1,07 / 0,99, y con tres películas **ninguno es distinguible de 1**
(t = 1,3 / 1,7 y −0,9). Con la v2 el sesgo era real y grande — 1,25 / 1,15 / 1,15 — y corregirlo
compensaba; al arreglar la ley el sesgo desaparece, y lo único que queda por corregir es ruido de
estimación. Medido sobre los ejemplos:

| | calibrando (dejando una fuera) | **sin calibrar** |
|---|---|---|
| `kon` | 0,0337 | **0,0223** |
| `koff + kdig` | 0,0309 | **0,0278** |
| `D_anchor` | 0,0110 | **0,0059** |

Así que **la entrega no calibra nada**. Eso tiene una ventaja de método que va más allá del número:
si no se usan las películas de ejemplo para ajustar ningún factor, medir el error en ellas es
honesto y no hace falta dejar ninguna fuera. Y es lo conservador: calibrábamos con 3 películas de
3 condiciones para aplicarlo a 150 de 15, cuando el residuo parece variar entre condiciones.

## La entrega completa

| | v2 (calibrada) | **v5 (sin calibrar)** |
|---|---|---|
| Enlaces, exacto | 0,5504 | **0,5577** |
| Enlaces, error absoluto medio | 0,4874 | **0,4747** |
| `kon`, \|log10\| | 0,0237 | **0,0221** |
| `koff`, \|log10\| | 0,1023 | **0,0873** |
| `kdig`, \|log10\| | **0,0267** | 0,0297 |
| `D_anchor`, \|log10\| | 0,0182 | **0,0059** |
| media de las cuatro tasas | 0,0427 | **0,0363** |

Mejora en tres de las cuatro tasas y en los enlaces; la media de las tasas baja un **15 %**.
`kdig` empeora, y es el precio de no calibrar.

Conviene decir cómo se tomó esta decisión: **primero** se vio que los factores eran ≈ 1 y que no
eran distinguibles de 1, y **después** se comprobó que quitarlos mejoraba. El argumento de fondo no
depende de ese resultado — un estimador sin sesgo detectable no necesita corrección — pero la
elección se hizo mirando estas mismas tres películas, y eso hay que tenerlo en cuenta al leer los
números.

## Qué hay aquí

| archivo | qué es |
|---|---|
| `hmm_v5.py` | la emisión nueva; reutiliza todo lo demás de `v2_hmm/hmm_v2.py` |
| `correr_v5.py` | lanza las 156 películas, una por proceso |
| `probar_emision.py` | ajusta las 6 de ejemplo con las dos leyes y las compara |
| `resultados/params_data.csv`, `params_test.csv` | las cuatro constantes y `n_binders` |
| `../results_data/v5_hmm/bonds_data.zip`, `bonds_test.zip` | enlaces en cada posición, 75 + 75 películas |
| `resultados/estimaciones_crudas_v5.csv` | el ajuste sin calibrar de las 156, para auditar |
| `resultados/comparacion_emision.csv` | la comparación de las dos leyes en las 6 de ejemplo |
| `resultados/resumen_v5.json` | puntuación y recuentos de la entrega |

Convergen 155 de las 156 películas (`3MPV1F`, de test, agota las vueltas; da resultado igual).

## Reproducir

```bash
python3 -I v5_hmm/probar_emision.py                # compara las dos leyes en las 6 de ejemplo
python3 -I v5_hmm/correr_v5.py                     # las 156 peliculas con la ley nueva
python3 -I v2_hmm/armar_v2.py --v2 salidas/v5_completo --entrega submission_v5 \
        --sin-calibrar --calibrar-fino
```

El armado es el mismo de la v2, con `--sin-calibrar` para no aplicar factores; puntúa con el
`score.py` de los organizadores. La medida directa de la ley está en
[`summary/scripts/check_diffusion_law.py`](../summary/scripts/check_diffusion_law.py).

El fallo en la ley de difusión lo encontró una revisión interna del equipo (issue #5).
