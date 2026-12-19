# v2 — escala de difusión por partícula y paso M exacto

La v2 **cambia el motor** (el HMM de la v0) y **conserva las dos decisiones de la v1**
(reparto de koff / kdig y N en test). No añade ningún método nuevo: son dos correcciones
al mismo modelo de nacimiento-muerte.

| | v0 / v1 | v2 |
|---|---|---|
| difusión | todas las partículas de una película comparten `D_anchor` | cada traza tiene su escala `e`, con `ln e ~ Normal(0, sigma_D)`, integrada sobre una rejilla de 9 valores; `sigma_D` se ajusta por película |
| paso M de las tasas | cuenta saltos netos por fotograma | maximiza `sum_s sum_ij X_s[i,j] · log expm(Q·dt·s)[i,j] + sum_k E[k] · log P(salir \| k)` |

Resultado en los ejemplos (`score.py`):

| | v0 / v1 | **v2** |
|---|---|---|
| bonds, acierto exacto | 0,4807 | **0,5504** |
| bonds, MAE | 0,5958 | **0,4874** |
| kon, error \|log10\| | 0,1406 | **0,0237** |
| D_anchor, error \|log10\| | 0,0460 | **0,0182** |
| koff + kdig (la suma), error \|log10\| | 0,095 | **0,029** |

Los errores de las constantes salen de **3 películas** (`examples_kinetics`), con calibración
dejando una fuera. Tómalos como orientación, no como medida fina.

---

## 1. Por qué hacía falta la escala

El enunciado dice que cada partícula sortea sus propias tasas alrededor de las de la película
(«about ±20%»). La v0 ignoraba esa dispersión: ajustaba un solo `D_anchor` por película y
cargaba toda la variación sobrante al ruido (`off`).

Añadir al HMM de la v0 una escala por traza con `sigma_D = 0,15`, sin reajustar nada más, ya subía
los bonds de los ejemplos de 0,4807 a 0,5234, y el resultado casi no cambia con `sigma_D` entre
0,1 y 0,3.

Lo que ajusta la v2 por película es `sigma_D`, no la escala de cada traza: esa se integra
(se marginaliza), así que no hay un parámetro nuevo por partícula. Los valores ajustados caen
entre 0,12 y 0,28, con mediana **0,166**, del orden del ±20 % que anuncia el enunciado.

## 2. Por qué hacía falta el paso M exacto

Las dos correcciones van juntas: **con el paso M de la v0, añadir la escala empeora**
(0,5234 → 0,506 al reajustar) y la verosimilitud baja.

La causa es que la v0 estimaba las tasas contando cambios netos de enlaces entre fotogramas
consecutivos. Eso pierde los saltos que se cancelan dentro de un paso (gana uno y pierde otro)
y los que se acumulan, y además trataba mal los huecos. De ahí venían dos problemas conocidos
de la v0: el **EM no monótono** y el **sesgo sistemático a la baja** de las tasas.

La v2 maximiza la verosimilitud exacta de la matriz `expm(Q·dt·s)`, con los huecos (`s > 1`)
incluidos tanto en las tasas como en la emisión. Efectos:

- la verosimilitud final es **mayor que la inicial en las 156 películas**. En 9 el historial
  muestra bajadas intermedias: el historial también anota los saltos de SQUAREM que se prueban y
  se descartan;
- el sesgo se encoge: los factores de calibración pasan de **1,584 / 1,407 / 1,201**
  (kon / suma / D) a **1,179 / 1,111 / 1,219**. Cuanto más cerca de 1, menos depende el
  resultado de la calibración, que es la parte más frágil (sale de 3 películas).

El EM se acelera con SQUAREM; si un salto baja la verosimilitud, se descarta y se hace un
paso normal.

## 3. Validación con datos simulados

`prueba_sintetica.py` simula el mismo modelo que ajusta el HMM, con verdad conocida. **No
prueba que el modelo sea fiel a los datos reales**, sino que el código es correcto en regímenes
donde no tenemos ejemplos (N = 18, dt = 0,2 s y dt = 5 s):

| caso | kon aj./verd. | suma aj./verd. | D aj./verd. | sigma_D aj./verd. | bonds exacto |
|---|---|---|---|---|---|
| N = 6, dt = 1 | 0,0117 / 0,0120 | 0,0138 / 0,0140 | 0,502 / 0,500 | 0,140 / 0,150 | 0,575 |
| N = 6, dt = 0,2 | 0,0127 / 0,0120 | 0,0147 / 0,0140 | 0,529 / 0,500 | 0,161 / 0,150 | 0,746 |
| N = 6, dt = 5 | 0,0112 / 0,0120 | 0,0132 / 0,0140 | 0,501 / 0,500 | 0,148 / 0,150 | 0,457 |
| N = 18, dt = 1 | 0,0049 / 0,0045 | 0,0125 / 0,0120 | 0,614 / 0,600 | 0,159 / 0,150 | 0,404 |

Los cuatro convergen y la verosimilitud sube en todos. El acierto en bonds baja con dt grande
(menos información por paso) y con N = 18 (más estados que separar), como cabe esperar.

## 4. Calibración a dt = 0,2 s

La v0 y la v1 **no calibraban las tasas** de las 10 películas con dt = 0,2 s, porque en la v0
el valor crudo de C10 (dt = 0,2) ya coincidía con el calibrado de C09 (dt = 1), que es la misma
condición. Con la v2 eso cambia: C09, C10 y C11 son idénticas salvo el intervalo entre
fotogramas, y ahora C09 y C10 dan casi el mismo kon **sin calibrar** (C11 sale un 23 % mayor):

| condición | dt | kon_c | koff+kdig | D_anchor | sigma_D |
|---|---|---|---|---|---|
| C09 | 1,0 | 0,01448 | 0,01697 | 0,403 | 0,163 |
| C10 | 0,2 | 0,01432 | 0,01471 | 0,363 | 0,146 |
| C11 | 5,0 | 0,01787 | 0,01316 | 0,410 | 0,172 |

Por eso la entrega usa `--calibrar-fino`: las tres se calibran igual. `off` sigue siendo el
parámetro peor entendido (crece mucho con dt = 5 s), pero no se entrega.

## 5. Lo que la v2 **no** arregla

1. **koff y kdig por separado.** El HMM solo ve la suma: los dos sueltan un enlace con la misma
   tasa por enlace. El reparto es el de la v1 (kdig = 0 en las condiciones sin digestión,
   64 % en el resto) y sigue siendo lo más débil de la entrega. En la prueba estricta, kdig
   cuesta 0,549.
2. **c(t)**, la caída de LPS disponible durante la película, no está modelada. Se nota: con 6 veces
   más partículas, los aterrizajes del último sexto de la película son el 62 % de los del primero
   (C13) y el 63 % (C02), frente a 84 % (C09) y 90 % (C06) con la concentración normal. Como el
   `kon` pedido es el del inicio (c = 1), el nuestro sale bajo donde c cae más.
3. **Bonds altos.** k = 5 y k = 6 producen trayectorias muy parecidas y se confunden.

### Qué `kon` se puntúa: el que incluye el LPS (confirmado)

La v2 separa con claridad las condiciones por concentración de LPS, cosa que la v0 no hacía:

| condición | `rel_lps_conc` | kon_c crudo (mediana) |
|---|---|---|
| C08 | 6 | 0,0734 |
| C09 | 1 | 0,0145 |
| C15 | 0,167 | 0,0026 |

Lo que mide el HMM es la tasa **efectiva**, que incluye la concentración, y así va en la entrega.
El enunciado lo apoya: `c` es la concentración relativa al inicio de **cada** película, y `kon` se
define «at the start of the movie (c = 1)», así que kon ya lleva dentro el nivel de LPS. Los 3
ejemplos con constantes tienen `rel_lps_conc = 1` y no permiten comprobarlo, por lo que se preguntó
a los autores de los datos. **Confirmado el 17 dic 2026:** el `kon` incluye la concentración de LPS;
es una frecuencia de unión, r_on = k_on · [LPS]. **No hay que dividir por `rel_lps_conc`**, y los
resultados entregados no cambian.

## 6. Archivos

| archivo | qué hace |
|---|---|
| `hmm_v2.py` | el HMM con escala por partícula y paso M exacto; una película |
| `correr_v2.py` | lanza las películas en paralelo, una por proceso; reanudable |
| `armar_v2.py` | puntúa los ejemplos y escribe `submission_v2/` |
| `prueba_sintetica.py` | comprobación con datos simulados de verdad conocida (§3) |
| `resultados/` | entrega y tablas (ver `resultados/README_es.md`) |

`hmm_v2.py` reutiliza de `../v0_hmm/hmm_pelicula.py` la lectura, la preparación de trazas y las
matrices; `armar_v2.py` reutiliza `../v1_hmm/armar_v1.py` y `../v0_hmm/armar_v0.py`.
**El ajuste nunca lee la columna `bonds`**; `armar_v2.py` solo la usa para puntuar los ejemplos.

## 7. Cómo correrlo

Requisitos: los de la v0 y la v1 (numpy, pandas, scipy, pyarrow, scikit-learn).
Hacen falta los ajustes de la v0 y la v1 en `../salidas/v0`, `../salidas/v1_N18` y
`../salidas/v1/clasificacion_test.csv`: la v2 arranca de ellos y hereda N y kdig = 0.

```bash
export P1_DATOS=/ruta/a/Phage_tracking_kinetics_hackaton/public
python3 -I v2_hmm/correr_v2.py              # las 156 peliculas -> ../salidas/v2
python3 -I v2_hmm/armar_v2.py --calibrar-fino   # puntua y escribe ../submission_v2/
python3 -I v2_hmm/prueba_sintetica.py /tmp/p1   # opcional, ~3 min
```

Las 156 películas tardaron **14 minutos en 76 núcleos**. El tiempo total lo marcan las películas más lentas: una de
N = 18 (827 s) y las de dt = 0,2 s (unos 700 s). Las 156 convergieron, sin fallos.

## 8. Qué revisar (lista para el equipo)

1. ~~La duda del `kon` y el LPS (§5).~~ Resuelta: el `kon` incluye el LPS y no se divide.
2. ¿Entregamos la v2 o la v1? La v2 gana en bonds, kon, D y la suma; el reparto de koff / kdig
   es idéntico en las dos.
3. La rejilla de escalas va de `ln e = −0,48` a `+0,48` con 9 puntos. Con `sigma_D ≈ 0,17` cubre
   ±2,8 desviaciones; si alguna película saliera con `sigma_D` cerca de 0,28, se queda corta.
4. `off` con dt = 5 s (§4).
5. Sigue abierto de la v0 y la v1: c(t) sin modelar, la apuesta «C04 y C12 → kdig = 0» y la
   fracción 64 % sacada de dos películas.
