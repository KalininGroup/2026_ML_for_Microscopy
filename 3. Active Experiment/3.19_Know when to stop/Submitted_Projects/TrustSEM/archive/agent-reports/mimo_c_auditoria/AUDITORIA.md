# AUDITORÍA de fugas y errores — reto 3.19 (mimo_c_auditoria)

Alcance (línea por línea): `trabajo-3.19/harness.py`, `datos_extra.py`, `diagnostico_iou.py`, `candidatos/claude_code_r2.py`, `candidatos/claude_code_se_bse.py`, `candidatos/claude_code_e2.py`, `equipo/tarea2-evaluacion/grafico.py`. Cifras contrastadas con `trabajo-3.19/resultados/` (resumen.json, filas.csv, iou_*.csv, intentos.log, comparacion_interna.md), `equipo/tarea2-evaluacion/resultados/` y `LECCIONES.md`.
Ruta: **no existe** `trabajo-3.19/equipo/tarea2-evaluacion/grafico.py`; el auditado es `equipo/tarea2-evaluacion/grafico.py` (copia idéntica en `publico/.../grafico.py`, misma línea 47).
Leyenda: **[V]** verificado con ejecución/lectura de datos · **[I]** inferido · **[D]** desconocido.
No he usado el banco (0 ejecuciones). Agregados del CSV de IoU calculados a mano.

## Fugas del espécimen retenido
1. **GRAVE — `datos_extra.py:63-67` + `datos_extra.py:41-42` [V]: la guarda anti-fugas no se sostiene.** `DatosExtra(permítedos)` confía en quien lo construye: un candidato puede hacer `DatosExtra({los 3 especímenes})` y `cargar()` le devolvería imágenes **y máscaras (etiquetas)** del retenido. Además `_Lector.read` sirve *cualquier* ruta del ZIP/carpeta sin filtrar (`extra._z.read("Masks/…")`). `harness.py:24-33` inserta `trabajo-3.19/` en `sys.path`, así que `import datos_extra` está a mano del candidato. **Los 3 candidatos auditados NO lo explotan** (solo usan `ent.image/ent.label/ent.extra` — verificado en r2:66,70-77; se_bse:25-27,35; e2:18,30-33).
2. **MEDIO — `diagnostico_iou.py:2,30,62-64` [V]: el régimen `intra` entrena con el espécimen que evalúa** (deja 1 región fuera, no 1 espécimen). Es coherente con lo preregistrado (`PREREGISTRO-SE-BSE.md` A) y el `cruzado` sí equivale al interno del banco (entrena 1 espécimen, evalúa los otros 2), pero la frase "Solo entrenamiento/interno" y las cifras "intra 0,69 / 7,2 pp" pueden leerse como techo alcanzable del banco, que **no lo son** (el banco nunca entrena con el espécimen que valida; su MAE es 13,96–14,00).
3. **MENOR — `harness.py:113` [I]:** `ThresholdModel.fit(entrenamiento, ds.image, ds.label)` recibe acceso completo al dataset; que no toque el retenido depende de `core.py` (no leído).
4. **MENOR — `harness.py:87-88` [V]:** `region_anonima` conserva `crop_yxhw` y `views`; permite huella digital de la región para un candidato que conozca el dataset (sin datos en `decidir` no basta para fugar).
5. **Limpio [V]:** `harness.py:103` calcula `verdad` después de `decidir`; `VistaEntrenamiento._revisar` bloquea rois no entrenadas; `diagnostico_iou.py:18` fija `EXTRA=0` antes de importar r2.

## Errores de cálculo de coste
6. **MEDIO — `equipo/tarea2-evaluacion/grafico.py:47` [V]:** `(c_a - c_b)[:k].sum()` suma los *primeros* k del array ordenado por roi, no los `sel` aleatorios (ni `k·media`). El comentario "(todas las regiones cuestan igual por vista)" es **falso**: `B_vista_baja.csv` cuesta 314572.8 (Nital) y 524288.0 (Vilella) por región; `mimo_interno/filas.csv` tiene 0 filas con 419430.4 (el "coste medio 419430" es la media de esa mezcla). El array `c` (línea 46) se calcula y no se usa. Efecto: eje X de la curva aleatoria desplazado.
7. **MEDIO — semánticas de coste incompatibles [V/I]:** grafico.py modela la mejora como *sustitución* (baja→alta, `c[sel]=c_a[sel]`, lín.46), pero R3 pide **las dos vistas** (coste por espécimen 10905190.4 = 419430.4+10485760, suma exacta [I] desde `claude_code_r3/resumen.json`). "Al mismo coste" en `CONTEXTO.md:20` mezcla ambos modelos (diferencia chica: +25× vs +26× por mejora).
8. **MENOR — `CONTEXTO.md:2` [V]:** "alta ≈25× baja" es solo la media; por región es 20× (Vilella) o 33× (Nital).
9. **MENOR — `CONTEXTO.md:20` [V]:** "16× el coste" de R3 es 16,6× (6973030.4/419430.4).

## Promedios / baselines mal hechos
10. **MEDIO — control "aleatorio" no único y degenerado [V]:** `harness.py:121-127` elige k de las 4 regiones de cada pliegue; si k∈{0,n} el control degenera a siempre_baja/siempre_alta con sd=0. `comparacion_interna.md` publica "random_upgrade_media=14.41 · sd=0.00" (= siempre alta, caso k=n de `deepseek_r2_interno`/`r2_alta`) mientras `CONTEXTO.md:13` cita "aleatorio 14,43" (= 14.4289 de `claude_code_interno`/`gpt_interno`). Ambas cifras existen en `resultados/`, pero no son el mismo control y el md presenta la versión degenerada como "el" control.
11. **MEDIO — `grafico.py:42-47` [V]: su curva aleatoria NO es la del banco.** Elige k de 24 filas globales (cada región duplicada 2 veces) con el estimador B baja/alta; el banco elige k de 4 regiones por pliegue con el Otsu. Por eso el "azar al mismo coste" de la lección 6 es 13,51 (curva de grafico) y `random_upgrade_*` de R3 es 14,47±0,14 (resumen). No intercambiables.
12. **MENOR — `harness.py:145-147` [V]:** macro-media de `mae_aceptadas_pp` excluye especímenes sin aceptadas (media de medias con denominadores distintos). `harness.py:151` promedia también las `random_upgrade_sd` de los pliegues.

## Cifras vs resultados/
| Cifra | Fuente | Estado |
| --- | --- | --- |
| controles 15,36 / 15,67 / 14,41 | todos los `resumen.json` (15.359/15.668/14.406) | **[V] coincide** |
| "aleatorio 14,43" | `claude_code_interno`/`gpt_interno` (14.4289) | **[V]** existe, pero ≠ 14,41 del md (ver #10) |
| B bse_low 13,96 | `mimo_interno` 13.962; `r2_R2-1` idéntico | **[V] coincide** |
| bse_high 13,20 | `r2_alta` 13.198 | **[V] coincide** |
| 14,00 ± 0,07 | semillas 14.091/14.023/13.924 (media 14.01, sd 0.07) | **[V] coincide** |
| 14,53–15,01 (EXTRA empeora) | `r2_R2-3` 14.532, `r2_R2-2` 15.008 | **[V] coincide** |
| 14,66 (mezcla con media) | `intentos.log` 21:14:00 = **gpt_r2**; `LECCIONES.md:10` lo atribuye a GPT (F) B+media | **[V]** no es de r2; sin carpeta en `resultados/` |
| R3 13,44 | `claude_code_r3` 13.4355 | **[V] coincide** |
| SE+BSE 14,81 · EM 17,46 | `se_bse_interno` 14.8098 · `e2_interno` 17.4600 | **[V] coinciden** |
| IoU intra 0,69 (7,2) vs cruzado 0,59 (14,0) | recalculado de `iou_bse_low.csv` a mano: 0.686 / 7.22 / 0.586 / 13.97 | **[V] coincide** |
| filas de `comparacion_interna.md` | claude_code 12.79, mimo 13.96, gpt 14.38, fable 15.46, deepseek 15.29, nvidia 15.69 | **[V] coinciden** con sus `resumen.json` |
| mimo_r2 13.88 · gpt_r2 14.28 | solo `intentos.log` | **[D]** sin carpeta en `resultados/` (no verificables) |
| "13,51 ± 0,21" (`CONTEXTO.md:20`) | en ninguna parte de `resultados/`; `LECCIONES.md:43` da 13,**52** sin sd (k=12) | **[V] no está** en resultados; discrepancia 13,51 vs 13,52 |
| correlación 0,60 vs ~0,2 | solo `LECCIONES.md:43` (exploratorio, 1 mirada) | **[D]** sin respaldo en `resultados/` |
| "de 11,66 a <= 8,16" | solo `PREREGISTRO-SE-BSE.md:25` | **[D]** origen de 11,66 no hallado |
| IoU bse_high 0,731/0,617/5,5/13,2 | `PREREGISTRO-SE-BSE.md` | **[D]** no agregado a mano de `iou_bse_high.csv` |

## Límite de ejecuciones (preregistro)
13. **GRAVE — `intentos.log` [V]: 7 ejecuciones internas de `claude_code_r2.py`** (13,96 · 15,01 · 14,53 · 13,20 · 14,09 · 14,02 · 13,92) frente al **máximo 5** de `PREREGISTRO-MIMO.md` ("máx. 5 ejecuciones internas cada una") y de `CONTEXTO.md:11`. Conteo del log completo: 20 líneas — r2 ×7, deepseek_r2 ×5 (justo 5), gpt_r2 ×3, r3/se_bse/e2/mimo_r2/PLANTILLA ×1. Elegir la mejor de 7 (13,20 con vista cara a 25×) multiplica comparaciones; el preregistro exige declarar el total (20) y no se reintentó el externo (coherente: nadie llegó a ≤12,5).

## Candidatos: errores menores
14. **MENOR — `claude_code_se_bse.py:36` y `claude_code_e2.py:32` [V]:** `choice(..., size=100000)` sin la guarda `min()` que sí tiene `claude_code_r2.py:89-90`; falla si la imagen tiene <100k píxeles. `predict_proba(...)[:, 1]` asume 2 clases (r2 sí protege con `self.pos`, lín.91).
15. **MENOR — `claude_code_e2.py:30-39` [V]:** el EM de Saerens es coherente con la calibración a prior 50/50 (pesos lín.22); sin bug de cálculo detectado. El 17,46 refuta según su propio criterio.
16. **MENOR — `grafico.py:74` [V]:** "errores con confianza (riesgo bajo y error grande)" ordena solo por riesgo, sin filtrar error grande (etiqueta engañosa). `grafico.py:13-15` empareja filas por `roi#n` asumiendo el mismo orden en todos los CSV: frágil y silencioso si un CSV es de otro protocolo.

## Resumen
- **Fugas explotadas en candidatos: ninguna [V].** La fuga real es estructural: la guarda de `datos_extra.py` es permeable (#1).
- **Coste: 1 bug de fórmula con efecto real** (#6) y mezcla de semánticas sustitución/adición en la comparación de la lección 6 (#7).
- **Promedios: el control "aleatorio" está citado de dos formas incompatibles** (#10) y la curva de `grafico.py` usa otro protocolo que el banco (#11).
- **Cifras: todo lo citado de `resumen.json`/`iou_bse_low.csv` coincide**, salvo 13,51±0,21 (no persistido; LECCIONES dice 13,52), 11,66 y la correlación 0,60 (sin fuente en `resultados/`).
- **Preregistro: incumplido el máximo de 5 ejecuciones** en la familia r2 (#13).
