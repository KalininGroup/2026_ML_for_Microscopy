# NOTAS — Candidato B (MiMo, "clasificador de píxeles")

## Idea
Random forest sobre rasgos multiescala de `bse_low` (gaussianas σ=1..8, gradiente, Hessiano,
residuo, varianza y rango local) con píxeles de las regiones de entrenamiento; fracción =
media de la predicción binaria del bosque balanceado; riesgo = ambigüedad media `4p(1-p)`;
`accept=True` siempre (cobertura 1, sin filtrar por riesgo).

## Qué probé de verdad (5 intentos, banco interno, `harness.py --interno`)
1. Rasgos crudos + media blanda de P: **17.80 pp** (peor que todo). Sesgo: la fracción predicha
   quedaba anclada al prior del espécimen de entrenamiento (p. ej. AsCast predicho 0.04–0.46
   con verdad 0.33–0.62).
2. Corrección de cambio de prior (EM de Saerens) sobre esa media: **22.44 pp** — peor; el
   supuesto de solo cambio de prior no se cumple (hay deriva de apariencia).
3. Rasgos por rango intra-imagen (CDF 256 bins) + varianza/rango local + media blanda:
   **15.53 pp**. La normalización por rango reduce mucho la deriva entre especímenes.
4. Otsu sobre el mapa P del bosque (libre de prior): **14.40 pp** — empate técnico con `always_high`.
5. Bosque `class_weight="balanced"` + media de predicción binaria (frontera 0.5 = ML, sin prior):
   **13.96 pp** ← **este archivo**.

## Resultado interno (intento 5) vs controles
MAE(todas) **13.96 pp** | cobertura **1.00** | coste medio 419430 (= `always_low`, solo `bse_low`).
Controles: `training_mean` 15.36 | `always_low` 15.67 | `always_high` 14.41 | `random_upgrade` 15.67.
Por espécimen: AsCast 15.95 · Q980_0h_WC 10.53 · Q980_9h_AC 15.41. Detalle en `filas.csv`/`resumen.json`.

## Qué falló / límites
- **El riesgo no detecta el fallo por deriva de distribución** (verificado: filas de AsCast con
  error >40 pp y riesgo ~0.22). No usar `risk` como puerta sin más.
- Q980_9h empeora con el balanceo (15.41 vs 15.27 del intento 4); el agregado mejora.
- Con 1 espécimen de entrenamiento (protocolo interno) la definición de "carburo" del bosque es
  específica del espécimen; el error entre especímenes domina.

## Supuestos y honestidad
- **Verificado:** cifras anteriores (ejecutadas con el banco); anclaje al prior (filas de los
  intentos 1–4); inutilidad del riesgo bajo deriva (filas intento 4).
- **Inferido:** que la mejora viene de la frontera libre de prior + rasgos por rango (cambios
  combinados por intento, sin ablationar); que `always_high` y este candidato están empatados
  dentro del ruido con 3 especímenes.
- **Desconocido:** comportamiento en el banco externo; si más píxeles/árboles ayudan; si el
  riesgo puede calibrarse con más especímenes. Sin significancia estadística (n=3 especímenes;
  vistas correlacionadas).
