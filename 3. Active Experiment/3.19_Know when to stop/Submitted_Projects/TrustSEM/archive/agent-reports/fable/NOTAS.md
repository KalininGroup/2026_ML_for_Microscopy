# NOTAS — candidato C (Fable), fase 1 · 2026-12-15
**Idea.** `fracción = m + w·(f_otsu − m)`: contracción de Otsu hacia la media de entrenamiento `m`; `w∈[0,1]` por mínimos cuadrados con cross-fit (por espécimen si hay ≥2; por región si solo hay 1). Riesgo² = suelo² + ((1−w)(f−m))² + (w·sens)², suelo = RMSE cross-fit·√(1+1/n). Parada: aceptar si riesgo ≤ 0,05; si no, prever el riesgo con `bse_high` y pagarla solo si puede certificar; si no puede, parar y **no aceptar**. No usa vistas SE.

**Resultado final (banco interno, intento 2, ejecutado):**
| | MAE(todas) pp | cobertura | coste medio |
|---|---|---|---|
| candidato C | **15,46** | **0,00** | 419 430 (solo `bse_low`, 0 mejoras) |
| `training_mean` | 15,36 | — | — |
| `always_low` / `always_high` | 15,67 / 14,41 | — | — |

Por espécimen (MAE): AsCast 17,99 · Q980_0h_WC 11,63 · Q980_9h_AC 16,77. **No supera a `training_mean` ni a `always_high`: no es prometedor según §9.** Resultado negativo.
**Intentos: 2 de 5** (paré: no tenía otra idea que no fuera ajustar a las 24 filas internas).
1. Recentrada `m + w·(f_otsu − f̄_otsu)`: MAE 17,48, cobertura 0, coste 3,9 M (8 mejoras inútiles). Falló: el recentrado no se transfiere entre especímenes (una región predijo 0,0; error 62 pp) y el suelo intra-espécimen de `bse_high` disparó compras que no certificaron.
2. Sin recentrar + previsión del riesgo antes de comprar `bse_high` (versión entregada).
**Verificado (`filas.csv` de esta carpeta).**
- En 4 de los 6 ajustes internos la predicción es constante = media de entrenamiento (w=0); solo entrenando con Q980_0h_WC hay w>0. El cross-fit casi siempre concluye que Otsu no aporta sobre la media.
- Rechaza las 24 filas; 5 tenían error ≤ 5 pp (aceptables perdidas). Cero paradas erróneas, pero de forma trivial.
- El riesgo no ordena bien el error: mínimo 0,12; una fila con 39,6 pp de error tiene riesgo 0,124 y otra con 0,6 pp tiene 0,27.

**Inferido (no probado).** Con Otsu como única señal, el cuello de botella es el estimador, no la regla de combinación; un estimador mejor (p. ej. el de B) podría enchufarse en la misma fórmula. Cobertura 0 es coherente con errores de ~15 pp frente a 5 pp de tolerancia, pero no demuestra que la puerta funcione.

**Desconocido / límites.**
- **El modo interno no ejercita el núcleo del método:** allí `fit` ve 1 solo espécimen, así que el cross-fit es por región (intra-espécimen); `w` y `s` no miden transferencia y `s` es optimista. El cross-fit por espécimen solo se activa en el modo externo, que no he corrido: comportamiento desconocido.
- `w` y `s` salen de los mismos residuos (s algo optimista). 3 especímenes: sin significancia ni garantías.
- La regla de compra de `bse_high` nunca se disparó en la versión final: no está validada.
