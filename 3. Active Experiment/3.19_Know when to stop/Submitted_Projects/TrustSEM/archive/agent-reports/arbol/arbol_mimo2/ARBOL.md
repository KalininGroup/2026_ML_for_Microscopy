# Árbol de mimo2 (rama A: medir mejor)

## Nodo A-a (nodo_01)
- **Padre:** A2 (`trabajo-3.19/candidatos/claude_code_r2.py` con EXTRA=0, SHRINK=1, vista bse_low): MAE interno 13,96.
- **Cambio (UNO):** la fracción ya no es solo `media(p > 0,5)` del bosque; es la mezcla 50/50 de esa
  fracción con la **masa del modo oscuro del histograma** de la imagen observada (umbral de Otsu sobre
  la imagen normalizada 1/99, lado oscuro = carburo). Nada más cambia.
- **Por qué tiene sentido físico:** la fracción de área de una mezcla de dos fases se lee en la masa del
  histograma: si los carburos son la fase oscura, la proporción de píxeles bajo el valle del histograma es
  la fracción de área, y no cambia si se desplaza el nivel de gris (la normalización 1/99 lo hace invariante
  a ganancia/brillo). El bosque aporta la discriminación espacial (textura), pero estándose casi constante
  dentro de cada muestra de prueba (dispersión 0,2) porque el corte 0,5 traslada el nivel aprendido de la
  muestra de entrenamiento. Son dos vías físicas independientes hacia el mismo número: mezclarlas debería
  mover la predicción con la CANTIDAD de carburo de cada imagen y no con su brillo.
- **Qué lo refutaría:** que el MAE interno no baje ≥ 1 pp frente al padre (no llegar a ≤ 12,96), o que
  alguna muestra empeore > 2 pp. También refuta la hipótesis si en `filas.csv` la masa de Otsu no sigue la
  cantidad real por región (correlación ~0 o negativa), o si la mezcla solo acerca todo a la media.
