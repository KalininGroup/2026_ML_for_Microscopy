# El reto 3.19 en resumen
Resumen propio. La fuente es el [starter oficial](https://github.com/DL4EM/michack3-reliable-sem) (`docs/challenge.md`, `docs/evaluation.md`).

- **Entrada:** una imagen BSE barata por región. Se puede pedir BSE cara, SE barata o SE cara.
- **Salida:** fracción en [0,1], confianza/riesgo y decisión (aceptar, pedir otra vista, abstenerse), con las vistas pedidas y su coste.
- **Éxito:** un compromiso error–coste–cobertura útil frente a: media de entrenamiento, siempre barata, siempre cara y mejoras al azar con el mismo presupuesto. No hay una puntuación única.
- **Reportar:** error en pp, IoU de segmentación, cobertura aceptada, paradas erróneas, resultados por espécimen y varias semillas al azar.
- **Protocolo:** dejar un espécimen entero fuera; nunca ajustar con sus etiquetas.
- **Entregable:** método ejecutable, gráfico error–coste–cobertura y explicación corta, con ejemplos de vistas útiles y de errores confiados.
- **Límites:** 3 especímenes, etiquetas aproximadas, el coste es un sustituto (tiempo por píxel × píxeles).
