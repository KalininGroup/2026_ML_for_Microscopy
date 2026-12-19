# F — bosque B + contracción (GPT, ronda 2)
Depende de `../mimo/candidato_mimo.py`. Fracción = w·B + (1−w)·media de entrenamiento.
Con ≥2 especímenes, deja uno fuera cada vez, recalcula bosque y media sin él y elige
w en {0, 0.25, 0.5, 0.75, 1} por MAE promedio por espécimen. Reajusta con todo el entrenamiento.
Con uno solo, w=0,5 prefijado. Riesgo = ambigüedad del bosque, no error calibrado; acepta todo.

## Verificado: 3 ejecuciones exactas, solo `--interno`
MAE en pp (todas = aceptadas; cobertura 1,00). Una sola vista por ejecución.

| Intento | Global | AsCast | Q980_0h_WC | Q980_9h_AC | Coste medio |
|---|---:|---:|---:|---:|---:|
| 1. Media (control con adquisición baja) | 15,36 | 17,91 | 11,63 | 16,53 | 419430 |
| 2. F bse_high (entregado) | 14,28 | 17,58 | 10,44 | 14,82 | 10485760 |
| 3. F bse_low | 14,66 | 16,93 | 11,08 | 15,97 | 419430 |

Controles: training_mean 15,36; always_high 14,41; always_low 15,67. Ambas F mejoran la media
en los tres especímenes. Se eligió alta por menor MAE interno; ambas superan 5 pp de error el 79% de las veces.

**Inferido:** ahorrar 0,38 pp frente a F baja difícilmente justifica 25× el coste. Baja pierde ante always_high.
**Desconocido:** el banco interno solo ejercita w=0,5; ni la rama de cross-fit ni el rendimiento externo se probaron.
Tres especímenes y regiones repetidas entre pliegues; elegir vista con estos resultados puede sesgar la comparación.
