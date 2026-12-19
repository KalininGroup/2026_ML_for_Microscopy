# Comparadores (externo, 12 regiones)

| Método | error pp | coste medio | cobertura | dentro de 5 pp |
|---|---|---|---|---|
| B BSE barata (principal) | 11.82 | 419,430 | 1,00 | 3/12 |
| B BSE cara | 11.13 | 10,485,760 | 1,00 | 3/12 |
| No supervisado | 12.01 | 419,430 | 1,00 | 5/12 |
| starter: always_high | 14.41 | 10,905,190 | 1.00 | ver roi_results del starter |
| starter: always_low | 15.67 | 419,430 | 1.00 | ver roi_results del starter |
| starter: quality_gate | 15.09 | 5,662,310 | 1.00 | ver roi_results del starter |
| starter: quality_gate_abstain | 35.33 | 5,662,310 | 0.33 | ver roi_results del starter |
| starter: random_upgrade | 14.43 | 5,662,310 | 1.00 | ver roi_results del starter |
| starter: training_mean | 14.26 | 419,430 | 1.00 | ver roi_results del starter |

Constante (media de entrenamiento): 0/12 dentro de 5 pp.
Los controles 'siempre bajo/alto', azar y puerta del starter usan SU estimador (Otsu), no B.
El externo no es independiente (el desarrollo usó los 3 especímenes). n efectivo = 3.
