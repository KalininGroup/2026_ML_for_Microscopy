# Comparación interna de candidatos

| candidato | MAE(todas) pp | cobertura | MAE(aceptadas) pp | paradas erróneas/todas | coste medio |
| --- | --- | --- | --- | --- | --- |
| claude_code | 12.79 | 0.17 | 18.32 | 0.12 | 10031377 |
| mimo_r2 | 13.88 | 1.00 | 13.88 | 0.83 | 419430 |
| mimo | 13.96 | 1.00 | 13.96 | 0.88 | 419430 |
| gpt_r2 | 14.28 | 1.00 | 14.28 | 0.79 | 10485760 |
| gpt | 14.38 | 0.08 | 51.05 | 0.08 | 10424593 |
| deepseek_r2 | 15.29 | 1.00 | 15.29 | 0.83 | 10485760 |
| fable | 15.46 | 0.00 | — | 0.00 | 419430 |
| nvidia | 15.69 | 1.00 | 15.69 | 0.79 | 1795686 |

Controles (MAE pp, interno): training_mean=15.36 · always_low=15.67 · always_high=14.41 · random_upgrade_media=14.41 · random_upgrade_sd=0.00
