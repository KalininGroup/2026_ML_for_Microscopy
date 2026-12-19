# Qué se probó (banco interno, 24 filas; menor es mejor)
| Prueba | Resultado (pp) | Conclusión |
|---|---|---|
| Media de entrenamiento (control) | 15,36 | referencia |
| Otsu + riesgo | 14,38 | cobertura muy baja |
| Contracción hacia la media | 15,46 | no aporta |
| Riesgo con regresión ridge | 15,69 | no supera la media |
| Regresión desde el histograma | 15,29 (mejor variante) | no sirve |
| **B (random forest de píxeles), BSE barata** | **13,96** (±0,07 entre semillas) | principal |
| B, BSE cara | 13,20 | mejor, 25× el coste |
| B + datos extra (todos los microscopios / mismo microscopio) | 15,01 / 14,53 | empeora |
| Mezcla de vistas con puerta de estabilidad | 12,79 (cobertura 0,17, coste alto) | la puerta no supera al azar |
| Puerta por ambigüedad del bosque (preregistrada) | 13,44 vs azar 13,51 ± 0,21 | refutada |
| SE+BSE como rasgos (preregistrada) | 14,81 | refutada |
| Corrección de prevalencia EM (preregistrada) | 17,46 | refutada |
| No supervisado: GMM por imagen, B elige el grupo (MiMo) | 12,01 (semillas 12,02–12,22) | cumple el criterio por muy poco; secundario |
| Adaptación a la imagen con pseudo-etiquetas (MiMo) | 13,93 a 14,75 | no aporta |
| Regla de corte fijo aprendido (preregistrada) | 22,14 | refutada: el corte ideal depende del espécimen |
| Abstenerse por riesgo, BSE barata (50 % de cobertura) | 12,37 vs azar 13,96 | no sirve (p 0,23) |
| Abstenerse por riesgo, BSE cara (50 % de cobertura, 4 semillas) | 8,1–8,3 vs azar 13,1–13,5 | pasa, pero reconoce sobre todo la muestra fácil |
| Lo mismo, permutando el riesgo dentro de cada muestra | 8,16 vs 9,20 | no pasa (p 0,16–0,27): no detecta mediciones malas |

Detalle: [preregistro del riesgo](../../benchmark/PROTOCOL-RISK.md) (`python benchmark/diagnostic_risk.py`).

**Diagnóstico con máscaras (no alcanzable):** con el mejor corte por imagen, 4,1 pp (brillo) / 6,0 (B cruzado) / 2,5 (B mismo espécimen).

**IoU de B** — dentro del espécimen 0,69 (error 7,2 pp) vs cruzado 0,59 (14,0 pp); con BSE cara 0,73 (5,5) vs 0,62 (13,2).

**Advertencia:** el banco interno usa los 3 especímenes por turnos, así que la evaluación externa no será totalmente independiente. Se declarará.
Detalle: [`benchmark/`](../../benchmark/) y [preregistro](../../benchmark/PROTOCOL-SE-BSE.md).
