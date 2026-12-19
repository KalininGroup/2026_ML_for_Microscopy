# NOTAS — mimo_c_rasgos (familia: rasgos/normalización robustos al cambio de espécimen)
Objetivo (PREREGISTRO-MIMO): MAE interno ≤ 12,5 pp y mejor que B bse_low (13,96) en ≥2/3 especímenes.
Base: B = bosque sobre rasgos multiescala con rango intra-imagen (candidatos/claude_code_r2.py).
No repito lo refutado: umbrales/Otsu, señales de riesgo, gates (estabilidad, desacuerdo, ambigüedad),
más datos de otras condiciones, mezcla con la media, SE+BSE como rasgos, corrección EM de prevalencia.
Nota de diseño: `_rango01` por canal ya invaría ante transformaciones monótonas de intensidad; por eso
la variación interesante entre especímenes es morfológica (tamaño/forma/escala), no de intensidad.

## Intento 1 — MORF=1, AUG=0
- Hipótesis: los canales morfológicos (top-hat multiscale, min-max local, DoG, blob scale-normalizado,
  contraste local) captan la forma del carburo en vez de la textura/intensidad del espécimen; añadirlos
  a los canales de B baja MAE(todas) por debajo de 13,96.
- Refutación: MAE(todas) ≥ 14,00 (igual o peor que B) o peor que B en ≥2 de 3 especímenes.
