# NOTAS — mimo_c_auto (familia ADAPTACION sin etiquetas)
Idea: el bosque B transfiere mal entre especímenes (IoU cruzado 0,59 vs intra 0,69). Adaptar el
borde a la imagen de test con pseudo-etiquetas de sus píxeles seguros (p>=0,95 / p<=0,05) debe
reducir ese error. Sin fuga: fit() solo lee entrenamiento; decidir() solo pide `bse_low`.

## Intento 1 (pre-registrado ANTES de ejecutar) — MODO=mix, T=0,95/0,05, duro
- Hipótesis: reentrenar el bosque con pseudo-etiquetas seguras del test + píxeles fuente (1:1,
  hasta 12k por clase) re-decide los ambiguos de cada imagen y baja MAE(todas) por debajo de
  ~14,0 (bosque B bse_low, lección 3).
- La refuta: MAE(todas) >= 14,0, o empeorar respecto de la media (15,36) en >= 2 especímenes.
- No toca lo ya refutado: no es corrección de prevalencia EM (17,46), ni puertas de riesgo, ni
  mezcla con la media, ni datos extra de otras condiciones, ni SE.

### Resultado intento 1 (VERIFICADO): MAE(todas)=14.30 pp — hipótesis REFUTADA (no baja de 14,0).
Por espécimen: AsCast 16.78 · Q980_0h_WC 10.68 · Q980_9h_AC 15.44. Controles: media 15.36, siempre_alta 14.41.
filas.csv (24 = 12 regiones x 2 pliegues): el sesgo domina por imagen (AsCast_Detail_Nital verdad 0.62 vs
pred 0.22 en pliegue 1) y las predicciones oscilan mucho entre pliegues (mismo ROI, 0.22 -> 0.35).

## Intento 2 (pre-registrado ANTES de ejecutar) — MODO=solo_pseudo, T=0,95/0,05, duro
- Hipótesis: entrenar SOLO con los píxeles seguros del propio test define el borde por la geometría
  intra-imagen (IoU intra 0,69 / 7,2 pp) en vez de la transferencia cruzada (0,59 / 14,0 pp): el
  infracónteo de AsCast debe encoger y MAE(todas) < 13,0.
- La refuta: MAE(todas) >= 14.30 (igual o peor que mix), o AsCast sigue >= 15 pp.

### Resultado intento 2 (VERIFICADO): MAE(todas)=14.74 pp — hipótesis REFUTADA.
AsCast 14.00 (mejora 2,8 pp sobre mix) pero Q980_9h_AC 19.10 (empeora 3,7) y Q980_0h 11.11. El efecto
mecánico observado en filas.csv: solo_pseudo sube las fracciones ~+0,02..0,05 vs mix (todas las
regiones). Eso casa con `class_weight="balanced"` en el bosque adaptado: aplana la proporción real de
las pseudo-clases y empuja el borde hacia "más positivos".

## Intento 3 (pre-registrado ANTES de ejecutar) — MODO=solo_pseudo, bosque adaptado SIN class_weight
- Hipótesis: con pesos empíricos (class_weight=None) el borde adaptado respeta la composición real de
  los píxeles seguros, se elimina el sesgo al alza y se conserva la mejora de AsCast sin dañar Q980:
  MAE(todas) < 14,0 (por debajo de B ~14,0).
- La refuta: MAE(todas) >= 14.30, o el sesgo al alza persiste (AsCast mejora pero Q980_9h >= 16 pp).
- DIAG: cada ejecución imprime la fracción SIN adaptación (base) de las 24 regiones → atribución
  base vs adaptado sin gastar ejecuciones extra.

### Resultado intento 3 (VERIFICADO): MAE(todas)=14.75 pp — hipótesis REFUTADA (casi idéntico al 2).
AsCast 14.54 · Q980_0h 11.10 · Q980_9h 18.62. Los pesos empíricos no corrigen el sesgo al alza: la
inflación es estructural de entrenar solo con píxeles extremos (los ambiguos se decantan al alza).
DIAG por stdout no llega: el banco captura stdout del candidato.

## Intento 4 (pre-registrado ANTES de ejecutar) — MODO=mix, balanced, ESTIMADOR=mixto + DIAG por stderr
- Hipótesis: mixto (duros en seguros, suave p1 en ambiguos) elimina el ruido de umbralizar en los
  ambiguos y baja mix por debajo de 14,30 (intento 1). DIAG por stderr da la fracción base de las 24
  regiones → atribución exacta base vs adaptado.
- La refuta: MAE(todas) >= 14,30, o el DIAG tampoco llega.

### Resultado intento 4 (VERIFICADO): MAE(todas)=14.54 pp — hipótesis REFUTADA.
AsCast 16.65 · Q980_0h 11.45 · Q980_9h 15.51. mixto no baja de 14,30. El DIAG por stderr tampoco
llega: el banco captura stdout y stderr del candidato (o los descarta).

## Intento 5 (pre-registrado ANTES de ejecutar) — ADAPTAR=False (misma base que intento 1, sin adaptación)
- Hipótesis: la fracción base (bosque B sobre 200k píxeles) da MAE ≈ 14,0 (lección 3: 14,00 ± 0,07);
  si es así, la adaptación resta 0,3–0,75 pp (14,30 / 14,74 / 14,75 / 14,54). Si la base fuera >= 14,3,
  la adaptación en mix AYUDARÍA y cambiaría la conclusión.
- La refuta: MAE(base) < 14,30 (entonces mix mejoraría la base y la familia no estaría refutada del todo).

### Resultado intento 5 (VERIFICADO): MAE(base)=13.93 pp — REFUTADA la hipótesis de que la base ≈ 14,0.
AsCast 16.01 · Q980_0h 10.53 · Q980_9h 15.26. La base es MEJOR que toda variante adaptada.

## Resumen final (5/5 ejecuciones del banco usadas)
- Idea: adaptar el borde del bosque de píxeles con pseudo-etiquetas de los píxeles seguros del test.
- Comando: `PYTHONDONTWRITEBYTECODE=1 .venvs/sem319/bin/python trabajo-3.19/harness.py borradores/mimo_c_auto/candidato.py --interno --salida borradores/mimo_c_auto`
- Resultados propios (MAE pp, todas las regiones): base 13,93 · mix 14,30 · mix+mixto 14,54 ·
  solo_pseudo 14,74 · solo_pseudo sin class_weight 14,75. Controles: media 15,36 · siempre_alta 14,41.
- Ejecuciones del banco: 5 exactas (intentos.log). El `resumen.json` de la carpeta es del intento 5
  (base); el candidato entregado lleva ADAPTAR=True (mix, duro) = 14,30; ADAPTAR=False = 13,93.
- Lección (VERIFICADO): los píxeles seguros no aportan etiqueta nueva sobre los ambiguos; re-encuadrar
  el borde con extremos del propio test solo desplaza fracciones al alza (+0,02..0,05) y no cierra la
  brecha intra/cruzado (IoU 0,69 vs 0,59). No gana ni a la base ni a B (13,96).
- Fallo (VERIFICADO): las 4 variantes adaptadas empeoran la base en +0,37 a +0,82 pp; el error lo
  domina AsCast (16,0 pp: la fracción real varía 0,33–0,62 entre regiones del mismo espécimen).
- Inferido: el sesgo al alza de los ambiguos es estructural de entrenar con extremos (no de
  class_weight: quitarlo no cambió, 14,74→14,75).
- Desconocido: si otra familia (p. ej. selección/ponderación de rasgos de entrenamiento por
  similitud con el test, sin pseudo-etiquetas) cerraría esa brecha; y si bse_high compensa su coste
  (lección 5: exploratorio, Spearman +0,30).
- Sin fugas: fit() solo lee `entrenamiento`; decidir() solo pidió `bse_low` (coste 419430 = 1 vista).
