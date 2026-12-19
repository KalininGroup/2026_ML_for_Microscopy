# Preregistro: 5 señales nuevas de "cuándo parar" (16 dic 2026, 20:15, escrito ANTES de calcular nada)

**Qué he visto antes de escribir esto:** ENCARGO, RETO, harness.py, senal.py, PREREGISTRO-DECISION, ARBOL y el código de B.
Miré 4 imágenes (recortes 512 px de las 4 vistas, sin máscaras) para entender la física. No he ejecutado el banco ni
ningún cálculo de señales; `resultados/` está vacío; no he visto errores por región ni fracciones verdaderas.

**Idea común.** B casi no mueve su fracción (dispersión 0,20): al ordenar cada rasgo por rango dentro de la foto, queda
"anclado" a la fracción de entrenamiento. Todo lo refutado mira solo la foto de prueba (o compara predicciones). Lo nuevo:
usar en el momento de decidir las regiones de ENTRENAMIENTO con su máscara como patrón (señales 1, 2 y 5), la física del
carburo (3) y el propio anclaje (4). La medida es siempre la de B sin cambios (bse_low, semilla 12345, EXTRA=0).

## Señales (riesgo: mayor = menos fiable). Todas ven UNA región de prueba a la vez.
1. **Testigo (patrón interno).** Para cada región de entrenamiento j, los rasgos crudos de j y de la foto de prueba se
   ordenan por rango JUNTOS (mismo histograma de 256 clases de B, 100 000 píxeles de cada una) y B mide la fracción del
   testigo j. Riesgo = media sobre j de |fracción medida del testigo − fracción real del testigo| (pp).
   Física: como añadir un patrón conocido a la muestra; si la foto es "del mismo tipo", el patrón se sigue leyendo bien.
2. **Validación inversa (ida y vuelta).** Un bosque R (60 árboles, prof. 12, hoja 30, sin pesos) se entrena SOLO con la foto
   de prueba (20 000 píxeles, rasgos de B sin rango) y las etiquetas que B le puso; R mide las regiones de entrenamiento.
   Riesgo = media sobre j de |fracción de R en j − fracción real de j| (pp). Si B etiquetó bien, lo aprendido debe volver.
3. **Lisura del carburo predicho.** El carburo eutéctico no se ataca: su interior debe ser más liso que la matriz atacada.
   Rugosidad = desviación local (gauss 4) de la foto normalizada y suavizada (gauss 1,5). Solo píxeles "de interior"
   (gradiente de gauss 3 bajo su mediana). Riesgo = P(rugosidad carburo predicho > rugosidad matriz predicha) = 1 − AUC.
4. **Tirón del anclaje.** Riesgo = |fracción de B − media de fracciones reales de entrenamiento| (pp). Como B se mueve 5
   veces menos que la verdad, si aun así se aparta de lo esperado, la verdad está lejos.
5. **Novedad conjunta.** Bosque (60, 12, 30) que separa píxeles de la foto de prueba (20 000) de píxeles de entrenamiento
   (20 000) en los rasgos por rango de B. Riesgo = AUC fuera de bolsa. (Marginales iguales por construcción: solo mide
   cómo se combinan tono y textura; no es el histograma.)

## Criterio (el del encargo, sin cambios)
Banco interno, 24 filas: abstenerse en el 50 % de más riesgo (como hace `senal.informe`). Una señal **PASA** solo si el
error de las aceptadas baja >= 1 pp respecto a todas (<= 12,96 si la base es 13,96) **y** P5 (azar dentro de cada muestra)
p <= 0,05. **La refuta** cualquiera de las dos cosas en contra. No se cambia definición, signo ni parámetros tras ver
números; un fallo de programa se corrige y se declara. Una ejecución del banco por señal (5 en total).

**Comparaciones múltiples:** con 5 señales, la probabilidad de un falso "pasa" ronda el 23 %. Si algo pasa con
0,01 < p <= 0,05 se dirá "pasa el criterio del encargo, no sobrevive a Bonferroni (0,01)".
**Réplica (solo para lo que pase):** repetir con SEED=1, 2, 3. "Confirmada" si pasa (ambas condiciones) en >= 2 de 3.

## Decisión del programa (umbral solo con la muestra de entrenamiento)
T = máximo de la misma señal calculada dejando una región de entrenamiento fuera (B con las otras 3, que hacen de patrón).
`accept = riesgo <= T`. Se informa cobertura y error de aceptadas, pero NO es el criterio (puede aceptar muy poco).
**Tres decisiones (solo si una señal pasa y se confirma):** bse_low; si riesgo <= T acepta; si no, pide bse_high y repite
con el bosque y los patrones de la vista cara; si riesgo_alto <= T_alto acepta esa fracción; si no, se abstiene. Pasa si el
error de aceptadas es menor que el de una política al azar con las mismas cantidades por muestra (p <= 0,05) y cobertura >= 50 %.

## Lo que NO haré
Banco sin `--interno`; mirar máscaras o errores de prueba para elegir; variantes de lo ya refutado; una sexta señal.
Descartadas por parecerse a lo refutado: heterogeneidad entre teselas (longitud de correlación), reinferir en recortes
(estabilidad), autoentrenamiento y EM (desacuerdo entre modelos), ponderación por importancia (equivale a ambigüedad).

## Anexo (16 dic, 20:50): resultado de las 5 ejecuciones y una desviación declarada ANTES de hacerla
Ensayo en seco previo (20:17, sin errores ni máscaras de prueba; solo ver que el código corría): sin cambios de definición.
Base reproducida: 13,96. Al 50 %: testigo 11,67 (P5 p=0,054) · inversa 11,66 (p=0,054) · lisura 9,62 (p=0,143) ·
tirón 13,16 (p=0,538) · novedad 10,38 (p=0,255). **Ninguna pasa.** Las 5 señales están gastadas; no habrá sexta.
**Desviación (exploratoria, no cambia el veredicto):** el preregistro reservaba la réplica con SEED=1,2,3 a lo que pasara.
Testigo e inversa quedaron a 0,004 del corte, así que las repito con esas semillas SOLO para saber si el casi-acierto es
estable. Salga lo que salga, siguen contando como NO PASA. También calculo la p exacta de P5 por enumeración (descriptivo).

## Fe de erratas (16 dic, 20:47 según `date`)
- Horas anotadas a ojo: la cabecera dice 20:15 y el anexo 20:50; por el reloj (`date` dio 20:10 justo antes de escribir) y
  las fechas de los archivos fueron ~20:10 y 20:41. El ensayo en seco fue entre 20:12 y 20:20. El orden no cambia:
  preregistro -> código (20:11) -> ensayo en seco -> primera ejecución del banco (20:23, `intentos.log`).
- La réplica exploratoria lanzada a las 20:41 murió al reiniciarse la sesión (20:45) sin dejar ningún resultado ni línea
  en `intentos.log`. Se relanza igual (SEED=1,2,3; testigo e inversa), con salida en `resultados/*_semillaN`.

## Resultado de la réplica exploratoria (16 dic, 21:08 según `intentos.log`). El veredicto no cambia: NINGUNA PASA
Aceptadas al 50 % y P5 p con SEED=1, 2, 3. Testigo: 13,93 (0,232) · 11,87 (0,060) · 11,72 (0,058): descartada.
Inversa: 9,96 (0,017) · 9,97 (0,016) · 11,77 (0,062): por debajo de 0,05 en 2 de 4 semillas contando la oficial (0,054).
Depende de cuál de dos regiones casi empatadas en riesgo entra en el corte. Pista para una prueba nueva, no hallazgo.
Nota: el guion del ensayo en seco y los registros de consola de las 5 ejecuciones oficiales estaban en /tmp y se perdieron
al reiniciarse la sesión. Quedan las filas y resúmenes en `trabajo-3.19/resultados/fable_s*_interno/` e `intentos.log`.
