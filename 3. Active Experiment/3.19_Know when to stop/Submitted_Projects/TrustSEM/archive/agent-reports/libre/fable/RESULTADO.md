# RESULTADO: 5 señales nuevas de "cuándo parar" (reto 3.19). Ninguna pasa.

**Veredicto.** Probé las 5 señales permitidas, todas declaradas en `PREREGISTRO.md` antes de calcular. **Ninguna cumple
el criterio** (mejora >= 1 pp y P5 p <= 0,05). Dos se quedan a 0,004 del corte de p; una de ellas (validación inversa) es
una pista que merece UNA prueba nueva, no un hallazgo. El resultado principal sigue siendo B aceptando todo (13,96 pp).
Intentos: **5 señales de 5**, una ejecución del banco por señal, siempre con `--interno`.

## Cifras oficiales (banco interno, 24 filas; B sin tocar da 13,96 en las 5 ejecuciones)
| # | Señal (candidato en `trabajo-3.19/candidatos/`) | Aceptadas al 50 % | Mejora | P2 p | Azar dentro de la muestra | P5 p banco (exacta) | ¿Pasa? |
|---|---|---:|---:|---:|---:|---:|---|
| 1 | Testigo, patrón interno (`fable_s1_testigo.py`) | 11,67 | 2,29 | 0,139 | 14,55 | 0,054 (0,056) | NO |
| 2 | Validación inversa (`fable_s2_inversa.py`) | 11,66 | 2,30 | 0,138 | 14,55 | 0,054 (0,055) | NO |
| 3 | Lisura del carburo predicho (`fable_s3_lisura.py`) | 9,62 | 4,34 | 0,013 | 11,17 | 0,143 (0,146) | NO |
| 4 | Tirón del anclaje (`fable_s4_tiron.py`) | 13,16 | 0,80 | 0,349 | 12,97 | 0,538 (0,535) | NO |
| 5 | Novedad conjunta (`fable_s5_novedad.py`) | 10,38 | 3,58 | 0,040 | 11,48 | 0,255 (0,255) | NO |

"Exacta" = enumeración de todas las mezclas dentro de la muestra (`trabajo-3.19/diagnostico_fable.py`); es descriptiva.

## Qué es cada señal (lo nuevo: usar las regiones de ENTRENAMIENTO con su máscara al decidir)
**1 Testigo:** ordenar por rango la foto de prueba JUNTO con una región de entrenamiento y ver cuánto se equivoca B al medir
esa región conocida. **2 Inversa:** entrenar un bosque solo con la foto de prueba y las etiquetas de B, y medir con él las
regiones de entrenamiento. **3 Lisura:** ¿el carburo predicho es más liso que la matriz predicha? **4 Tirón:** cuánto se
aparta B de la media de entrenamiento (0,5-7 pp). **5 Novedad:** ¿un bosque distingue la foto de prueba de las de entrenamiento?

## Réplica con otras semillas: EXPLORATORIA, fuera del preregistro, no cambia el veredicto
| SEED (base) | Testigo: aceptadas, P5 p | Inversa: aceptadas, P5 p |
|---|---|---|
| 1 (14,09) | 13,93, p=0,232 | 9,96, p=0,017 |
| 2 (14,02) | 11,87, p=0,060 | 9,97, p=0,016 |
| 3 (13,92) | 11,72, p=0,058 | 11,77, p=0,062 |
- **Testigo:** nunca baja de 0,05 en 4 semillas, y en una se hunde. Descartada.
- **Inversa:** 2 de 4 semillas por debajo de 0,05 (contando la oficial, 0,054). Es frágil: todo depende de cuál de dos
  regiones casi empatadas en riesgo (21-22 pp; una con error 5 pp, otra con 27 pp) entra en el corte del pliegue entrenado
  con AsCast. En ese pliegue la señal acepta sobre todo regiones malas (17-27 pp). Ningún p sobrevive a Bonferroni (0,01).

## Lectura
- **3 y 5** bajan mucho el error (P2 p = 0,013 y 0,040) pero fallan P5: reconocen la muestra, no la medición. **4:** nada.
- **La decisión real del programa falla en las 5.** Con el umbral T fijado solo con entrenamiento (máximo de la señal
  dejando una región fuera), aceptar según T da PEOR error que aceptar todo: cobertura / error de aceptadas 0,67 / 14,73 ·
  0,71 / 15,60 · 0,67 / 17,62 · 0,75 / 14,78 · 0,50 / 15,58 (frente a 13,96). Ordenar dentro de la muestra no da un umbral.
- **Tres decisiones (pedir otra vista):** no evaluada; estaba condicionada a que una señal pasara y se confirmara.
- **Visto en las filas tras gastar los 5 intentos (descriptivo):** B predice según con qué se entrenó, no según la foto:
  43-48 % entrenado con AsCast, 26-27 % con Q980_9h, 26-40 % con Q980_0h; la verdad va de 19 a 62 %.

## Desviaciones e incidencias (declaradas)
- Réplica de semillas: reservada a lo que pasara; la hice con 1 y 2 por quedar tan cerca (declarado antes, en el anexo).
  El primer lanzamiento murió al reiniciarse la sesión sin dejar nada; relanzada. `intentos.log`: 5 señales + 6 réplicas.
- Horas del preregistro anotadas a ojo (20:15, 20:50); las reales fueron ~20:10 y 20:41 (fe de erratas en el preregistro).
  Orden intacto: preregistro -> código (20:11) -> ensayo en seco (un pliegue, sin errores ni máscaras de prueba) -> banco (20:23).

## Para repetirlo (desde la raíz de la copia; ~4 min por ejecución)
`python trabajo-3.19/harness.py trabajo-3.19/candidatos/fable_s2_inversa.py --interno` (igual con s1, s3, s4, s5).
Semillas: anteponer `SEED=1` y añadir `--salida trabajo-3.19/resultados/fable_s2_inversa_semilla1`. Código:
`candidatos/fable_senales.py`. Filas: `resultados/fable_s*`. p exacta: `python trabajo-3.19/diagnostico_fable.py -v fable_s2_inversa_interno`.

## Lo que no sé
- Si la pista de la validación inversa es real o suerte: 24 filas de 3 muestras y un empate entre dos regiones no lo
  distinguen. Haría falta una prueba única, declarada antes, con datos no usados (p. ej. imágenes de 5 y 20 kV, como en B9).
- Nada sobre la prueba externa (no ejecuté el banco sin `--interno`), ni si alguna señal sirve para pedir la vista cara,
  ni si 1 y 2 valdrían con otro medidor. Lo que descarté sin probar por parecerse a lo refutado está en el preregistro.
