# NOTAS — ErikaCA99 (Tarea 1: datos e imágenes)

## Qué se hizo
- Se descomprimió `data/processed_data.zip` y se ejecutó `archive/team/tarea1-datos/hoja_contacto.py` **sin cambios**: 12 hojas de contacto + `resumen_regiones.csv` (en `hojas_contacto/`).
- Se revisaron las 12 imágenes y se escribieron las observaciones en [OBSERVACIONES.md](OBSERVACIONES.md).
- Se añadió `chequeo_alineacion.py` (nuevo, no es parte de la tarea original): correlación de bordes con rango ±20 px y controles con el mismo detector. Salida: `chequeo_alineacion.csv`.
  Comando: `python chequeo_alineacion.py RUTA/processed > chequeo_alineacion.csv` (necesita numpy y scipy).

## Qué se encontró (resumen)
- Mismo encuadre SE/BSE a ojo en las 12; la medida numérica solo es fiable en 3 regiones (Detail-Vilella, 0 a 1 px). En las Nital no se puede garantizar.
- BSE separa mejor el carburo; el dwell alto reduce el ruido pero el brillo/contraste cambia entre low y high.
- AsCast tiene más carburo (45,4 %) que Q980_0h_WC (32,5 %) y Q980_9h_AC (22,4 %).
- El dwell numérico está en `index.json`: 0,3 µs (Nital) o 0,5 µs (Vilella) frente a 10 µs; el "25×" es el cociente de costes medios.

## Dudas / pendiente
- La lista de regiones raras (sección 3 de OBSERVACIONES.md) es una lectura a ojo: falta que otra persona del equipo la confirme.
- No se sabe si los desplazamientos de 5 a 15 px entre BSE_low y BSE_high en 4 regiones Nital son deriva real o brillo distinto.
- No se comprobó si la desalineación influye en el resultado de SE+BSE (14,81 en el banco interno).

## Figura "qué falla" (evaluación externa, solo descriptiva)
- `fig_que_falla.png` / `fig_que_falla.py`: B (RF de píxeles, BSE barata) predice entre 26 y 42 % mientras la verdad va de 19 a 62 % (r = -0,32, n = 12). Subestima las 4 regiones de AsCast (de -6,4 a -34,4 pp) y sobreestima las 4 de Q980_9h_AC (de +11,6 a +21,9 pp): el error es un sesgo por espécimen.
- Se hizo con `benchmark/results/reproduccion/tabla_regiones.csv` (cifras a 0,1) sin volver a ejecutar la evaluación externa ni ajustar nada. n efectivo = 3 especímenes: describe el fallo, no lo explica.
- Reproducir: `python fig_que_falla.py --tabla benchmark/results/reproduccion/tabla_regiones.csv --processed RUTA/processed --salida fig_que_falla.png`
- IA: Claude (Anthropic) escribió el script y la figura.

## Herramientas de IA usadas
Claude (Anthropic): ejecutó `hoja_contacto.py`, escribió `chequeo_alineacion.py`, revisó las 12 imágenes y redactó las observaciones y estas notas. Las cifras de OBSERVACIONES.md salen de `resumen_regiones.csv`, `chequeo_alineacion.csv` y `index.json` (dwell).

## Datos
Dataset HCCI SEM: Bachmann, Stiefel, Müller, Mücklich; Zenodo 10.5281/zenodo.21931379, CC BY 4.0. Las hojas de contacto son imágenes derivadas de ese dataset.
