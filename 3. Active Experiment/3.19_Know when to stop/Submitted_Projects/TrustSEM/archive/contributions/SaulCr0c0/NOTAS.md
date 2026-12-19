# NOTAS — Tarea 2: evaluación y gráficos (SaulCr0c0)

Fecha: 16 dic 2026. Todo el trabajo está en `archive/contributions/SaulCr0c0/`.

## Qué hice
1. Ejecuté el script tal cual lo da la tarea (`archive/team/tarea2-evaluacion/grafico.py`) sobre
   `results/` y comprobé el paso 3 de la TAREA: **B vista baja = 13,96** y
   **B vista alta = 13,20** en `macro_promedio` de `tabla_por_especimen.csv`. **Coincide.**
2. Escribí mi versión, `grafico.py`, que genera en `salida_t2/`:
   - `error_vs_coste.png` — gráfico **error–coste–cobertura** (la cobertura es el tamaño
     del marcador y aparece en cada etiqueta).
   - `error_por_especimen.png` — barras del error por espécimen (el segundo gráfico que pide la tarea).
   - `tabla_por_especimen.csv` — como el original, más `cobertura_pct` y
     `macro_promedio_aceptadas`.
   - `casos.md` — cuándo la foto cara ayudó/empeoró y errores «con confianza».
3. Interpretación en `INTERPRETACION.md` (7 líneas).

## Qué cambié respecto del script del equipo (detalle en el docstring de `grafico.py`)
- Nombres legibles en las figuras; el nombre del CSV se conserva en la tabla.
- La cobertura (`accept`) entra en el gráfico y en la tabla.
- **Arreglo de un fallo**: la curva «mejoras al azar» calculaba el coste con las primeras
  *k* diferencias en vez de con las regiones realmente sorteadas; ahora usa las sorteadas.
- «Errores con confianza» de `casos.md`: ahora se eligen los de riesgo bajo **y** error grande
  (antes salían las 3 de riesgo más bajo, que eran aciertos).
- Figuras a dpi=200, tamaño apto para PDF, ejes con unidades y la nota del banco interno.

## Qué encontré (importante para el equipo)
- Los números que cita el equipo (A = 14,38; E = 12,79) son el error **sobre todas las
  medidas**, incluidas las que el método decide rechazar. Sobre **las medidas que aceptan**,
  A (cobertura 8 %) se equivoca **51,1 pp** y E (cobertura 17 %) **25,1 pp**: sus reglas de
  riesgo aceptan justo las medidas en las que fallan más. No presentar 12,79 como un logro.
- C (15,46) y D (15,69) quedan por encima del control «media de entrenamiento» (15,36).
- Por espécimen: AsCast (45,4 % de carburo) es el más difícil para todos; Q980_0h_WC (32,5 %)
  el más fácil; con B la foto cara empeora en AsCast (15,9 → 17,2 pp).

## Verificado / inferido / desconocido
- **Verificado:** comprobación 13,96 / 13,20; errores por espécimen; coberturas; errores
  sobre medidas aceptadas (todo calculado con los CSV de `results/`).
- **Inferido:** que pagar la foto cara no compensa y que el error lo domina el espécimen.
- **Desconocido:** cómo puntuará el evaluador oficial el error vs la cobertura (¿sobre las
  medidas aceptadas o sobre todas?); si en el banco externo (2 especímenes de entrenamiento)
  el patrón por espécimen se mantiene.

## Dudas para la coordinación
1. ¿El reto puntúa el error sobre las medidas **aceptadas**? Si es así, hay que decirlo claro
   en el resumen: A y E quedan muy mal (51,1 y 25,1 pp) y su punto en el gráfico «bonito»
   (14,38 / 12,79) es engañoso.
2. AsCast empeora incluso con la foto cara: ¿muestra alguna anomalía de imagen/máscara ahí?
   (eso lo mira la Tarea 1 de Erika).

## Herramientas usadas
- Agente de IA **OpenCode con el modelo MiMo-V2.6-Pro** (asistente de código) para escribir
  `grafico.py`, generar las figuras y redactar la interpretación. Los números salen todos de
  los CSV del equipo; no se cambió ningún dato.
- **No ejecuté el banco `harness.py`** (0 ejecuciones): la Tarea 2 usa los resultados ya
  calculados, así que no se gastaron intentos del límite de 5.
- Python 3.14.10 con numpy 2.5.4 y matplotlib 3.11.2 que ya estaban instalados;
  **no instalé nada**.
- Detalle de git: la raíz del repo ignora `salida_t*/` en `.gitignore`, así que las salidas se
  añadieron con `git add -f` (solo esos archivos, sin tocar `.gitignore`).

## Datos
Las imágenes y máscaras proceden del dataset de **Bachmann, Stiefel, Müller y Mücklich**
(CC BY 4.0, Zenodo 21931379), recortadas y preparadas por el equipo en `data/processed_data.zip`.
