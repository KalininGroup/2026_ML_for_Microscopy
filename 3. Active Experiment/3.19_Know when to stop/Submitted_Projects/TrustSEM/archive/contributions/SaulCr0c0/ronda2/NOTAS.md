# NOTAS — Ronda 2, notebook y figuras (@SaulCr0c0)

Fecha: jueves 17 de diciembre de 2026. Carpeta: `archive/contributions/SaulCr0c0/ronda2/`.
Regla de idioma: la tarea pedía todo el material de entrega en inglés (notebook, README, figuras); estas notas son para el
equipo y las dejo en español. Si preferís el `NOTAS.md` en inglés, se cambia en un momento.

## 1. Qué hice (entregables)

| Archivo | Qué es |
|---|---|
| `TrustSEM_notebook.ipynb` | Notebook final en inglés (24 celdas): título, objetivo, datos, método (3 líneas), resultados, figuras, limitaciones. Ejecuta de arriba abajo desde cero, sin pasos ocultos |
| `README_notebook.md` | Instrucciones en inglés: Python, comandos exactos (Linux/macOS/Windows), de dónde salen los datos, tiempos, qué debe verse al final, Colab y revisión técnica |
| `figuras/` | Seis figuras en PNG (300 dpi) y SVG: `fig_error_vs_cost`, `fig_error_vs_coverage`, `fig_wrong_stops_vs_coverage`, `fig_pred_vs_true`, `fig_per_specimen`, `fig_decision_trace` |
| `requirements.txt` | Dependencias con versiones exactas (numpy 2.5.4, matplotlib 3.11.2) |
| `build_notebook.py` | Genera el notebook a partir de las celdas en texto y permite ejecutarlo sin Jupyter (`--run`). Sirve para revisar el notebook en diff y para comprobar que todo corre |
| `NOTAS.md` | Este archivo |

Todo el notebook lee los resultados **solo** desde `benchmark/results/` (`externo_B_baja/filas.csv`,
`externo_B_alta/filas.csv`, `externo_resumen.txt`, `decision_interno.csv`; opcionales `externo_mimo_nosup/filas.csv` y
`reproduccion/comparadores.md`). Una sola variable (`RESULTS_DIR`) y una función que valida columnas: si falta alguna, dice
cuál falta. **No ejecuté `harness.py`, ni evaluaciones externas, ni toqué `benchmark/`**: el notebook solo lee los CSV
guardados.

## 2. Comprobación cifra por cifra contra `submission/SUMMARY_EN.md`

Todo coincide con los CSV de `benchmark/results/`. Verificado con cálculo directo (no copiado del resumen):

| Cifra de SUMMARY_EN.md | Obtenido desde los CSV | ¿Cuadra? |
|---|---|---|
| Constante 14,26 pp (17,91 / 8,33 / 16,53) | 14,26 (17,91 / 8,33 / 16,53) | sí |
| B barata 11,82 pp (14,85 / 4,53 / 16,07) | idéntico | sí |
| B cara 11,13 pp (17,04 / 3,74 / 12,61) | idéntico | sí |
| No supervisado 12,01 pp (19,38 / 10,42 / 6,21) | idéntico | sí |
| 3 de 12 dentro de 5 pp con ambas vistas; 5/12 no supervisado; 0/12 constante | idéntico | sí |
| Coste 0,42 M (barata/constante) y 10,49 M (cara); 25× por 0,7 pp | 419 430 · 10 485 760 (=25,0×) · 0,69 pp | sí |
| Pearson externo −0,31 (B barata) | −0,314 (cara: −0,113) | sí |
| Predicciones varían ~0,5 veces lo que la verdad dentro de una muestra (externo) | 0,40 / 0,53 / 0,61 → media 0,51 | sí |
| Vista extra útil: Q980 9h Overview Vilella 14,3 → 9,2 pp | idéntico | sí |
| Vista extra dañina: AsCast Overview Nital 10,0 → 14,5 pp | idéntico | sí |
| Error confiado: AsCast Detail Nital, predicho 27,6 %, verdad 62,0 %, riesgo por debajo de la mediana | 27,6 vs 62,0, riesgo 0,391 ≤ mediana 0,392 | sí |
| Política experimental: cobertura 54 %, error aceptado 14,3 pp | 13/24 = 54 %, 14,34 pp | sí |
| Controles del starter (Otsu): 15,67 / 14,41 / 14,43 / 15,09 / 35,33 con 4 de 12 | leídos de `reproduccion/comparadores.md` | sí |
| «La vista cara mejora 6 regiones y empeora las otras 6» (notebook anterior) | 6 mejoran y 6 empeoran (3 por >1 pp) | sí |

**No encontré ninguna cifra que no cuadre.** Único matiz menor (no es un desajuste): al recomputar el error por región de la
constante desde el `verdad` del CSV se obtienen 34,60 pp en AsCast Detail Nital frente a 34,58 de
`reproduccion/tabla_regiones.csv`; es redondeo de los datos guardados (0,02 pp). Las medias por espécimen dan 17,91 / 8,33 /
16,53 tal cual.

## 3. Qué se ve en las figuras (lo verificado, sin exagerar)

- **Fig. error vs cobertura (las 12 regiones externas):** con la vista barata, ordenar por riesgo **no** sale de la banda de
  abstención al azar (25 %, 50 % y desde 60 % en adelante). Con la vista cara, la curva está **debajo** de la banda hasta
  ~66 % de cobertura (5,7 pp frente a 7,0–15,3 pp al azar con el 50 %). *Esto parece prometedor, pero es lo mismo que ya se
  refutó en el banco interno* (p ≈ 0,25, y sobre todo reconoce el espécimen fácil). Con 12 regiones no se puede distinguir
  suerte de señal; lo dejo escrito así en la leyenda para que nadie lo lea como logro.
- **Fig. paradas erróneas:** a 25 % de cobertura con la vista cara, 0 de 3 aceptadas pasan de 5 pp (2,2 al azar); a partir de
  ~75 % las curvas se funden con el azar y al 100 % hay **9 de 12 malas paradas** con cualquier vista.
- **Riesgo vs error (B barata):** Pearson +0,33 sobre 12 regiones (no significativo). El ejemplo del error confiado (34,4 pp
  con riesgo por debajo de la mediana) ilustra el problema.
- La figura 6 panel A es el *decision trace* del método entregado (acepta siempre tras la vista barata; el único insumo de la
  decisión es el riesgo, que se imprime junto a cada región). El panel B usa `decision_interno.csv` y explica el «por qué»
  de la regla experimental: acepta si la separación en dos tonos (eta) de la imagen barata alcanza la mediana eta del
  espécimen de entrenamiento (0,748 / 0,729 / 0,702 según el pliegue; comprobado sin excepciones).
- **Lo que falta para un trace completo** (está dicho en la figura): las probabilidades por píxel del bosque, el eta de la
  vista cara y los umbrales aplicados no están en los CSV; haría falta un log por región de la regla de decisión.

## 4. Prueba en carpeta limpia (lo que pedía la tarea)

Cloné el repo en `/tmp/opencode/cleanroom/` (carpeta limpia, sin mi entorno), creé un venv nuevo con `requirements.txt` y
ejecuté el notebook con un kernel de Jupyter real (`nbclient`): **4,3 s, 0 errores, 7 figuras en línea y 11 salidas de
texto**. Las seis PNG salieron **idénticas bit a bit** a las del repo; los SVG tienen el mismo dibujo pero cambian los
identificadores internos que genera matplotlib y la fecha del metadato. No lo probó una persona ajena al proyecto: sería
bueno que alguien del equipo lo abra una vez sin mirar nada más.

## 5. Dudas y pendientes

1. **Colab sin probar:** la primera celda clona el repo, instala y descomprime, pero no tengo acceso a Colab desde aquí.
   Alguien debería abrirlo una vez antes del envío (está advertido en el README).
2. **Windows y macOS sin probar:** solo hay Linux aquí. Los comandos son los estándar y el notebook usa solo `pathlib`, pero
   no lo he podido verificar.
3. El notebook **cita en el texto las cifras congeladas** de `SUMMARY_EN.md` (la tarea lo pide). Si hoy cambian los
   resultados provisionales, hay que actualizar ese texto además de re-ejecutar: el notebook avisa de esto en la sección 4.
4. El coste de la constante se muestra como 0,42 M por convención del starter (cuenta la vista barata para toda política);
   está explicado con una nota al pie del bloque de resultados.
5. Idioma de este `NOTAS.md` (ver arriba).

## 6. Reglas cumplidas

- Solo escribí en `archive/contributions/SaulCr0c0/ronda2/`. No toqué `benchmark/`, `archive/team/`, `data/`, ni carpetas de otras personas.
- **Cero ejecuciones del banco**: no hay evaluaciones externas nuevas ni `harness.py` (ni con `--interno`); todo sale de los
  CSV ya guardados.
- Nada sensible en el repo: sin claves, sin datos personales, sin chats.
- Commits: 4 (notebook+script, figuras, README, notas). Push hecho tras confirmarlo contigo en el chat.

## 7. Herramientas de IA usadas

- **Claude Code con el modelo Xiaomi MiMo (MiMo-V2.6-Pro)** — todo lo de esta carpeta: lectura del contexto, diseño del
  notebook, código de las figuras, comprobación de cifras contra `SUMMARY_EN.md`, prueba en carpeta limpia, README y estas
  notas. Verificado leyendo las salidas de cada celda y mirando las figuras generadas.
- No usé ningún otro asistente para esta tarea. El método principal (B) y el resto del proyecto son de rondas anteriores
  (Claude Code, Claude Fable y revisores de OpenAI, MiMo, DeepSeek, NVIDIA y Google, según `SUMMARY_EN.md`).

**Datos:** HCCI SEM dataset — Bachmann, Stiefel, Müller, Mücklich; Zenodo [10.5281/zenodo.21931379](https://doi.org/10.5281/zenodo.21931379), CC BY 4.0.
