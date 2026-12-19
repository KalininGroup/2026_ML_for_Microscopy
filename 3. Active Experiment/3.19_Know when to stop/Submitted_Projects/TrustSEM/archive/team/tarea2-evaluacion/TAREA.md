# Tarea 2 — Evaluación y gráficos
**Por qué importa:** el reto exige un gráfico **error–coste–cobertura**, una tabla por espécimen y ejemplos de cuándo ayudó una foto extra y de errores "con confianza". Aquí partes de resultados ya calculados por nosotros (no tienes que entrenar nada).

## Qué hay en `results/`
Un CSV por método, con una fila por región evaluada: `error_pp` (error en pp), `cost` (coste de las fotos pedidas), `risk` (qué tan dudoso lo juzgó el método), `vistas` (qué fotos usó). Son del **banco interno**: cada región aparece **2 veces** (con dos entrenamientos distintos), por eso en los reportes verás nombres como `Región#1` y `Región#2`.
- `B_vista_baja`, `B_vista_alta`: el estimador principal con la foto barata o la cara.
- `A_…`, `C_…`, `D_…`, `E_…`: otros métodos que probamos (los de nuestro historial).
- `controles.json`: error de los controles (media de entrenamiento, siempre baja, siempre alta, azar).

## Pasos
1. Prepara el entorno (ver `../README.md`, sección 3).
2. Ejecuta:
   ```bash
   python grafico.py --resultados results --salida salida_t2
   ```
   Crea `error_vs_coste.png`, `tabla_por_especimen.csv` y `casos.md`.
3. **Revisa que los números tengan sentido** (esto es lo valioso de la tarea): B vista baja debe dar ≈13,96 y B vista alta ≈13,20 en la columna macro_promedio. Si no coinciden, avisa al grupo antes de seguir.
4. Mejora la figura (ejes legibles, leyenda clara, nombres comprensibles, buen tamaño para un PDF de 1–2 páginas). Añade el **error por espécimen** como segundo gráfico de barras.
5. Escribe 5–8 líneas **interpretando** el gráfico con tus palabras: ¿gana algún método al azar a igual coste? ¿Qué espécimen es el más difícil? ¿Compensa pagar la foto cara?

## Reglas importantes
- Es el banco **interno**: la nota de la figura debe decir "entrena con 1 espécimen; no es la evaluación final".
- No inventes ni redondees números para que se vean mejor. Si algo se ve mal, es información.

## Qué entregas
- Los PNG y CSV que generes, tu versión del script si lo cambiaste (con una línea de qué cambiaste) y tus 5–8 líneas de interpretación.
- Una frase de **quién lo hizo y con qué herramientas**.
