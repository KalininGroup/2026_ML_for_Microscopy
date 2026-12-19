# Ronda 2 — @ErikaCA99: evidencia visual, figuras y video
**Dónde trabajas:** solo en `archive/contributions/ErikaCA99/ronda2/` (créala). **Entrega:** jueves 17 dic **15:00 hora de Bolivia** (primera versión); el contenido se congela ~16:00 y el envío oficial es la noche del jueves. Todo lo que produzcas va **en inglés** (texto de figuras, storyboard, leyendas). Esta carpeta de tarea está en español solo para el equipo.

## Qué tienes que hacer
1. **Comparaciones visuales** de las 12 regiones (o de una selección clara): *BSE low* | *BSE high* | **máscara experta** (la máscara como contorno o superpuesta, no tapando la imagen). Datos: `data/processed_data.zip`.
2. **Ejemplos representativos** (con la región y el motivo de cada uno): aciertos · errores · regiones donde *high-dwell* ayuda · regiones donde no ayuda. Las predicciones del sistema están en `benchmark/results/externo_B_baja/filas.csv` y `externo_B_alta/filas.csv` (columnas `fraction`, `verdad`, `error_pp`).
3. **5, 10 y 20 kV (exploratorio):** hay un paquete pequeño ya preparado en `data/kv_examples/` (por espécimen: BSE a 5, 10 y 20 kV del mismo tipo de imagen, y la máscara experta; procedencia en `INDEX.csv`). Compara visualmente contraste, ruido y bordes del carburo. **Solo describe lo que se ve**; no digas todavía por qué ocurre.
4. **SE vs BSE:** documenta las diferencias visibles (qué se ve mejor en cada detector, dónde el carburo se parece al fondo).
5. **Figuras científicas limpias** en alta resolución (PNG ≥ 300 dpi y, si puedes, SVG/PDF): sin adornos, escala (barra de escala si la tienes), etiquetas legibles al tamaño del PDF (2 columnas, A4), colores sobrios y distinguibles en escala de grises, cada figura con título corto y leyenda que diga qué se ve.
6. **Banco de imágenes** para PDF y video: una carpeta `figuras_listas/` con nombres descriptivos (`fig_<tema>_<detalle>.png`) y un `INDEX.md` que diga qué es cada una, de qué región y de qué archivo salió.
7. **Storyboard del video (~2 min, en inglés)** (`storyboard.md`): una tabla con tiempo · lo que se ve · lo que se dice (≈ 290 palabras en total; guion base en `submission/VIDEO-guion.md`). Mensaje central: *cuándo confiar en una medición y cuándo abstenerse o pedir otra imagen*. Deja **espacios marcados** para los resultados y las conclusiones finales (pueden cambiar hoy).
8. **Referencias:** apunta de dónde sale cada imagen o dato (dataset HCCI SEM, Zenodo 10.5281/zenodo.21931379, CC BY 4.0) para la leyenda de las figuras.
9. **Notas** (`archive/contributions/ErikaCA99/ronda2/NOTAS.md`): qué hiciste · qué observaste · qué imágenes seleccionaste y por qué · qué falta · **qué IA usaste y para qué**.

## Reglas
- Describe observaciones visuales **sin convertirlas en explicaciones causales** (con 3 muestras no podemos afirmar por qué). Usa «parece», «en estas imágenes».
- **No cambies** el método principal (`benchmark/`), no ejecutes evaluaciones externas y no toques los experimentos de autonomía (los hace Isai con Claude).
- Repositorio **público**: ni claves, ni chats, ni datos personales, ni correos.
- Si algo no cuadra con `submission/SUMMARY_EN.md`, no lo corrijas tú: anótalo en NOTAS y avisa.
- Si te atascas, manda al grupo el mensaje de error completo y el comando que ejecutaste.
