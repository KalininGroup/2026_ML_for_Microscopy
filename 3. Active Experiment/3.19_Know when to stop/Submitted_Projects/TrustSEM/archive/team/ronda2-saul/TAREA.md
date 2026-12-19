# Ronda 2 — @SaulCr0c0: notebook, reproducibilidad y gráficas
**Dónde trabajas:** solo en `archive/contributions/SaulCr0c0/ronda2/` (créala). **Entrega:** jueves 17 dic **15:00 hora de Bolivia** (primera versión) — si algo no llega, avisa en el grupo con lo que tengas; el contenido se congela ~16:00 y el envío oficial es la noche del jueves. Todo lo que produzcas va **en inglés** (texto de figuras, notebook, instrucciones). Esta carpeta de tarea está en español solo para el equipo.

## Qué tienes que hacer
1. **Notebook final en inglés** (`archive/contributions/SaulCr0c0/ronda2/TrustSEM_notebook.ipynb`). Parte del existente `archive/notebook_16dec/TrustSEM.ipynb` (léelo, no lo borres) y déjalo ordenado: título, objetivo, datos, método (3 líneas), resultados, figuras, limitaciones. Debe poder ejecutarse **de arriba abajo desde cero**, sin pasos ocultos.
2. **Instrucciones claras** (`README_notebook.md`, en inglés): versión de Python, comandos exactos para crear el entorno e instalar dependencias, de dónde salen los datos (`data/processed_data.zip` del repo), cuánto tarda y qué debería verse al final. Una persona externa tiene que poder seguirlas sin ayuda: pruébalo tú mismo en una carpeta limpia (o pídele a alguien que no conozca el proyecto que lo intente).
3. **Google Colab, si es posible:** una primera celda que clone el repo público, instale lo necesario y descomprima los datos. Si no funciona en Colab, anota por qué.
4. **Lectura automática de resultados:** el notebook lee los CSV desde UNA sola variable (`RESULTS_DIR`) y una función que valide columnas. Los resultados actuales son **provisionales** (pueden cambiar hoy): reemplazar la carpeta de resultados debe bastar para regenerar todas las figuras, sin tocar código.
   Resultados actuales (carpeta `benchmark/results/` del repo): `externo_B_baja/filas.csv` y `externo_B_alta/filas.csv` (vista barata y cara, 12 regiones), `externo_resumen.txt`, `decision_interno.csv`.
5. **Gráficas** (guárdalas como PNG de alta resolución **y** SVG o PDF, con ejes, unidades «pp» y leyendas claras, texto legible a tamaño de columna):
   - error vs coste;
   - error vs cobertura;
   - paradas erróneas vs cobertura (el desacierto de una decisión «aceptar» cuando el error pasa de 5 pp);
   - predicción vs realidad;
   - resultados por espécimen;
   - *decision trace* (qué decidió el sistema en cada región y por qué): solo si hay información suficiente; si no la hay, di qué faltaría.
6. **Revisión técnica:** dependencias con versiones, rutas relativas (nada de `/home/...`), semillas fijadas, comandos que funcionan en Linux, Windows y Mac. Anota lo que no pudiste comprobar.
7. **Notas** (`archive/contributions/SaulCr0c0/ronda2/NOTAS.md`): qué hiciste · qué funciona · qué falla · qué falta · **qué IA usaste y para qué**.

## Reglas
- **No cambies** el método principal (`benchmark/`), no ejecutes evaluaciones externas ni nada de `harness.py` sin `--interno`, y no toques los experimentos de autonomía (los hace Isai con Claude).
- Repositorio **público**: ni claves, ni chats, ni datos personales, ni correos.
- Tus cifras deben **coincidir** con las de `submission/SUMMARY_EN.md` (por ejemplo: constante 14,26; B barata 11,82; B cara 11,13; 3 de 12 regiones dentro de 5 pp con ambas vistas). Si alguna no coincide, **no la cambies**: anótala en NOTAS y avisa.
- Si te atascas, manda al grupo el mensaje de error completo y el comando que ejecutaste.
