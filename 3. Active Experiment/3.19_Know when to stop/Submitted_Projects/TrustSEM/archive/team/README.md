# Tareas del equipo
Puedes hacer tu tarea en tu computadora sin instalar el starter. Sube lo que produzcas a tu carpeta en `archive/contributions/` (ver `CONTRIBUIR.md`).

## 1. De qué trata (2 minutos)
Tenemos fotos de microscopio electrónico (SEM) de **hierro fundido con mucho cromo**. En la imagen se ven zonas duras llamadas **carburos eutécticos** (en la máscara, color magenta). El reto pide: **calcular qué % del área de la imagen es carburo**, decir **cuánto nos fiamos** de ese número y decidir si **aceptarlo, pedir otra foto (más cara) o abstenernos**.
Se evalúa el compromiso **error vs coste vs cobertura**, no un número único. Los "5 pp" del reto son solo la **tolerancia** para llamar "error" a una medición, no una meta.

**Palabras que verás**
- **Región / ROI:** una zona física de la muestra. Hay 12.
- **Espécimen:** una muestra (AsCast, Q980_0h_WC, Q980_9h_AC). 4 regiones cada una. Solo hay 3, por eso todo se evalúa "dejando un espécimen fuera".
- **Vistas:** cada región tiene 4 fotos: **BSE** o **SE** (dos detectores con contraste distinto) × **low** o **high** (tiempo que el haz mira cada píxel; *high* = foto mejor y ~25 veces más cara).
- **Máscara:** la respuesta correcta, hecha por los autores con un programa (WEKA) y corrección de expertos. Es aproximada.
- **pp:** puntos porcentuales. Si la verdad es 40 % y decimos 46 %, el error es 6 pp.
- **Cobertura:** de las 12 regiones, en cuántas aceptamos la medición.
- **Banco interno:** nuestras pruebas de desarrollo (entrena con 1 espécimen). **No son el resultado final.**

## 2. Qué hemos hecho (para que lo cuentes si preguntan)
Un clasificador de píxeles (random forest) llamado **B** estima la fracción. Con la foto barata el error es ≈14 pp; con la cara ≈13 pp; adivinar siempre el promedio da ≈15 pp. Probamos 5 reglas para decidir cuándo pedir la foto cara y **ninguna superó a elegir al azar**; también probamos usar más datos y empeoró. Es un resultado honesto y el reto lo admite. Juntar SE y BSE tampoco ayudó. El problema principal es pasar de un espécimen a otro: dentro del mismo, el error es ≈7 pp; en uno distinto, ≈14.

## 3. Cómo preparar tu computadora (una vez)
Necesitas Python 3.10 o superior.
```bash
python -m venv venv
source venv/bin/activate        # en Windows: venv\Scripts\activate
pip install numpy matplotlib
```
Los datos están en `../../data/processed_data.zip` (44 MB). Descomprímelo: te queda una carpeta `processed/` con `index.json`, `images/` y `labels/`. Son recortes de 1024×1024 ya preparados con la licencia del dataset (CC BY 4.0: Bachmann, Stiefel, Müller, Mücklich, Zenodo 21931379).

## 4. Tu tarea
- **@ErikaCA99 — datos e imágenes:** [tarea1-datos/TAREA.md](tarea1-datos/TAREA.md)
- **@SaulCr0c0 — evaluación y gráficos:** [tarea2-evaluacion/TAREA.md](tarea2-evaluacion/TAREA.md)


## 4b. Ronda 2 (jueves 17 dic) — léela primero
- **@SaulCr0c0 — notebook, reproducibilidad y gráficas:** [ronda2-saul/TAREA.md](ronda2-saul/TAREA.md) → trabajas en `archive/contributions/SaulCr0c0/ronda2/`
- **@ErikaCA99 — evidencia visual, figuras y video:** [ronda2-erika/TAREA.md](ronda2-erika/TAREA.md) → trabajas en `archive/contributions/ErikaCA99/ronda2/`
- Entrega de la primera versión: **jueves 17 dic 15:00 (Bolivia)**. Meta interna de entrega final: jueves 22:00; plazo oficial: viernes 18 dic 00:59 (Bolivia). Todo lo que se produzca va en inglés. Datos para visualizar 5/10/20 kV: `../../data/kv_examples/`.


## 4c. Ronda 3 (jueves 17 dic, últimas tareas) — léela primero
- **@SaulCr0c0 — notebook final, Colab limpio y cifras corregidas:** [ronda3-saul/TAREA.md](ronda3-saul/TAREA.md) → `archive/contributions/SaulCr0c0/ronda3/` (entrega 17:30)
- **@ErikaCA99 — revisión humana de imágenes y video:** [ronda3-erika/TAREA.md](ronda3-erika/TAREA.md) → `archive/contributions/ErikaCA99/ronda3/` (storyboard 15:30, video 19:30)
- Fuente de verdad de las cifras: `../../submission/FROZEN_NUMBERS.md`.

## 5. Reglas
- Trabaja con los scripts tal cual; puedes **mejorarlos** si entiendes qué haces, pero anota qué cambiaste.
- Este repositorio es público: no subas claves, chats ni datos personales.
- Si algo falla, **manda al grupo el mensaje de error completo** (captura o texto) y qué comando ejecutaste. No pasa nada por atascarse; es más rápido preguntar.
- Anota **qué hiciste y qué herramientas de IA usaste**: hay que declararlo en el resumen final.
- **Fecha de entrega sugerida: miércoles 16 dic, 20:00 (Bolivia)**, para integrarlo el jueves (la entrega interna es el jueves 20:00).
