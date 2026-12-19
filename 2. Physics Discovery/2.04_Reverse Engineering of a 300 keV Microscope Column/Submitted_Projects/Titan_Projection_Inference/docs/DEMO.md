# Demo del estado actual — `titan_column_L1` (MLM3 Challenges)

Guion listo para la reunión de equipo del día anterior a la competición.
Material verificable y reproducible: **todo lo que se muestra sale de código y
artefactos del repositorio**, y los pasos son un script (`scripts/demo.sh`).

---

## 0. Antes de la reunión (30 min)

```bash
cd automatic_alignment
./scripts/setup.sh          # si el entorno no existe (tarda ~2 min)
source activate.sh
# 37 imágenes de práctica (si no están): ~40 s
python acquire.py --plan outputs/design_L1_rich.json \
    --output outputs/run_L1_seed3 --seed 3 --quiet
# dejar la máquina descargada: el ajuste usa 12–16 workers
```

| Comprobación | Cómo | Debe salir |
|---|---|---|
| Entorno | `python check_env.py` | `pin correcto` en MLM3 y EDMORE |
| Imágenes | `ls outputs/run_L1_seed3/images | wc -l` | `37` |
| Demo completa | `./scripts/demo.sh` | termina con `Demo completada` |
| Demo corta | `DEMO_FAST=1 ./scripts/demo.sh` | ~40 s |

> **Importante:** apaga o pausa cualquier job pesado de la otra sesión durante
> la demo. Con load > 60 la calibración simulada se multiplica ×3 y la demo se
> alarga de 90 s a 5 min.

---

## 0.b Material para proyectar

```bash
python scripts/make_report.py     # -> outputs/demo/REPORTE.html
xdg-open outputs/demo/REPORTE.html
```

Un **informe HTML autocontenido** (481 KB, 7 secciones, las 4 figuras embebidas
en base64, sin dependencias externas ni conexión): sirve a la vez de slides y de
documento para el equipo. Se regenera al final de la demo (paso 8) y lee los
números del scorer oficial y de los artefactos en el momento de generarlo.

## 1. Guion (90 s + 10 min de explicación)

```bash
./scripts/demo.sh          # la demo entera, con banners y cronometraje
```

### Paso 0 · Identidad del proyecto

> «Este es el repositorio público `fznumber/automatic_alignment`. Resuelve el
> reto oficial `titan_column_L1`: 18 parámetros ocultos de la columna de un TEM
> Titan 300. El harness y EDMORE están **fijados por commit**, así que lo que
> veis hoy es exactamente lo que se evaluará mañana.»

### Paso 1 · Entorno

> «Un solo comando deja el entorno listo: clona el harness oficial y EDMORE en
> los commits publicados, crea el entorno y verifica las versiones.»

### Paso 2 · Cumplimiento de las reglas (49 checks)

> «Esto es lo que más me importa: **el reto prohíbe leer el estado interno
> del oráculo**. No lo pedimos: lo verificamos. Cuarenta y nueve
> comprobaciones automáticas comprueban que la producción nunca llama a
> `truth()`, que sólo usa las llamadas públicas, que el presupuesto no se
> supera y que la entrega tiene el esquema oficial. Están en CI: si alguien
> introduce un atajo, la CI se pone roja.»

*Truco para la pregunta inevitable:* el test compara las llamadas usadas con
la API **implementada** por `ColumnClient` del harness oficial, no con una
lista escrita a mano.

### Paso 3 · Diseño experimental y CRB

> «El diseño son los 37 ajustes del organizador. Recalculamos su Fisher: los
> 18 parámetros salen **well**, con un CRB máximo del 1,97 % del prior. Es decir:
> la información para resolver el reto está en el diseño; el problema es otro.»

### Paso 4 · Adquisición real

> «37 imágenes reales del oráculo, por la API pública: 37 de las 3000
> adquisiciones del presupuesto, el 1,2 %. Cada imagen guarda sus comandos,
> exposición, corriente, HT y el contador del servidor: todo es trazable.»

### Paso 5 · Observables

> «De cada imagen extraemos el centro del haz, la magnificación, el radio del
> envolvente y la rotación de la rejilla. Todo es análisis puro de imagen: no
> se toca el oráculo en ningún momento.»

### Paso 6 · Scorer oficial

> «La entrega archivada la puntúa el scorer oficial: **0,538** (accuracy 0,520,
> interval 0,565) frente a **0,408** del diseño nominal. Y aquí viene lo
> importante: *ese 0,538 no lo regenera hoy el pipeline actual*. Lo digo
> primero porque es lo que hace que el resto de la demo sea creíble.»

### Paso 7 · El diagnóstico (el centro de la demo)

> «Con los **mismos datos** —mismo digest de observables— evaluamos el objetivo
> actual en tres puntos de partida. El θ archivado deja residuales de ~1σ;
> el θ que produce hoy el pipeline deja residuales de 8 a 48σ y cuatro
> parámetros clavados en el borde del prior. El coste difiere en un factor
> 2400. **El óptimo está ahí y es alcanzable: el fallo es del solver, no de
> los datos.**»

*Figura para proyectar:* `outputs/demo/fig3_objetivo.png`.

### Paso 8 · Figuras

`outputs/demo/`: fig1 imagen real + zoom de la rejilla de 463 nm; fig2
observables frente al diseño; fig3 el coste del objetivo; fig4
identificabilidad (CRB/prior por parámetro).

### Paso 9 · Camino contra el servidor de evaluación

> «Arrancamos el servidor oficial del reto con una semilla secreta simulada
> (777). La solución **lee la semilla del servidor** por la llamada pública
> `info()`, comprueba el presupuesto y etiqueta todos los artefactos con esa
> semilla. Esto era un bug crítico que arreglamos en la auditoría: sin esto,
> la entrega habría declarado una semilla equivocada.»

### Paso 10 · Estado y retos

> «Cerramos con lo hecho, lo pendiente y los cinco retos que propongo para el
> equipo, cada uno con una puerta medible.»

---

## 2. Cifras que deben aparecer en pantalla

| Magnitud | Valor | Dónde sale |
|---|---:|---|
| Entrega archivada (scorer oficial) | **0,538** (acc 0,520 / int 0,565) | paso 6 |
| Baseline nominal (misma semilla) | 0,408 (acc 0,366) | paso 6 |
| Baseline limpia actual | la que exista: **~0,215** (v3) / **0,115** (v4) | se imprime en vivo en el paso 6 desde `artifacts/*baseline*summary*.json` |
| Semilla 5 (pipeline actual) | 0,170 acc / 0,251 total | `docs/INFORME.md` |
| Coste del objetivo: archivado | **165** (residuales 0,33–1,14σ) | paso 7 |
| Coste del objetivo: actual | **3,9·10⁵** (residuales 8–48σ) | paso 7 |
| Coste del objetivo: nominal | 1,2·10⁷ | `research/diagnose_objective.py` |
| Diseño / identificabilidad | 37 ajustes, 18 `well`, CRB máx. 1,97 % | paso 3 |
| Adquisiciones | 37 de 3000 (1,2 %) | paso 4 |
| Cumplimiento | 49 comprobaciones, CI verde | paso 2 |
| Coste de una iteración del ajuste directo | >25 min (máquina saturada) | `artifacts/clean_baseline_L1_seed3_summary.json` |

---

## 3. Preguntas que van a salir (y la respuesta honesta)

**«¿Entonces ya ganamos?»**
No. Tenemos un artefacto de 0,538 y un pipeline que hoy da 0,215–0,25. La
ventaja de este proyecto es que **ya sabemos dónde está el fallo** (el solver),
que el óptimo es alcanzable con los datos que ya tenemos, y que el
cumplimiento está garantizado por pruebas.

**«¿Por qué no lo arreglas ahora y arreglado lo_presentamos?»**
Porque arreglarlo bien exige experimentos de 30 min por iteración y decisiones
de diseño (búsqueda global, tiempo de cómputo, partición de semillas) que deben
tomarse con el equipo delante, no a escondidas. La demo muestra el diagnóstico
preciso que hace posible esa decisión.

**«¿El CRB del organizador no demuestra que se puede?»**
Demuestra que la **información** está en el diseño con los 12 observables
públicos. Nuestro pipeline usa 5. El diagnóstico muestra algo más fuerte: con
5 observables el θ bueno deja residuales de ~1σ, así que el conjunto actual
**sí identifica** — lo que falla es la convergencia.

**«¿El presupuesto de 3000 adquisiciones no es el problema?»**
No: usamos 37. Las adquisiciones sólo desempatan; la puntuación es
`0,6·accuracy + 0,4·interval`.

**«¿Cuánto cuesta una vuelta completa?»**
Adquisición 40 s + observables 6 s + scorer 3 s. El ajuste es lo caro (>25 min
por iteración) y es justo lo que hay que abaratar.

---

## 4. Plan B (si algo falla en la sala)

| Fallo | Qué hacer |
|---|---|
| No hay `outputs/run_L1_seed3` | El paso 4 adquiere las 37 imágenes (40 s). Si falla, enseña `artifacts/` y `fig1` de una corrida anterior. |
| El puerto 8795 está ocupado | `DEMO_PORT=8801 ./scripts/demo.sh` |
| Máquina saturada (load > 60) | `DEMO_FAST=1 ./scripts/demo.sh` (usa los costes cacheados en `outputs/demo/objective_costs.json`) |
| El servidor oficial no arranca | Se salta el paso 9; ensaya con la salida ya grabada en `outputs/demo/run_server/manifest.json` |
| Falla `pytest` | No debería (CI verde); si falla por concurrencia, repite: son 3 s |
| No hay proyector | Los cuatro PNGs están en `outputs/demo/`; ábrelos antes de empezar |

---

## 5. Retos propuestos para el equipo

Cada reto con su puerta medible: el equipo puede repartirlos por persona.

| # | Reto | Puerta medible | Riesgo | Perfil |
|---|---|---|---|---|
| 1 | **Reproducir 0,538 de punta a punta** con una sola orden, sin selección manual | El pipeline limpio puntúa ≥ 0,50 en la semilla 3 y no colapsa en la 5 | Medio | Solver + datos |
| 2 | **Localizar el bug del solver** (etapa de modelo vs punto de partida) | 2 experimentos de minutos dan un veredicto inequívoco y una causa identificada | Bajo | Solver |
| 3 | **Coste**: bajar el ajuste directo a ≤ 5 min/semilla | 6 iteraciones en < 5 min con la misma exactitud | Medio-alto | Rendimiento |
| 4 | **Solver global** con prior starts y holdout | Acierta la cuenca en ≥ 80 % de 50 casos sintéticos del modelo público; +0,05 accuracy mediana en 12 semillas | Alto | Algoritmia |
| 5 | **Incertidumbre por familia** validada en reserva | Interval score retenido ≥ al del suelo global 0,4·σ_prior, con cobertura nominal | Medio | Estadística |
| 6 | **Medidas baratas** (spot sin muestra, HT ±20 V, registro subpíxel) | Fisher del conjunto real mejora de forma material; +0,03 accuracy en 10 semillas | Medio | Física/medida |

Regla del equipo: **ningún reto puede usar `truth()` para elegir**; la verdad
sólo mide *después* de congelar el criterio (las 49 comprobaciones lo vigilan).

---

## 6. Material de apoyo

| Documento | Para qué |
|---|---|
| `docs/AUDITORIA_REGLAS.md` | El cumplimiento, con las desviaciones encontradas y corregidas |
| `docs/ANALISIS_ESTRATEGIA_GANADORA.md` | La estrategia revisada (P0–P5) y las puertas de abandono |
| `docs/INFORME.md` | La bitácora: qué se probó, qué falló y por qué |
| `research/diagnose_objective.py` | El diagnóstico del paso 7, reproducible |
| `artifacts/clean_baseline_L1_seed3_summary.json` | La línea base limpia, con procedencia y hashes |
