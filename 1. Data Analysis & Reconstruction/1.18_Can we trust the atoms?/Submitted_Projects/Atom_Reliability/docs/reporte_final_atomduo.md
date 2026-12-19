# Reporte final: AtomDuo — reto 1.18 "Can we trust the atoms?"

**Para:** Oscar, que escribe el resumen de 2 páginas, y todo el equipo.
**Estado:** 17 dic, 13:00 (hora de Bolivia). Método congelado. La evaluación final única corre en AWS desde las 12:54, y sus cifras llegan en unas horas.
**Textos en inglés listos para copiar:** `SUMMARY.md` (2 páginas) y `WRITEUP.md` (informe completo). Este reporte explica el porqué de todo.

---

## 1. La pregunta del reto y nuestra respuesta corta

**Pregunta:** si limpiamos una imagen de microscopio, ¿mejoran las posiciones de los átomos que medimos? ¿Podemos saber cuándo falla?

**Respuesta:**
1. **Sí, cuando hay ruido, y cuanto más ruido, más ayuda.** Con el mismo buscador oficial, AtomDuo mejora a la vez la detección y la posición. Si solo mejorara la posición a costa de perder átomos difíciles, sería el truco contra el que advierte el reto.
2. **Pero limpiar no es la única forma de llegar a las posiciones.** Una red que **no limpia** y pinta directamente un mapa de átomos ubica mejor. Una que **sí limpia** resiste mejor el ruido real. Combinarlas es nuestro método, y esa comparación responde de frente la pregunta del reto (sección 3).
3. **Saber cuándo falla funciona muy bien en imágenes sintéticas y bastante menos en reales.** Lo decimos con números y explicamos por qué.

**Una frase para el resumen:** *Clean is not the same as true: we measure when cleaning helps, when a network that never cleans is more precise, and we flag every atom the raw image does not support.*

---

## 2. Qué es AtomDuo

```
foto cruda ─┬─► Restormer "limpia"  → imagen sin ruido ─┐
            │                                           ├─► promedio 50/50 ─► buscador OFICIAL ─► átomos
            └─► Restormer "mapa"    → mapa de átomos  ──┘                                         │
                                                                                                  ▼
                       foto cruda ─► 20 comprobaciones por átomo ─► árboles de decisión ─► confianza p ─► verde / rojo
```

| Pieza | Qué hace | Visión por computador | Física |
|---|---|---|---|
| **Restormer "limpia"** (3,0 M parámetros) | Devuelve la imagen sin ruido | Transformer de restauración: la atención va entre canales, así que mira contexto amplio sin el costo de la atención entre píxeles | Respeta la intensidad: el brillo de una columna depende de cuántos átomos tiene y de qué elemento son |
| **Restormer "mapa"** (3,0 M) | **No limpia.** Pinta una mancha idéntica en cada columna | Regresión de *heatmaps* de puntos clave, como en estimación de pose o CenterNet. No es segmentación ni da coordenadas | Solo dice dónde hay columna; olvida el brillo |
| **Promedio** | Normaliza las dos salidas y las mezcla 50/50 | *Ensemble* de dos modelos que se equivocan distinto | — |
| **Buscador oficial**, sin tocar | Picos, máximo local 9×9 y centroide 5×5 | Así cualquier diferencia viene de la imagen que recibe | — |
| **Confianza** | 20 señales por átomo → árboles → p; verde si p ≥ 0,9 y z ≥ 1 | Combinación de señales aprendida con escenas sintéticas | `z` mide el soporte en la **foto cruda**, en unidades de ruido. La red no puede avalarse a sí misma |

**Nunca se borra un átomo.** El rojo significa "revísalo", no "es falso".

### Cómo se entrenó
1. **Datos:** 6000 de las 10 000 imágenes de `training` (las menos ruidosas, como respuesta limpia).
2. **Ruido parecido al real, no el del reto.** En las series reales del reto, cada píxel ruidoso se parece al de al lado (correlación 0,34–0,53) y no al de abajo (0,00–0,11). Es el rastro de un barrido línea por línea. Las sintéticas no lo tienen (0,03). Simulamos:
   - conteo de electrones (Poisson), con dosis de 1,5 a 150 cuentas por píxel, **sin calibrar** en e⁻/Å²;
   - ruido de lectura;
   - grano de fondo;
   - el rastro horizontal medido.
3. **Pérdida:** parecido a la imagen limpia, más castigos por átomos perdidos, inventados y movidos, más un término pequeño de **lacunaridad** (idea del Dr. Arzabe).
4. **Columnas quitadas y movidas a propósito**, para que la red no complete el patrón por costumbre.
5. **Paso extra contra el "repintado":** ajustamos las dos redes con **tomas reales sin etiquetas**. Borramos columnas a mano y castigamos a la red si las vuelve a dibujar. No se usan coordenadas de referencia.

---

## 3. El corazón de la respuesta: limpiar contra no limpiar

Todas las redes tienen la misma arquitectura, los mismos datos, la misma receta y **el mismo buscador oficial**. Solo cambia lo que produce la red.

| `ladder` validation (1152 imágenes) salvo donde se indica | Restormer **limpia** (sí limpia) | Restormer **mapa** (no limpia) | **AtomDuo** (las dos + borrado real) |
|---|---:|---:|---:|
| F1 | 0,988 | 0,989 | **0,992** |
| Error de posición (px) | 0,316 | **0,264** | 0,273 |
| Error con casi nada de ruido (px) | 0,180 | **0,135** | 0,148 |
| F1 con el ruido máximo | **0,951** | 0,932 | 0,950 |
| F1 con ruido parecido al real | **0,975** | 0,962 | **0,975** |
| F1 en la serie real más ruidosa (`in_situ`) | 0,683 | 0,524 | **0,687** † |
| Columnas borradas que vuelve a dibujar (serie real `particle_1`) | 63 % | 59 % | **12 %** |

† AtomDuo vio otras tomas de esa serie, sin etiquetas.

**Cómo leerlo:**
- **La red que no limpia ubica mejor** (0,264 frente a 0,316 px). Va directo a la posición y no tiene que reconstruir intensidades.
- **La red que limpia resiste mejor el ruido real.** En `in_situ`, el mapa cae a 0,524; la limpia se mantiene en 0,683. Reconstruir la imagen la obliga a usar toda la información de la foto.
- **AtomDuo junta lo mejor de ambas.** Tiene el F1 más alto, casi la precisión del mapa y la robustez de la limpia.
- **Ninguna de las dos, sola, evita el repintado:** ambas vuelven a dibujar cerca del 60 % de las columnas borradas. Lo que lo baja al 12 % es el paso extra con tomas reales. **El problema no se resuelve con la arquitectura, sino con lo que se le enseña a la red.**

**Conclusión para la pregunta del reto:** limpiar mejora la medición frente a la foto cruda y frente al gaussiano oficial. Pero no hace falta pasar por una imagen limpia para medir bien: la red que va directo a la posición es más precisa, aunque más frágil ante el ruido real. Limpiar es útil, pero no es lo mismo que medir.

---

## 4. Resultados que respaldan el método

![F1 y error por nivel de ruido](../figures/f1_error_by_noise.png)

*El mismo buscador oficial con tres entradas: foto cruda, gaussiano oficial y AtomDuo. AtomDuo gana en todos los niveles de ruido, y la ventaja crece con el ruido.*

| `ladder` validation, buscador oficial | F1 (IC 95 % por escena) | Error (px) | Inventados | Perdidos |
|---|---:|---:|---:|---:|
| Foto cruda | 0,830 (0,807–0,850) | 0,737 | 21 836 | 4899 |
| Gaussiano oficial | 0,960 (0,950–0,968) | 0,459 | 716 | 4775 |
| **AtomDuo** | **0,992 (0,988–0,996)** | **0,273** | **386** | **721** |

- **Ganancia frente al gaussiano:** +0,032 (IC 0,026–0,039).
- **Columna a columna:** AtomDuo recupera 4117 columnas que el gaussiano perdía y pierde 63. En las 65 134 que hallan los dos, el error baja de 0,458 a 0,258 px.
- **¿La red importa? Poco; la receta, mucho.** Con la misma receta comparamos 6 redes (sección 4b).

### 4b. ¿Por qué Restormer y no ResUNet?
| Red, misma receta | F1 `ladder` | Error (px) | F1 serie real `in_situ` | Tiempo de entrenamiento |
|---|---:|---:|---:|---:|
| **Restormer** (2 semillas) | 0,988 / 0,989 | 0,316 / 0,306 | **0,669 / 0,651** | 51 min |
| ResUNet (2 semillas) | 0,986 / 0,985 | 0,313 / 0,313 | 0,616 / 0,613 | 11 min |
| KBNet | 0,988 | 0,329 | 0,567 | |
| NAFNet | 0,986 | 0,319 | 0,486 | |
| U-Net | 0,977 | 0,332 | 0,572 | |
| MambaIR | 0,970 | 0,318 | 0,621 | |

En sintéticas, Restormer y ResUNet empatan. **En la serie real ruidosa, Restormer va delante con las dos semillas**, y es lo que más se parece a usar el método en un microscopio real. ResUNet entrena 5 veces más rápido: buena alternativa barata, pero no la mejor. **Nos quedamos con Restormer.** Lo que más cambió el resultado fue la receta: la misma ResUNet pasa de 0,344 a 0,616 en `in_situ` solo con nuestro ruido.

### 4c. Más allá de las imágenes del reto
| F1 | Gaussiano | U-Net de los autores | AtomSegNet | **AtomDuo** |
|---|---:|---:|---:|---:|
| `ladder` validation (ruido del reto) | 0,960 | **0,992** | | **0,992** |
| Con ruido parecido al real (nuestro) | 0,709 | 0,754 | 0,840 | **0,975** |
| Serie real más ruidosa (`in_situ`) | 0,310 | 0,320 | 0,374 | **0,687** |
| Serie real `particle_1` | 0,873 | 0,911 | 0,918 | **0,933** |
| Serie real más limpia (`grain`) | **0,976** | 0,943 | 0,943 | 0,957 |

**Mensaje:** ganar en las sintéticas del reto no basta. La U-Net publicada empata con nosotros ahí y se cae con ruido real. En la serie más limpia, el gaussiano sigue ganando: con poco ruido, limpiar casi no aporta.

---

## 5. ¿Sabemos cuándo falla?

**AUC:** probabilidad de que un átomo inventado elegido al azar quede como más dudoso que uno verdadero elegido al azar. 1 es perfecto y 0,5 es azar. Se calcula con escenas que la confianza **no vio** al entrenar (4 grupos que rotan).

| Datos | AUC, confianza oficial | **AUC, nuestra** | Inventados marcados en rojo |
|---|---:|---:|---:|
| `ladder` validation | 0,780 | **0,991** | 91 % |
| Con ruido parecido al real | 0,809 | **0,990** | 91 % |
| Serie real `in_situ` | 0,702 | **0,726** | 58 % |
| Serie real `particle_1` | **0,738** | 0,721 | 24 % |
| Serie real `grain` | **0,966** | 0,960 | 28 % |

**Por imagen**, que es lo que evalúa el reto:

| Imágenes aceptadas | Gaussiano + confianza oficial: fallos / *reliable yield* | **AtomDuo + nuestra: fallos / reliable yield** |
|---:|---:|---:|
| 25 % | 6,6 % / 23,4 % | **0 %** / 25,0 % |
| 50 % | 3,3 % / 48,4 % | **0 %** / 50,0 % |
| 75 % | 2,3 % / 73,3 % | **0 %** / 75,0 % |
| 100 % | 1,8 % / 98,2 % | 0,6 % / 99,4 % |

Un **fallo** es una imagen con F1 < 0,8. El *reliable yield* cuenta las imágenes aceptadas y buenas sobre el total, para que abstenerse no salga gratis.

**Lo que hay que decir con honestidad:**
- **"99,97 % de verdes correctos" no impresiona solo**, porque la precisión ya es del 99,45 %. Lo que vale es la **concentración**: el 20 % de los rojos son errores, frente al 0,03 % de los verdes. Son unas 36 veces la tasa base.
- **En fotos reales la confianza no supera con claridad a la oficial.** Es nuestra principal limitación.
- **La referencia de las series reales es automática**: el buscador oficial aplicado al promedio de tomas vecinas. Hicimos una **revisión humana a ciegas**:
  - 5 revisores, 40 columnas;
  - de las 28 que la referencia llama "falsas", la mayoría dijo "hay átomo" en 20, "hay átomo pero corrido" en 5 y empate en 3; **ninguna** quedó como "no hay átomo";
  - pero el acuerdo entre revisores es bajo (κ de Fleiss = 0,18) y aceptaron los controles casi igual;
  - conclusión prudente: la referencia automática no es un buen juez de columnas sueltas, y parte de los "inventados" son posiciones corridas. **No prueba que AtomDuo acierte.**
- **Los átomos perdidos no reciben aviso**, y son el error más frecuente. Probamos un detector de perdidos con triángulos de Delaunay (propuesta de Oscar) y falló: 0,7 % de sus avisos eran átomos realmente perdidos.

---

## 6. Física: qué significan estos números

- **Un pico es una columna proyectada, no un átomo.** En HAADF-STEM el brillo crece aproximadamente con *n*·Z^1,7: una columna gruesa de átomos livianos puede brillar más que una delgada de átomos pesados. Nuestra prueba de "columna borrada" quita una columna entera: mide si el método **inventa columnas**. Una vacancia dentro de una columna cambia la intensidad solo en ~1/*n*, y eso no lo afirmamos.
- **Los electrones ponen un límite.** Estimamos la cota de Cramér-Rao: el menor error posible para un ajuste sin sesgo, con conteo de Poisson y nuestro rastro de barrido.
  - Con ruido moderado, la red limpia está cerca del límite: 0,29 frente a 0,27 px.
  - Con ruido fuerte lo **baja**: 0,56 frente a 0,84 px.
  - Eso no rompe la física. La red agrega lo que aprendió sobre cómo se ordenan los cristales, así que **parte de la posición sale de la costumbre, no de los electrones**. Es justo donde un defecto merece más duda, y por eso comprobamos cada átomo en la foto cruda.
- **El ruido real tiene dirección**, por el barrido línea por línea. Medirlo y simularlo fue lo que más mejoró el comportamiento en fotos reales.

---

## 7. Rigor estadístico

| Práctica | Por qué |
|---|---|
| Intervalos por **escena**, no por imagen | Los 12 niveles de ruido de una escena no son independientes. Lo pide el reto |
| Elegimos con `ladder` validation y **lo declaramos** | Esa cifra puede ser algo optimista. Por eso existe la evaluación final |
| **Evaluación final única**, con candado | `run_final.py` escribe una marca en S3 antes de abrir el test y se niega a correr dos veces. Antes valida en `ladder` validation y aborta sin abrir nada si algo falla. Guarda la huella SHA-256 del código y de los pesos |
| Confianza medida en escenas **no vistas** | Si no, el AUC sale inflado |
| Reglas **fijadas antes** de ver resultados | Ejemplo: el mapa de ediciones solo entraba si subía en `particle_1` con un IC que excluyera el cero. No lo logró y quedó fuera |
| Fallos raros: regla de tres | "0 de 360" significa ≤ 0,8 % con 95 % de confianza, no "0 %" |
| Nunca entrenamos con `particle_1`, `experimental`, `wei` ni `ladder` test | `particle_1` es la serie más parecida a las 10 `experimental`; solo la usamos como control |
| Declaramos lo que ya se había visto | Baselines y modelos exploratorios del equipo ya se habían corrido sobre los conjuntos de test, nunca AtomDuo. Está en WRITEUP §12 |

---

## 8. Lo que probamos y descartamos (una línea cada uno)

| Idea | Resultado | Destino |
|---|---|---|
| Mapa de ediciones (3.ª red que compara cruda y limpia; 5 versiones, con atención cruzada) | En BiFeO3 detecta casi todos los inventados (AUC 1,00 frente a 0,84), pero no mejora en el platino real | Anexo: aporte propio, no encontramos antecedentes en microscopía |
| Escenas 3D de nanopartículas para entrenar | Ninguna mejora en platino; vuelve a dibujar hasta el 23 % de las columnas tenues borradas en BiFeO3 | Solo visualización |
| Detector de átomos perdidos con Delaunay (Oscar) | Precisión 0,7 % | Descartado |
| Confianza conformal con garantía estadística (Oscar) | AUROC 0,984 frente a 0,611 en sintéticas, sobre el gaussiano | Anexo `annex/conformal_confidence/`; aplicarla a AtomDuo queda como trabajo futuro |
| Auditoría Patterson + SVM y NAFNet (Diego) | Exploración previa | Anexo `annex/denoising_audit/` |
| Lacunaridad como alarma | Funciona con ventana de 25 px y **se invierte** con 3 px y en BiFeO3 | Dentro de la confianza: 3 de sus 20 señales |
| Generador de imágenes general (Nano Banana) | Imágenes perfectas a la vista, con 36 columnas inventadas | Ejemplo para el video: "bonito no es verdadero" |

---

## 9. Qué falta y quién lo hace

| Qué | Quién | Cuándo |
|---|---|---|
| Evaluación final única (`ladder` test, `experimental`, `wei`) | AWS (Sergio, con asistente) | En curso; unas 2–4 h |
| Rellenar las cifras finales (script `fill_tbd.py`) y la figura con fotos reales | Asistente | Al terminar la evaluación |
| Carpeta `training/` en el repo, con el código de entrenamiento | Asistente | Mientras corre |
| PR 2 al repo con todo lo anterior y fijar el commit | Asistente + Sergio | Al terminar |
| **Resumen de 2 páginas** (partir de `SUMMARY.md`) | **Oscar** | Tarde |
| **Video de 2 minutos** (guion en `VIDEO_SCRIPT.md`) | **Nancy** (voz) + equipo | Tarde; la escena final, cuando lleguen las cifras |
| **Afiliaciones de los 8** | Sergio | Ya |
| Formulario Tally con el commit fijado | Por asignar | Antes de las ~22:00 |

**Para Oscar, tres mensajes que el resumen debe dejar claros:**
1. **Limpiar ayuda con ruido, pero medir no es limpiar:** una red que no limpia ubica mejor y una que limpia resiste mejor; AtomDuo usa las dos.
2. **La receta importa más que la red:** el ruido real con su rastro de barrido y el castigo por repintar (63 % → 12 %).
3. **Sabemos cuándo dudar en sintéticas y somos honestos en reales:** AUC 0,991 frente a 0,780 en sintéticas, y en reales la referencia misma es dudosa.

**Archivos de apoyo:** `SUMMARY.md`, `WRITEUP.md`, `figures/` (gráfica por ruido, figura de éxito y fallo, ruido real, Nano Banana) y `validation_results/` (todas las tablas en CSV).

---

## 10. Resultados finales (evaluación única, 17 dic)

| F1 / error de posición | Foto cruda | Gaussiano oficial | **AtomDuo** | U-Net de los autores |
|---|---:|---:|---:|---:|
| **10 imágenes `experimental`** | 0,944 / 0,410 px | 0,927 / 0,261 px | **0,964 / 0,210 px** | 0,963 / 0,170 px |
| `ladder` test sintético (4848) | 0,829 / 0,738 px | 0,956 / 0,461 px | **0,992 / 0,275 px** | 0,993 / 0,279 px |
| **Wei** (94, otros materiales) | 0,286 / 0,993 px | 0,583 / 0,762 px | **0,858 / 0,466 px** | sin medir |

- **En las 10 reales, AtomDuo es lo único que mejora la detección y la posición a la vez**, frente a la cruda y al gaussiano. Los perdidos bajan de 51 a 6 y los inventados no suben (51 → 46). Empata con la U-Net de los autores en F1; ellos ubican algo mejor, con su propio buscador.
- **Casi todos los "inventados" en las reales están en el borde de la imagen:** son columnas cortadas por el marco, que la referencia no anota. Se ve en `figures/experimental_figure.png`.
- **En el test sintético repite la cifra de validación** (0,992): elegir con validación no la infló.
- **Wei:** pasa de 0,583 a 0,858 y gana en los 10 grupos espaciales. El error mediano baja de 0,0102 a 0,0064 nm.
- **El orden de confianza por imagen funciona en Wei:** fallan el 29 % de todas las imágenes, pero solo el 4 % del cuarto en el que AtomDuo más confía (el gaussiano: 56 % y 50 %).
- **Las marcas por átomo en Wei:** los rojos son erróneos el 67 % de las veces y los verdes, el 11 %. En las 10 reales casi nada sale rojo, y los inventados del borde quedan en verde.

**Para el resumen:** la frase principal es *"On the ten experimental images, AtomDuo is the only input that improves both detection and position: F1 0.964 and 0.210 px, against 0.927 and 0.261 px for the official blur"*.
