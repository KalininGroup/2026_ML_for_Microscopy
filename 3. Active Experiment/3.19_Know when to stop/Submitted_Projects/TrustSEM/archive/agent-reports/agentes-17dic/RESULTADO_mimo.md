# RESULTADO — Raíz: adaptación al dominio y generalización entre muestras (17 dic 2026)

Banco interno: 24 filas (entrena 4 regiones de UNA muestra, valida 4 de otra; nunca `--externo`).
Menor es mejor. B = `candidatos/claude_code_r2.py`: **13,96** · AsCast 15,95 · Q980_0h 10,53 · Q980_9h 15,41.
Criterios: MEDIR = MAE ≤ 12,96 y ninguna muestra > +2 pp peor que B. DECIDIR = `senal.py` P5 p ≤ 0,05 y ≥ 1 pp, 3 semillas. Máx. 8 nodos; se cuentan TODOS los intentos. Tiempo: ~2 h 10 min.

## Mecanismo encontrado (diagnóstico previo, exploratorio)
Entrenar en una muestra y predecir en otra: la predicción se colapsa al prior de entrenamiento
(entrenado en Q980_9h → ~0,26 en casi todo; verdad 0,19–0,62). Clase-condicionada rota:
AsCast_Detail_Nital con modelo Q980_9h: p|carb mediana 0,06 frente a p|mat 0,04.
**Causa:** los rasgos por rango acoplan el PRIOR a la apariencia — la mediana de rango de
intensidad de los píxeles carburo es ~0,35 cuando la fracción es 0,62 y ~0,1 cuando es 0,21.
Un bosque entrenado con carburo-rango 0,1 no reconoce carburo-rango 0,35. No es "estilo"
(FDA lo confirma al empeorar): es que la normalización por CDF hace que la clase parezca
distinta cuando cambia su abundancia. Ver `figuras/mecanismo.png` (izquierda).

## Árbol de nodos ejecutados (banco interno; AsCast · Q980_0h · Q980_9h · media)
| Nodo | Idea | MAE | AsCast | Q0h | Q9h | Veredicto |
|---|---|---|---|---|---|---|
| 0 | B (calibración ×2: claude_code_r2 y adapt MODE=base) | 13,96 | 15,95 | 10,53 | 15,41 | base |
| N1 | FDA: estilo de Fourier de origen → prueba (Yang & Soatto 2020) | 16,23 | 19,47 | 13,81 | 15,42 | refutado (peor) |
| N2b | + φ = (I−μ_c)/(μ_m−μ_c) con GMM-2 por imagen, canal 15 crudo | **13,11** | 16,40 | 9,52 | 13,40 | mejora 0,85; AsCast +0,45 |
| N2c | φ (GMM-3 anclas principales) SUSTITUYE al canal de rango | 13,59 | 16,83 | 10,05 | 13,91 | refutado (peor que N2b) |
| N6b | desmezcla posterior cruda: fracción = peso del modo alto | 14,44 | 10,76 | 7,34 | 25,21 | refutado (Q9h se dispara) |
| N6c | N2b + desmezcla CON guarda de identificabilidad | **10,59** | **12,51** | **7,34** | **11,90** | **cumple MEDIR** |
| N7b | riesgo = 1 − (μ_alto − μ_bajo) de los modos (para "parar") | 10,76* | 12,89* | 7,57* | 11,83* | P5 p=0,33: refutado como señal |
| N8 | N6c con semillas 777 y 20260217 | 10,76 / 10,64 | 12,89 / 13,04 | 7,57 / 7,59 | 11,83 / 11,28 | estable (media 10,66) |

*N7b repite la fracción de N6c semilla 777 (solo cambió el `risk`). Nodos ideas ejecutados: 6
(N1, N2b, N2c, N6b, N6c, N7b) + 2 repeticiones de semilla (N8) = 8. Dos calibraciones de base.
N6c supera a B en las TRES muestras (−3,4 / −3,2 / −3,5 pp): no hay ningún compromiso error-muestra.

## Mejor nodo y cómo repetirlo
`MODE=fase_mixpg python trabajo-3.19/harness.py trabajo-3.19/candidatos/adapt.py --interno --salida X`
(semilla `SEED=12345|777|20260217`). Qué hace, sin etiquetas en tiempo de prueba:
1. Rasgos de B (14 canales por rango) + **φ = (I − μ_c)/(μ_m − μ_c)** como canal 15, CRUDO (misma
   escala física en toda imagen → invariante al prior); μ_c, μ_m = medias del GMM-2 de la imagen
   normalizada p1/p99 (μ_m la brillante: los carburos son más oscuros en las 12 regiones, hueco
   −29 a −69). Mismo bosque que B (120 árboles, prof. 16, hoja 30, balanceado).
2. En `decidir()`: GMM-2 sobre los logit(p) de 100k píxeles de ESA imagen. Si los modos alcanzan
   las bandas de confianza (μ_bajo ≤ 0,2, μ_alto ≥ 0,8) → fracción = **peso del modo alto**
   (recupera píxeles que el corte pierde: Q980_0h→AsCast_Detail_Nital 0,58 frente a 0,28, verdad
   0,62). Si no hay dos fases identificables → fracción = media(p > 0,5).
Coste: solo bse_low (vista mínima, cobertura 1,00). Sin ninguna fuga: fit() ve solo entrenamiento;
decidir() ve solo la imagen de prueba; nada depende del nombre de muestra.

## Caminos NUEVOS descubiertos y potencial
- **Desmezcla de fases con guarda de identificabilidad** (probada, N6c): el peso del modo alto del
  posterior estima el área. Potencial: aplicable a CUALQUIER clasificador (U-Net, MicroNet, SAM).
- **φ por GMM como ancla física** (probada, N2b): toda normalización por instancia debe anclarse en
  las medias de fase, no en la CDF (que depende de la fracción). Variante sin probar: φ-3GMM
  (surco/carburo/matriz; surcos medidos 0,02–0,07 del área) como canal EXTRA (N2c la probó
  sustituyendo el canal 1 y fue peor).
- **Propagación espacial desde núcleos confiables** (no probada): en AsCast los FN no son huecos
  pegados a las predicciones (solo 0,13–0,41 están a ≤4 px) sino población aparte; AsCast_Detail_
  Nital es una red eutéctica de 650k px con fases casi solapadas en gris (IQR carburo 154–190
  frente a matriz ~180–210): exige estructura (U-Net, morfología a escala), no textura por píxel.
- **EM de Saerens / BBSE para cambio de prior** (no probada): la desmezcla es su versión no
  paramétrica; con p calibrado serían equivalentes.
- **TENT/MEMO sobre U-Net** (no probada por tiempo): U1 da 12,95 con AsCast +5,4; con φ y desmezcla
  podría acercarse a 10.

## "Cuándo parar"
N7b (identificabilidad de modos como riesgo): aceptar el 50 % de menor riesgo deja 7,68 pp
(10,76 todas), pero P5 p=0,33 y P2 p=0,06: **no es una señal válida**. Igual que las 45 previas:
las señales de riesgo no sobreviven al cambio de muestra. N6c no implementa política de
abstención (cobertura 1,00); el reto oficial pide error-coste-cobertura y eso queda abierto.

## Qué recomendaría invertir en las próximas horas
1. **Validar N6c en el banco externo y con más imágenes por muestra** (ahora mismo: 3 semillas
   internas, 10,59/10,76/10,64). La regla de guarda (0,2/0,8) se fijó tras mirar los modos del
   diagnóstico interno: riesgo de selección sobre 24 filas.
2. **Desmezcla sobre otros modelos** (U-Net U1, MicroNet): el estimador es ortogonal al clasificador.
3. **Modelo de 3 fases con surcos** para AsCast_Detail: ahí está el error mayor residual (12,5 pp).
4. No invertir más en estilo (FDA/histogramas) ni en señales de parada tipo ambigüedad: refutadas.

## Lo que no sé (honesto)
- Si 10,6 se sostiene con imágenes nuevas: la guarda se eligió con las 24 filas del banco interno;
  con 3 muestras no puedo separar sobreajuste de física. El criterio DECIDIR (P5) no se cumple.
- Por qué FDA empeoró pese a que hay deriva de apariencia: probablemente la diferencia dominante
  es de MORFOLOGÍA (red eutéctica frente a motas), no fotométrica; FDA solo toca baja frecuencia.
- Si la desmezcla falla con fases no gaussianas en logit(p) o con 3 fases de pesos intermedios.
- No he medido la política "pedir otra vista" (coste-dwell) con este estimador; A2.5 daba 13,20
  con vista cara, pero es 25× el coste.

## Figuras (`figuras/`, textos en inglés)
`nodos_mae.png` · `pred_vs_true.png` (B frente a N6c) · `semillas.png` · `mecanismo.png` (rango =
prior y ejemplo de desmezcla) · `eda_bse_low_masks.png`, `eda_phase_hist_pooled.png`,
`eda_detrend_masks.png`, `eda_zoom6.png` (diagnóstico). Código: `trabajo-3.19/candidatos/adapt.py`
(MODE=fase_mixpg). Preregistro completo: `PREREGISTRO.md`.
