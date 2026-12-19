# PREREGISTRO MiMo (16 dic ~22:50) — 8 señales NUEVAS de "cuándo parar"

Escrito ANTES de calcular ningún número. Máximo 10; aquí van 8. Todas se calculan SOLO con lo que `decidir()` puede ver:
una región, las vistas que pida (por defecto `bse_low`; S6 pide además `se_low`), el modelo ajustado en entrenamiento y
los umbrales fijados con entrenamiento. Ninguna compara fotos de prueba entre sí ni usa máscaras de prueba.

**Protocolo de prueba (idéntico para todas):** predicciones internas del método base B (bosque por píxel de
`claude_code_r2.py`, sin datos extra, semilla 12345, vista `bse_low`) en los 6 pliegues internos del banco (24 filas).
Riesgo = señal (mayor = más riesgo). Con `senal.py` (P5): aceptar el 50 % de menor riesgo. **Pasa** si el error de las
aceptadas mejora ≥ 1 pp frente a todas Y P5 p ≤ 0,05. Refuta cualquier señal: ganancia < 1 pp, P5 p > 0,05, o señal
constante. No se cambian definiciones ni umbrales después de ver los números. El ganador (si lo hay) se lleva a
`harness.py ... --interno` como `risk` de un candidato exacto.

## S1 `contorno` — fragilidad de frontera (geométrica)
- **Señal:** fracción de píxeles de frontera de la máscara predicha (p>0,5): píxeles de carburo con al menos un vecino
  de 4-conectividad fuera de la máscara, dividido entre el total de píxeles.
- **Física:** un error de localización de contorno de ±1 px traslada la fracción en perímetro/N. Cuanta más frontera
  tenga la medida, menos robusta es frente a cualquier desplazamiento sistemático (ataque químico, foco, deriva).
- **Refuta:** no ordena el error dentro de una misma muestra (P5 p > 0,05) o ganancia < 1 pp.

## S2 `neff` — número efectivo de objetos
- **Señal:** 1/N_eff = Σ(a_i²)/(Σ a_i)² sobre los componentes conexos (8) de la máscara predicha (a_i = área en px).
- **Física:** la fracción es una media sobre objetos independientes; con pocos carburos grandes la varianza muestral
  ~1/N_eff es grande (una frontera movida en el objeto dominante arrastra toda la medida). Distinta de "forma de las
  manchas" (que comparaba con entrenamiento): aquí no se compara nada, es la varianza del estimador.
- **Refuta:** igual que S1.

## S3 `escala` — sensibilidad al tamaño de píxel
- **Señal:** |f_2x2 − f_1x1| + |f_4x4 − f_2x2|, donde f_k es la fracción de la máscara remuestreada por mayoría en
  bloques k×k.
- **Física:** si hay muchos carburos cerca del límite de resolución, la fracción "medida" depende del tamaño de píxel;
  la anotación y el modelo no coinciden en ese régimen y el error crece.
- **Refuta:** igual que S1. (No es longitud de correlación de la imagen ni heterogeneidad por bloques: mide cuánto se
  mueve la MISMA medida al cambiar la escala de muestreo.)

## S4 `extremos` — recorte del detector y pico de histograma
- **Señal:** fracción de píxeles crudos (uint8, sin normalizar) ≤3 o ≥250, más la altura del bin más poblado del
  histograma de 256 bins (fracción de píxeles de ese bin).
- **Física:** la saturación o el negro recortado destruyen el contraste de fase; un pico de histograma muy alto
  (bordes de fase muy planos o ataque selectivo) deja poca masa de píxeles donde el modelo pueda discriminar.
- **Refuta:** igual que S1. (No es brillo medio ni contraste: solo extremos y masa del modo.)

## S5 `aniso` — anisotropía del ruido de barrido
- **Señal:** |σ_h − σ_v| / (σ_h + σ_v) del residuo de alta frecuencia r = a − gauss(a, 2), con σ_h = desviación típica
  de las diferencias horizontales de r y σ_v de las verticales (a = imagen normalizada 1-99).
- **Física:** deriva de barrido, carga o vibración producen textura direccional; un residuo anisotrópico sesga los
  bordes de fase de forma no isotrópica y la fracción se desplaza.
- **Refuta:** igual que S1. (No es el nivel de ruido, ya refutado, sino su anisotropía.)

## S6 `surco_se` — surco de ataque en SE en los bordes predichos
- **Señal:** pide `se_low`. Banda = dilatación(3) de la frontera de la máscara BSE. Surco = máximo(0,
  min(media_interior, media_exterior) − media_banda) sobre la imagen SE normalizada, dividido por la desviación
  típica de esa SE.
- **Física:** el ataque químico abre un canal en el contorno carburo/matriz; ese relieve desplaza el contorno que ve
  el BSE y el modelo arrastra un sesgo de borde que no se corrige solo. Diferente de "bordes" (que comparaba bordes
  predichos con el gradiente de la misma imagen) y de "desacuerdo entre vistas" (que comparaba fracciones).
- **Refuta:** igual que S1. Se declara además su coste (pide una vista extra, se_low, dwell bajo).

## S7 `islas` — masa en objetos pequeños
- **Señal:** fracción del área total de carburo predicho que está en componentes de <100 px.
- **Física:** islas pequeñas son las que más probablemente son pozos de ataque, suciedad o ruido; además su frontera
  domina su área, así que su peso en la fracción es casi todo error potencial. No es "forma de manchas" (tamaño /
  alargamiento global): es la masa relativa en el régimen de objetos no resueltos.
- **Refuta:** igual que S1.

## S8 `recorte` — objetos cortados por el marco del recorte
- **Señal:** fracción de componentes conexos de la máscara predicha que tocan el borde del recorte (cualquier lado).
- **Física:** el recorte central de 1024 corta carburos; si muchos objetos tocan el marco, la medida depende de
  objetos mal acotados y el modelo trata el borde de imagen de forma no física.
- **Refuta:** igual que S1.

## Lo que NO se toca
No se repiten ni se varían: dos tonos (eta de Otsu), ambigüedad del bosque, estabilidad ante perturbaciones,
desacuerdo entre vistas/modelos/umbrales, forma de manchas, bordes, longitud de correlación, histograma, ruido,
contraste, dwell, testigo de entrenamiento, validación inversa, lisura (de carburo o por gradiente), tirón del
anclaje, novedad conjunta, 1-NN de rasgos, heterogeneidad (bloques, teselas), calibración por fracción predicha,
caso semejante, gradiente del nivel de la matriz, consistencia radiométrica, masa FP-FN y sus consensos, desviación
de la fracción, diferencia bse_high-se_low, GMM, zona dudosa, brillo medio, fracción de bse_high, clase de dwell.

---

## Ampliación (16 dic ~23:10, ANTES de calcular estas dos): S9 y S10 (total 10/10)

Mismo protocolo y mismo refutado que arriba. Se añaden tras ver solo el MAE base (13,95) y las 8 anteriores.

## S9 `dispersion_arbol` — incertidumbre de la MEDIDA, no del píxel
- **Señal:** para cada árbol t del bosque, f_t = media de la probabilidad de clase carburo que ese árbol da a los
  píxeles de la imagen. Riesgo = desviación típica de {f_t} (120 árboles).
- **Física:** el enunciado oficial dice que la incertidumbre de la fracción no es la incertidumbre de cada píxel de
  frontera (los errores de borde se cancelan). Aquí se mide la dispersión del ESTIMADOR agregado entre los árboles:
  si los árboles no se ponen de acuerdo en la fracción, la medida es inestable aunque los píxeles sean "seguros".
- **NO es "ambigüedad del bosque"** (refutada): esa era la media de 4p(1-p) por píxel; aquí no se mira ningún píxel,
  solo la fracción que sale de cada árbol. Si aun así se considera variante, se retira sin más.
- **Refuta:** ganancia < 1 pp, P5 p > 0,05 o señal constante.

## S10 `orientacion` — invarianza de la medida al eje de barrido
- **Señal:** |f − f_tras|, donde f es la fracción del bosque en la imagen y f_tras la del MISMO bosque en la imagen
  traspuesta (mismos rasgos; el traspuesta intercambia las derivadas (2,0) y (0,2)).
- **Física:** la fracción de área no depende de la orientación del barrido; si el modelo se apoya en textura direccional
  (deriva de líneas, astillado del ataque), la medida se mueve al girar el marco y esa parte del error es evitable.
- **NO es "estabilidad ante perturbaciones"** (refutada con ruido y desplazamiento de 1 px): aquí no se degrada la
  imagen, se cambia el marco de referencia; la medida física no debería notarlo.
- **Refuta:** igual que S9.
