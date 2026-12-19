# Encargo: encontrar una señal NUEVA de "cuándo parar" (reto 3.19). Trabaja hasta TERMINAR.

Estás en una copia desechable del proyecto con permiso total: ejecuta lo que necesites (python -c incluido). No necesitas pedir nada.

**Problema.** Medir la fracción de carburo en SEM de fundición alto cromo (12 regiones, 3 muestras, vistas bse_low, bse_high,
se_low, se_high) y decidir por región: aceptar, pedir otra vista o abstenerse. Método base B: trabajo-3.19/candidatos/claude_code_r2.py
(random forest por píxel, rasgos por rango). Interno: 13,96 pp aceptando todo.

**Lee primero:** trabajo-3.19/RETO-3.19.md, harness.py, senal.py, PREREGISTRO-DECISION.md, ARBOL.md.

**Ya refutado, NO lo repitas ni pruebes variantes:** "dos tonos" (eta de Otsu; al 50 % 12,91, p=0,21; política de tres
decisiones 14,34 frente a 13,77 al azar, p=0,67), ambigüedad del bosque, estabilidad ante perturbaciones, desacuerdo entre
vistas/modelos/umbrales, forma de las manchas, bordes, longitud de correlación, histograma, ruido, contraste, dwell.

**Reglas científicas (el permiso total no las quita):**
1. `decidir()` ve UNA región a la vez. Umbrales fijados solo con la muestra de entrenamiento. Nada de comparar fotos de prueba entre sí.
2. Antes de calcular, escribe en PREREGISTRO.md la señal, el criterio y qué lo refutaría. Máximo 10 señales, todas declaradas.
3. Solo pruebas internas: `python trabajo-3.19/harness.py TU_CANDIDATO.py --interno`. Nunca ejecutes el banco sin --interno.
   No uses las máscaras de las regiones de prueba para elegir nada.
4. Compara contra el azar DENTRO de cada muestra (P5 de senal.py). Una señal pasa solo si mejora >= 1 pp y P5 p <= 0,05.

**Entregable (obligatorio, aunque todo falle):** RESULTADO.md en la carpeta raíz de la copia, con: qué probaste, cifras de cada
intento, cuántos intentos, si algo pasó, el candidato exacto para repetirlo y lo que no sabes. En español, máximo 60 líneas.
No termines sin escribirlo. Si algo falla, arréglalo y sigue.

**Tienes tiempo de sobra: trabaja largo.** No te conformes con la primera idea: prueba al menos 5 señales distintas (hasta 10) antes de
rendirte, pensando en la física de cada una. No hay hora límite dentro de tu sesión.

**Ya refutadas HOY por otras IAs (no las repitas, busca otras):** testigo de entrenamiento, validación inversa, lisura del carburo
predicho, tirón del anclaje, novedad conjunta; píxeles fuera de la nube de rasgos (1-NN), heterogeneidad por bloques,
calibración por fracción predicha, caso semejante entre regiones, gradiente del nivel de la matriz, consistencia radiométrica,
masa FP-FN, consenso de esas; desviación de la fracción respecto a la media con bse_high/se_low, diferencia bse_high-se_low,
lisura por gradiente, GMM, zona dudosa, brillo medio, fracción de bse_high, heterogeneidad por teselas.
Hallazgo común: las señales "reconocen la muestra"; ninguna ordena las 4 regiones DENTRO de una muestra.
Tiempo: tienes unos 55 minutos. Escribe RESULTADO.md antes de agotarlos aunque no hayas acabado (di qué falta).
