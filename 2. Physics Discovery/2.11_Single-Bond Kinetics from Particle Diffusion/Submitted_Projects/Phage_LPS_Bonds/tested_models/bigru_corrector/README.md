# Experimento 03 — v6: BiGRU residual sobre v5, entrenado con simulaciones

La red aprende a corregir el posterior de v5. **No se utilizan los `bonds` reales para entrenar, parar épocas, elegir pesos ni normalizar.** Los estados de entrenamiento se generan con un simulador; los `bonds` reales se guardan en un paquete separado de evaluación. El código rechaza objetivos cuyo origen no sea `synthetic`.

La propuesta recibida entrenaba de forma supervisada con las tres películas reales. Aquí se cambia esa parte para respetar la indicación posterior de evitar `bonds` reales durante entrenamiento. Por tanto A1 no es una repetición exacta de exp02: es la misma arquitectura entrenada en simulaciones. No llamamos a esto aprendizaje sin supervisión: utiliza supervisión sintética. La familia v5 ya fue diseñada con ejemplos reales; esa información histórica no desaparece.

## Hipótesis y variantes fijadas antes de ejecutar GPU

| Variante | Entradas | Salida |
|---|---|---|
| A0 | Posterior v5 | Mediana, sin entrenar |
| A1 | 13 rasgos de movimiento | BiGRU independiente |
| A2 | A1 + paso normalizado por física + log escala | BiGRU independiente |
| A3 | A2 + 6 evidencias locales + 6 log probabilidades v5 | Log posterior v5 + corrección BiGRU |

Las 27 entradas A3 usan pasos **salientes**, como v5. Última fila: no hay paso, evidencia local uniforme. La emisión local integra el prior de escala, mientras el posterior integra su distribución condicionada en toda la trayectoria. `D_v5(1)=1/(1/D_anchor+c)`. No entran identificadores ni condición como canales.

BiGRU: 2 capas, 64 unidades, dropout 0,1, núcleo 256 + halo 128 por lado. AdamW lr 3e-4, weight decay 1e-4, batch 32, máximo 30 épocas, paciencia 6, min_delta 1e-4, gradiente máximo 1, scheduler coseno. Tres semillas. BiGRU usa float32 por estabilidad; AMP queda desactivada. Se comparan A1/A2/A3 en tres particiones: 27 ajustes.

La última capa de A3 empieza exactamente en cero. El log posterior base se conserva separado del normalizador. Se utiliza `log(max(p,1e-30))` y se renormaliza; **recortar a 1e-6 no reproduce exactamente el posterior original**. Se incorpora época 0 como candidato: A3 puede conservar v5 si entrenar empeora la validación sintética. Además de weight decay se usa una penalización KL explícita de peso 0,01 hacia v5; weight decay por sí solo no garantiza una corrección pequeña. Es una mejora declarada respecto de la propuesta.

## Datos y particiones

Se ajusta/reconstruye el control v5 de 8PXAOX, 9HV39E y BWPU3Z sin leer sus etiquetas. La extracción acelerada se verifica contra el paso E original. Se registra si el resultado reproduce el control publicado; si faltan parámetros `pi` originales, se reconstruyen usando exclusivamente posiciones y se exige concordancia numérica razonable con la referencia, o se bloquea el uso del resultado como réplica del control publicado.

Las simulaciones usan perfiles de parámetros de las películas `data` con N=6, dt=1 y ruido estándar. No se usan parámetros obtenidos de la película externa como perfiles de entrenamiento. Se generan dominios distintos para entrenamiento y validación, semillas disjuntas y trayectorias completas. El posterior sintético se obtiene ajustando v5 a posiciones sintéticas sin consultar los estados generados. Se mezclan simulaciones compatibles con v5 y simulaciones con difusión integrada entre eventos, heterogeneidad de tasas y ruido de posición. El simulador es aproximado y no reproduce necesariamente al generador oficial.

Cada partición de evaluación deja una película real fuera de cualquier entrenamiento. Puesto que los perfiles provienen de `data` y la parada usa solo simulaciones, la exclusión es incluso más estricta que entrenar con las otras dos películas reales. Los tres folds estiman variación del entrenamiento sintético; no son una prueba independiente del diseño v5. Las etiquetas reales solo se abren en el notebook final, después de congelar todas las predicciones.

## Criterios de aceptación A3 frente a A0

1. Mejora global de accuracy ≥ 0,01.
2. Límite inferior del intervalo bootstrap emparejado del 95 % > 0 (3.000 remuestreos de trayectorias, estratificado por película).
3. Ninguna película pierde más de 0,01 de accuracy.
4. MAE global no aumenta.
5. Recall de seis enlaces no disminuye en ninguna película.

Se utiliza mediana posterior para ambos; moda es secundaria. Se informa ECE con diez intervalos, log-loss, matriz de confusión, sesgo, ±1, métricas por estado/huecos/duración y eventos a tolerancia 0/1/2 frames. Los intervalos son condicionales a estas películas, no a condiciones nuevas.

Si falla cualquier condición, la entrega conserva v5. Las constantes cinéticas siempre se copian sin modificación. Incluso si pasa, el modelo final solo puede corregir N=6, dt=1 y ruido estándar. En test se requiere una probabilidad **realmente guardada** ≥0,9 de pertenecer a condiciones elegibles; como el checkout no contiene ese vector completo, test vuelve a v5 por defecto. No se inventa a partir de P_N18 o P_kdig0. Las condiciones sin etiquetas usan además el límite de cambio medio predefinido en la configuración. Exportación exige disponer de parámetros completos y posteriores por película; no se reconstruye `pi` silenciosamente ni se toma el parámetro `c` como ruido de localización.

## Ejecución

La preparación local se entrega ejecutada en `notebooks/00_control_y_preparacion_local.ipynb`. Los datos reales están en la ruta indicada mediante `P1_DATOS`. Los resultados generados, paquetes y checkpoints están ignorados por Git.

1. Subir `artifacts/v6_training_bundle.zip` a Google Drive.
2. Abrir `notebooks/01_entrenamiento_sintetico_colab.ipynb`, activar GPU T4, ajustar `BUNDLE` y `RUN_ID`, ejecutar todo. No necesita el paquete de etiquetas reales.
3. Abrir `notebooks/02_evaluacion_y_modelo_final_colab.ipynb`, indicar el mismo `RUN_ID` y `artifacts/v6_evaluation_only.zip`. Evalúa y aplica C1–C5. Solo si se acepta, entrena tres modelos finales con datos sintéticos.
4. Conservar la carpeta completa de Drive. Descargar `resultados_para_analizar.zip` para revisión. El ZIP compacto no sustituye los checkpoints de reanudación completos.

Las rutas exactas, auditoría local y tamaños de paquetes se registran en `reports/ESTADO_LOCAL.md`. No se ejecuta entrenamiento real en GPU local. Las pruebas CPU son técnicas y usan datos diminutos.

## Reproducibilidad

Este README y `configs/protocolo.json` se registran antes de lanzar GPU. `tools/preregister.py` guarda las huellas SHA-256 y el commit disponible; el código exige un protocolo registrado y datos con manifiesto válido. Cambiar código/configuración/datos requiere otro RUN_ID. Se guardan checkpoints por época con optimizador, scheduler y mejor modelo; se comprueban firmas para reanudar.

No se modifican v0–v5 ni se sobrescriben las entregas existentes. Este experimento no estima de nuevo `kon`, `koff`, `kdig` ni valida N=18.
