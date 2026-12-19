# Preparación local completada

Fecha: 17 de diciembre de 2026. Carpeta de destino: `Single_bond_kinetics/v6_corrector` en el repositorio `PROY_NEW_HACK_MICROSCOPIA`.

## Hecho antes de GPU

- Protocolo y criterios registrados en commit `8f3231f8590a824c7903fc2b486b75d0206522be`. No se modificó v0–v5.
- Reconstrucción de posteriores v5 para las tres películas: 1.109.999 posiciones. Se reutilizaron los parámetros publicados y se reconstruyó pi con posiciones porque faltan los JSON originales completos. Núcleo contrastado con el paso E original.
- Control: accuracy **0,55772302498**, MAE **0,47462114831**. Referencia publicada: 0,55769779973 y 0,47467430151. La diferencia es 0,00252 puntos porcentuales; se declara reconstrucción dentro de la tolerancia, no igualdad bit a bit.
- Corpus: **90 dominios y 1.923.974 posiciones sintéticas**, a partir de 50 perfiles de películas data sin etiquetas de enlaces. 72 dominios de entrenamiento y 18 de validación, con semillas disjuntas; los seis estados están representados. Las 90 ejecuciones registraron convergencia según el criterio v5; esto no prueba optimalidad global.
- Los objetivos reales están solamente en `evaluation_only/`. No existen arrays de objetivos en `prepared/real/`.
- Nueve pruebas pasadas: equivalencia del paso E y sus estadísticos, aislamiento de etiquetas reales, cabeza residual cero, cobertura de ventanas, reanudación exacta, bootstrap/criterio de aceptación, censura/eventos, copia de constantes/fallback y pipeline técnico completo, incluidas las ramas de rechazo y entrenamiento final aceptado mediante fixture.
- Las tres arquitecturas A1/A2/A3 produjeron salidas finitas en una ventana real. A3 reproduce la distribución base al iniciar. Parámetros: 105.606 / 106.374 / 110.982.
- Notebook 00 ejecutado con exploración real. Notebooks 01 y 02 ejecutados con un fixture diminuto de CPU, sustituyendo exclusivamente la preparación Colab/GPU por el entorno técnico. **No se ha ejecutado el entrenamiento GPU del experimento ni existe un nuevo accuracy del corrector.**

## Paquetes para Drive

| Archivo en `artifacts/` | Tamaño | Contenido |
|---|---:|---|
| `v6_training_bundle.zip` | 333.002.590 bytes. aproximadamente 333.0 MB | Código, protocolo, rasgos reales sin objetivos y corpus sintético |
| `v6_evaluation_only.zip` | 547.926 bytes, aproximadamente 0,55 MB | Etiquetas y claves reales para evaluación posterior |

Los SHA-256 están en `artifacts/bundles.json`; `reports/bundles_verified.json` registra verificación de contenido y CRC. Los paquetes están excluidos de Git pero disponibles localmente en esta carpeta.

## Pasos exactos en Colab

1. Crear en Drive `MyDrive/hackaton_v6/` y subir los dos ZIP anteriores. La comparación solo necesita el primero.
2. Abrir `notebooks/01_entrenamiento_sintetico_colab.ipynb`; seleccionar GPU T4. Ajustar la variable `BUNDLE` si se usó otra carpeta. Mantener `RUN_ID='exp03_v6_synthetic_v1'` y ejecutar todas las celdas.
3. Al terminar, abrir `notebooks/02_evaluacion_y_modelo_final_colab.ipynb`. Usar el mismo BUNDLE y RUN_ID. Ajustar `EVALUATION_ZIP` a la ubicación del segundo ZIP y ejecutar todo.
4. El notebook informa C1–C5. Si pasa, entrena automáticamente los tres modelos finales con datos sintéticos. Si falla, conserva v5.
5. Compartir `MyDrive/hackaton_v6/runs/exp03_v6_synthetic_v1/resultados_para_analizar.zip`. Guardar también la carpeta completa de Drive para reanudar.

No ejecutar el notebook 00 en Colab para preparar nuevamente el dataset: ya está listo. Se puede revisar localmente sin recalcular ajustes. Si cambia código, dependencias, datos o protocolo, usar una nueva ejecución y registrar el cambio; no mezclar checkpoints.

## Lo que se conserva como límite

No hay comparación independiente en películas nuevas; v5 se desarrolló con estos ejemplos. El aprendizaje sintético puede no transferirse. El resultado no cubre N=18, otros dt o ruido alto. Los parámetros cinéticos permanecen en v5 y su reparto koff/kdig sigue siendo heurístico.

La fase opcional de entrega está implementada en `armar_v6.py`, pero solo puede corregir películas con posteriores preparados y elegibilidad conocida. El checkout no tiene todos los JSON completos ni probabilidades de elegibilidad test; los casos sin esa información conservan v5. Véase `docs/INFERENCIA_Y_ENTREGA.md`.
