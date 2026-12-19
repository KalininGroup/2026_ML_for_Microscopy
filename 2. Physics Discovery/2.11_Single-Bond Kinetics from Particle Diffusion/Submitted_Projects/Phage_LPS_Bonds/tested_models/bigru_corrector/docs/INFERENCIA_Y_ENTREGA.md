# Inferencia y entrega después de evaluar A3

La preparación, comparación y evaluación no necesitan volver a calcular las 150 películas. No se cambia ninguna entrega hasta disponer del resultado de C1–C5. Los parámetros finales siguen siendo los CSV originales de v5, incluyendo sus limitaciones al separar koff/kdig.

## Si A3 no se acepta

Se conserva la entrega v5. `armar_v6.export` puede producir una copia nueva con manifiesto de origen; no sobrescribe carpetas existentes. No es necesario entrenar un modelo final.

## Si A3 se acepta

El notebook 02 guarda tres checkpoints finales. Para aplicar el corrector se necesitan los posteriores completos de las películas elegibles. El checkout actual tiene CSV con parámetros redondeados, pero no `pi` por película ni los JSON completos en `salidas/v5_completo`. **No basta reconstruir el posterior desde esos CSV y asumir que equivale exactamente al de la entrega.** Recupera la carpeta de ajustes completos del equipo o calcula un nuevo control declarado explícitamente.

Con los JSON originales disponibles, la siguiente operación CPU solo repite el paso E y no lee `bonds`:

```bash
export P1_DATOS=/ruta/a/Phage_tracking_kinetics_hackaton/public
python preparar_inferencia.py \
  --repo /ruta/a/Single_bond_kinetics \
  --data "$P1_DATOS" \
  --full-params /ruta/a/salidas/v5_completo \
  --out prepared_delivery
```

`--full-params` debe contener `data/params/<id>.json` y `test/params/<id>.json`, con `pi`, `D_anchor`, `off` (c), `sigma_D`, `kon_c`, `koff_kdig` y N. La rutina comunica los archivos que faltan. No usa los estados sintéticos ni los estados reales como entradas.

Para inferencia GPU, sube `prepared_delivery`, los resultados de Colab y una copia de la entrega v5 más sus metadatos al mismo entorno. Ejecuta `armar_v6.export` allí. La inferencia puede requerir espacio para los ZIP y CSV; no se descarga ni duplica automáticamente el dataset completo en el experimento de entrenamiento.

```python
from armar_v6 import export
from comun import read
export(
    repo='/ruta/al/repositorio_con_v5',
    data_root='/ruta/public',
    run=RUN_DIR,
    cfg=CFG,
    destination='/ruta/submission_v6_nueva',
    inference_prepared='/ruta/prepared_delivery',
    test_eligibility=None,
)
```

`test_eligibility` puede ser un JSON `{movie_id: probabilidad}`. Esa probabilidad debe ser la suma de las probabilidades de las condiciones elegibles, guardadas por un clasificador válido. El checkout solo guarda algunas probabilidades binarias; no permite reconstruir esta suma con rigor. Sin el JSON, test conserva v5. No se interpreta “probabilidad de N=6” como “probabilidad de ruido estándar”.

Una película sin posterior preparado vuelve a v5. Se aplica el control de cambio de media por condición antes de escribir la entrega. Todas las claves y rangos se verifican contra las posiciones originales; los dos CSV de constantes se copian byte a byte y se comprueba su hash. `model_by_movie.csv` explica los reemplazos y fallbacks.

## Qué enviar para analizar el resultado

El ZIP `resultados_para_analizar.zip` del notebook 02 contiene métricas, bootstrap, predicciones externas, mejores modelos, historiales y decisión. Conserva también la carpeta completa de Drive para reanudar: el ZIP compacto excluye `last.pt` y `last.previous.pt`.
