# Experimento 03: corrector BiGRU de v5 — separado de la solución principal

La solución principal es la versión de `main`, en `../v6_hmm/`. El README de la raíz, `summary/`, `lps_depletion_hmm/` y las demás carpetas de main se mantienen sin modificaciones.

Esta carpeta se llamaba `v6_corrector/` y ahora se llama `experimento_03_corrector_bigru/`. El nombre «v6» que aparece en el protocolo y los archivos históricos es el nombre interno del corrector de v5; **no se refiere al HMM v6 de main**.

## Estado del experimento

- Entrenamiento con estados sintéticos; bonds reales solo para evaluación.
- Control v5 reconstruido: 55,772 %; corrector A3: 55,890 %.
- A3 no se adoptó: la mejora de 0,117 puntos no alcanzó el mínimo fijado y disminuyó el reconocimiento de seis enlaces en dos películas.
- Este experimento no reemplaza la entrega principal ni modifica sus constantes.

Se conservan los mismos archivos de código, protocolo, notebooks, datos preparados y paquetes. Solo cambió la ubicación. Los ZIP siguen en `artifacts/` y conservan sus hashes; el nombre de la carpeta de Drive `hackaton_v6` y los RUN_ID históricos se conservan para poder revisar y reanudar las ejecuciones existentes.

Las rutas absolutas o referencias a `v6_corrector` dentro de informes y salidas antiguas documentan la ejecución original. Para abrir archivos locales actuales, utiliza `experimento_03_corrector_bigru/`. El código utiliza rutas relativas a su propia carpeta; sigue siendo una carpeta directamente bajo la raíz del repositorio.

El README y el protocolo originales se conservan sin editar para mantener su registro previo al entrenamiento. El cambio de ubicación queda pendiente de commit en tu rama; no se modifica ni se publica main.
