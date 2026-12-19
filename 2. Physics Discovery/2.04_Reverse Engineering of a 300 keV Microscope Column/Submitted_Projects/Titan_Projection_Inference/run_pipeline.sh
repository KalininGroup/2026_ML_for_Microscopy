#!/usr/bin/env bash
# Pipeline completo del reto "reverse engineering of the microscope column".
#
#   ./run_pipeline.sh [NIVEL] [SEMILLA] [BACKEND]
#
#   NIVEL    L1 (por defecto), L2 o L3
#   SEMILLA  semilla de practica (por defecto 3); con BACKEND=server la
#            semilla la pone el servidor de evaluacion y se lee de su
#            llamada publica info()
#   BACKEND  local (por defecto) o server
#
# Protocolo (16-dic): el coste directo no es un proxy utilizable de la
# accuracy (Spearman -0,107 con 128 muestras), asi que un candidato no se
# puede *seleccionar* por su coste, pero si se puede *combinar*.  Se lanzan
# varias corridas independientes -- con distinto operador de extraccion, de
# observables y de semillas de calibracion -- y se entrega la mediana
# componente a componente.  Ninguno de los pasos lee la verdad oculta.
#
# El conjunto de miembros es el que valido el gate en tres semillas
# (docs/INFORME_ANALISIS_Y_HALLAZGOS.md §6.18-§6.22):
#
#   1. tres miembros de modelo (ensemble:core, fast:core, fast:full);
#   2. una continuacion del miembro ensemble:core con dos iteraciones mas
#      -- el eje de diversidad por presupuesto de iteraciones.  En la semilla
#      3 esa continuacion es el mejor miembro de modelo (0,4519 y sale de la
#      caja del prior: max|dev| 1,991 frente a 2,500).
#
# Se midieron cinco reglas de produccion sobre las tres semillas; la
# adoptada es la que gana en el leave-one-seed-out (en los tres folds) y en
# la media (0,4615 frente a 0,4274 del nominal):
#
#   4 modelos (esta)          media 0,4615  peor semilla 0,3775  semilla 3: 0,5777
#   + miembro directo         media 0,4554  peor semilla 0,3775  semilla 3: 0,5596
#   3 modelos + directo       media 0,4594  peor semilla 0,3740  semilla 3: 0,5643
#
# El miembro directo (descenso directo con recorte a 3 sigma) es el mejor
# estimador individual medido --0,4991 en la semilla 3-- pero **no entra en la
# mediana de produccion**: al anadirlo, la mediana pasa de 5 a 4 elementos, y
# con un numero par la mediana es el promedio de los dos valores centrales en
# lugar de un estadistico de orden, y el resultado cae.  Se conserva como
# capacidad de diagnostico (`fit.py --direct --residual-clip 3`).
#
# Todo lo que se escribe va a outputs/.
set -euo pipefail

LEVEL=${1:-L1}
SEED=${2:-3}
BACKEND=${3:-local}
OUT=outputs
HOST=${MLM3_HOST:-127.0.0.1}
PORT=${MLM3_PORT:-8790}
ITER=${FIT_ITERATIONS:-4}
WORKERS=${FIT_WORKERS:-12}
CONT_ITER=${FIT_CONT_ITERATIONS:-2}
DIRECT_ITER=${FIT_DIRECT_ITERATIONS:-8}
DIRECT_CLIP=${FIT_DIRECT_CLIP:-3}
# Miembros del ensemble: <documento>:<observables>:<semillas>:<calibracion>[:<iteraciones>].
# La calibración NO sigue al documento a propósito: en la semilla de práctica 3
# el par desalineado (documento ensemble_12, calibración fast_single) da
# accuracy 0,4098, mientras que el par coherente da 0,1873 con el coste más
# bajo. Ver docs/INFORME_ANALISIS_Y_HALLAZGOS.md §6.15.
#
# Los miembros `ensemble:full` y `ensemble:core:2` que estaban antes se
# quitaron: son members malo de forma systematica (0,2268 y 0,1620) y uno
# solo member malo le cuesta ~0,05 de total a la mediana (§6.20).
MEMBERS=${FIT_MEMBERS:-"ensemble:core:3:fast fast:core:3:fast fast:full:3:fast"}
CONT_MEMBER=${FIT_CONT_MEMBER:-"ensemble:core:3:fast:${CONT_ITER}"}

if [ ! -f .venv/bin/python ]; then
    echo "Falta el entorno: ejecuta './scripts/setup.sh'" >&2
    exit 1
fi
# shellcheck disable=SC1091
source activate.sh

echo "== 1/7 diseño experimental (37 configuraciones, CRB del organizador)"
python design.py --level "${LEVEL}" --fisher

if [ "${BACKEND}" = "server" ]; then
    # La semilla secreta no la conoce la solucion: la publica el servidor en
    # info().  Sin esta lectura, los nombres de fichero y el JSON de entrega
    # quedarian etiquetados con la semilla equivocada.
    SEED=$(python acquire.py --plan "${OUT}/design_${LEVEL}_rich.json" \
        --backend server --host "${HOST}" --port "${PORT}" --print-identity)
    echo "Servidor de evaluacion: nivel ${LEVEL}, semilla ${SEED}"
fi

RUN="${OUT}/run_${LEVEL}_seed${SEED}"
FAST_DOC="${OUT}/observables_fast_${LEVEL}_seed${SEED}.json"
ENS_DOC="${OUT}/observables_ensemble_${LEVEL}_seed${SEED}.json"
MEMDIR="${OUT}/ensemble_${LEVEL}_seed${SEED}"

echo "== 2/7 adquisición"
if [ "${BACKEND}" = "server" ]; then
    python acquire.py --plan "${OUT}/design_${LEVEL}_rich.json" \
        --output "${RUN}" --backend server --host "${HOST}" --port "${PORT}"
else
    python acquire.py --plan "${OUT}/design_${LEVEL}_rich.json" \
        --output "${RUN}" --seed "${SEED}"
fi

echo "== 3/7 observables con los dos operadores de extracción"
# El ensemble de 12 variantes cuesta ~24 s para las 37 imágenes y es el que
# reproduce bit a bit el documento histórico; el rápido cuesta ~2 s.  Se
# necesitan los dos porque la diversidad entre miembros es la que hace
# funcionar la mediana.
python measure.py --run "${RUN}" --output "${FAST_DOC}"
python measure.py --run "${RUN}" --output "${ENS_DOC}" --ensemble

echo "== 4/7 miembros independientes del ensemble (ajuste por modelo)"
MEMBER_ARGS=()
for spec in ${MEMBERS}; do
    MEMBER_ARGS+=(--member "${spec}")
done
python ensemble_members.py \
    --run "${RUN}" \
    --fast-doc "${FAST_DOC}" \
    --ensemble-doc "${ENS_DOC}" \
    --outdir "${MEMDIR}" \
    "${MEMBER_ARGS[@]}" \
    --iterations "${ITER}" --workers "${WORKERS}" --quiet

member_file() {
    # Mismo nombre que escribe ensemble_members.py para una spec dada.
    local op obs n cal it tag
    IFS=: read -r op obs n cal it <<< "$1"
    tag="${op}_${obs}_s${n}_cal${cal:-fast}"
    if [ -n "${it}" ]; then
        tag="${tag}_it${it}"
    fi
    echo "${MEMDIR}/fit_${tag}.json"
}

# Solo los miembros de esta corrida: la carpeta puede contener fits de
# experimentos anteriores que no deben entrar en la mediana.
MEMBER_FILES=()
for spec in ${MEMBERS} ${CONT_MEMBER}; do
    MEMBER_FILES+=("$(member_file "${spec}")")
done

CORE_MEMBER="${MEMDIR}/fit_ensemble_core_s3_calfast.json"

echo "== 5/7 continuación del miembro ensemble:core con ${CONT_ITER} iteraciones más"
# Un presupuesto de iteraciones distinto lleva a otro punto: es un eje de
# diversidad que el gate usó y que antes el pipeline no podía expresar.
python ensemble_members.py \
    --run "${RUN}" \
    --fast-doc "${FAST_DOC}" \
    --ensemble-doc "${ENS_DOC}" \
    --outdir "${MEMDIR}" \
    --member "${CONT_MEMBER}" \
    --start-from "${CORE_MEMBER}" \
    --iterations "${CONT_ITER}" --workers "${WORKERS}" --quiet

echo "== 6/7 mediana componente a componente de los miembros"
# --shrink-target 0.8 contrae la estimación hacia el nominal: el ajuste por
# modelo sobre-dispara, así que sin esta corrección el protocolo es PEOR que
# responder el nominal (medido en 3 semillas de práctica).  El valor viene de
# la meseta plana de la curva (0,4-0,95) y está congelado; ver
# docs/INFORME_ANALISIS_Y_HALLAZGOS.md §6.18.
python aggregate_candidates.py "${MEMBER_FILES[@]}" \
    --output "${OUT}/fit_median_${LEVEL}_seed${SEED}.json" \
    --floor "${FIT_FLOOR:-0.5}" \
    --min-steps 1 \
    --shrink-target "${FIT_SHRINK:-0.8}"

echo "== 7/7 envío"
# El mapa de identificabilidad con nuestros observables solo existe para L1;
# en L2/L3 submit.py usa los veredictos Fisher del diseño del organizador.
IDENT_ARGS=()
IDENT_MAP="submissions/titan-l1/identifiability_${LEVEL}.json"
if [ -f "${IDENT_MAP}" ]; then
    IDENT_ARGS=(--identifiability "${IDENT_MAP}")
fi
python submit.py "${OUT}/fit_median_${LEVEL}_seed${SEED}.json" \
    --out "${OUT}/submission_${LEVEL}_seed${SEED}.json" --floor "${FIT_FLOOR:-0.5}" \
    --team "${TEAM:-Tilcayos}" \
    ${IDENT_ARGS[@]+"${IDENT_ARGS[@]}"}

echo
echo "Listo: ${OUT}/submission_${LEVEL}_seed${SEED}.json"
