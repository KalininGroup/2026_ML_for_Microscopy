#!/usr/bin/env bash
# Demo del estado actual del proyecto (retos oficial MLM3 / titan_column_L1).
#
#   ./scripts/demo.sh              # demo completa, ~4 min
#   DEMO_FAST=1 ./scripts/demo.sh  # demo corta, ~1 min (usa artefactos cacheados)
#
# Requisitos: entorno ya preparado (./scripts/setup.sh) y las 37 imagenes de
# outputs/run_L1_seed3 (si faltan, la demo las adquiere: +40 s).
#
# La demo NO ejecuta el ajuste completo: una iteracion del ajuste directo tarda
# ~30 min con la maquina saturada y el estado actual del solver es degenerado
# (ver docs/DEMO.md).  Lo que si se demuestra en vivo es: cumplimiento de las
# reglas, diseno y CRB, adquisicion real por la API publica, observables,
# puntuacion con el scorer oficial, el camino contra el servidor de evaluacion
# y el diagnostico que localiza el fallo real del solver.
set -uo pipefail

SOLUTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${SOLUTION_DIR}"

OUT="outputs/demo"
RUN="outputs/run_L1_seed3"
PORT="${DEMO_PORT:-8795}"
SERVER_SEED="${DEMO_SEED:-777}"
FAST="${DEMO_FAST:-0}"

mkdir -p "${OUT}"

if [[ ! -f .venv/bin/python ]]; then
    echo "Falta el entorno: ejecuta './scripts/setup.sh'" >&2
    exit 1
fi
# shellcheck disable=SC1091
source activate.sh

START=$(date +%s)
step() {
    echo
    echo "════════════════════════════════════════════════════════════════"
    echo "  $*"
    echo "════════════════════════════════════════════════════════════════"
}
elapsed() { echo "  [+$(( $(date +%s) - START )) s]"; }

# ---------------------------------------------------------------- 0. cabecera
step "0 · Identidad del proyecto"
echo "  repositorio : https://github.com/fznumber/automatic_alignment"
echo "  reto        : titan_column_L1 (MLM3 Challenges) — nivel L1, 18 parámetros"
echo "  commit      : $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "  MLM3        : $(git -C "${MLM3_CHALLENGES}" rev-parse --short HEAD 2>/dev/null || echo '?')"
echo "  EDMORE      : $(git -C "${EDMORE}" rev-parse --short HEAD 2>/dev/null || echo '?')"

# ------------------------------------------------------------- 1. entorno
step "1 · Entorno y dependencias fijadas"
python check_env.py | sed 's/^/  /'
elapsed

# -------------------------------------------------------- 2. cumplimiento
step "2 · Cumplimiento de las reglas (auditoría automática)"
python -m pytest tests/test_compliance.py -q 2>&1 | tail -3 | sed 's/^/  /'
echo "  (49 comprobaciones: verdad oculta, superficie pública de llamadas,"
echo "   modelo propio, presupuesto, esquema de entrega, identidad del servidor)"
elapsed

# ------------------------------------------------------------- 3. diseño
step "3 · Diseño experimental y CRB del organizador"
if [[ "${FAST}" == "1" && -f artifacts/fisher_L1.json ]]; then
    python - <<'PY'
import json
d = json.load(open("artifacts/fisher_L1.json"))
a = d.get("analyses", {}).get("rich", d)
print("  (artefacto cacheado)")
print(f"  ajustes: {a['n_settings']}   parámetros: {len(a['rows'])}   "
      f"veredictos: {a['rows'][0] and ''}", end="")
from collections import Counter
print(dict(Counter(r["verdict"] for r in a["rows"])))
print(f"  CRB/sigma max: {max(float(r['ratio']) for r in a['rows']):.4f}")
PY
else
    python design.py --level L1 --fisher 2>&1 | grep -vE "^[0-9]+/18" | sed 's/^/  /'
fi
elapsed

# --------------------------------------------------------- 4. adquisición
step "4 · Adquisición real (API pública del oráculo)"
if [[ ! -f "${RUN}/manifest.json" ]]; then
    echo "  no hay run: adquiriendo 37 imágenes (40 s)"
    python acquire.py --plan outputs/design_L1_rich.json --output "${RUN}" --seed 3 --quiet \
        2>&1 | tail -2 | sed 's/^/  /'
else
    echo "  run existente: ${RUN}"
fi
python - <<'PY'
import json
m = json.load(open("outputs/run_L1_seed3/manifest.json"))
print(f"  nivel={m['level']}  semilla={m.get('seed')}  backend={m.get('backend')}")
print(f"  imágenes={len(m['images'])}  estado={m['status']}  "
      f"adquisiciones del oráculo={m['images'][-1]['oracle_acquisitions'] if m['images'] else 0}")
print(f"  presupuesto oficial=3000  usado={len(m['images'])}  "
      f"({100*len(m['images'])/3000:.1f} %)")
PY
elapsed

# --------------------------------------------------------- 5. observables
step "5 · Observables extraídos de las imágenes (sin usar la verdad)"
python measure.py --run "${RUN}" --output "${OUT}/observables_L1_seed3.json" 2>&1 | tail -3 | sed 's/^/  /'
elapsed

# --------------------------------------------------------------- 6. scorer
step "6 · Puntuación con el scorer oficial"
python -m mlm3.column_oracle.score artifacts/submission_L1_seed3.json 2>&1 | tail -3 | sed 's/^/  /'
echo "  baseline nominal de la misma semilla: total 0.4076"
python - <<'PY'
import json
from pathlib import Path
for path in sorted(Path("artifacts").glob("*baseline*summary*.json")):
    try:
        d = json.loads(path.read_text())
    except Exception:
        continue
    model = d.get("model_stage") or {}
    direct = d.get("direct_stage", {}).get("one_iteration_run") or {}
    print(f"  línea base limpia actual [{path.name}]:")
    if model.get("accuracy") is not None:
        print(f"      etapa de modelo : accuracy={model['accuracy']:.4f} "
              f"total={model.get('total_at_floor_0_4', float('nan')):.4f} "
              f"degenerada={model.get('degenerate_fit')}")
    if direct.get("accuracy") is not None:
        print(f"      1 iter. directa : accuracy={direct['accuracy']:.4f} "
              f"total={direct.get('total_at_floor_0_4', float('nan')):.4f}")
PY
elapsed

# -------------------------------------------------------- 7. diagnóstico
step "7 · Diagnóstico: dónde está el fallo real"
if [[ "${FAST}" == "1" && -f "${OUT}/objective_costs.json" ]]; then
    echo "  (costes cacheados en ${OUT}/objective_costs.json)"
    python - <<'PY'
import json
for k, v in json.load(open("outputs/demo/objective_costs.json")).items():
    print(f"  {k:28s} coste datos = {v['data_cost']:.6g}")
PY
else
    echo "  Cada caso simula 37 imágenes con el modelo público: ~35 s por caso,"
    echo "  ~70 s en total.  NO es un cuelgue: es la parte lenta de la demo."
    if ! python research/diagnose_objective.py --seeds 1 --cases archived,clean \
        --json "${OUT}/objective_costs.json" 2>&1 | sed 's/^/  /'; then
        echo "  AVISO: el diagnóstico falló; se muestran los costes cacheados."
        [[ -f "${OUT}/objective_costs.json" ]] && python - <<'PY'
import json
for k, v in json.load(open("outputs/demo/objective_costs.json")).items():
    print(f"  {k:28s} coste datos = {v['data_cost']:.6g}")
PY
    fi
    echo "  (el caso 'nominal' se omite por tiempo: su coste es ~1.2e7, 5 órdenes mayor)"
fi
elapsed

# -------------------------------------------------------------- 8. figuras
step "8 · Figuras e informe HTML"
python research/make_demo_figures.py --outdir "${OUT}" 2>&1 | sed 's/^/  /'
python scripts/make_report.py 2>&1 | sed 's/^/  /'
echo "  Para proyectar: outputs/demo/REPORTE.html  (un solo fichero, imágenes dentro)"
elapsed

# ------------------------------------------------- 9. servidor de evaluación
step "9 · Camino contra el servidor de evaluación (semilla secreta simulada)"
python -m mlm3.column_oracle.server --level L1 --seed "${SERVER_SEED}" --budget 3000 \
    --port "${PORT}" > "${OUT}/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill ${SERVER_PID} 2>/dev/null' EXIT
for _ in $(seq 1 20); do
    sleep 0.5
    curl -s "http://127.0.0.1:${PORT}/info" >/dev/null 2>&1 && break
done
echo "  servidor oficial arrancado (semilla ${SERVER_SEED}, puerto ${PORT})"
echo -n "  semilla leída del servidor: "
python acquire.py --plan outputs/design_L1_rich.json --backend server \
    --host 127.0.0.1 --port "${PORT}" --print-identity
python acquire.py --plan outputs/design_L1_rich.json --backend server \
    --host 127.0.0.1 --port "${PORT}" --limit-settings 2 \
    --output "${OUT}/run_server" --quiet 2>&1 | tail -2 | sed 's/^/  /'
python - <<'PY'
import json
m = json.load(open("outputs/demo/run_server/manifest.json"))
print(f"  manifest: seed={m['seed']}  server_info={m['server_info']}")
PY
kill ${SERVER_PID} 2>/dev/null
trap - EXIT
elapsed

# ------------------------------------------------------------- 10. cierre
step "10 · Estado y retos abiertos"
cat <<'EOF'
  HECHO y VERIFICADO
    · Cumplimiento del reto oficial auditado automáticamente (49 checks en CI).
    · Diseño de 37 ajustes = el del organizador; los 18 parámetros son 'well'.
    · Adquisición real por la API pública: 37 de 3000 adquisiciones.
    · Observables extraídos de imágenes reales; entrega con el esquema oficial.
    · Diagnóstico: con los MISMOS datos, el θ archivado (0.538) domina al actual
      por un factor ~2400 en coste → el fallo está en el solver, no en los datos.

  PENDIENTE (orden de ataque)
    R0  Gate: la línea base limpia debe batir al nominal (0.3662) — hoy es 0.215.
    R1  Localizar el bug: etapa de modelo vs punto de partida (2 experimentos).
    R2  Coste: bajar el ajuste a ≤5 min/semilla (hoy >25 min/iteración).
    R3  Búsqueda global con holdout (P2) — sólo si R1 no lo resuelve.
    R4  Incertidumbre por familia y validación en reserva (P4–P5).

  RETOS PROPONENTES PARA EL EQUIPO (con puerta medible)
    · Reto 1:Reproducir 0.538 desde cero con una sola orden (sin selección manual).
    · Reto 2: Bajar el ajuste directo a ≤5 min/semilla sin perder exactitud.
    · Reto 3: Un solver global (prior starts + holdout) que acierte la cuenca
               en ≥80 % de 50 casos sintéticos del modelo público.
    · Reto 4: Medidas baratas que batan al CRB de 5 observables (spot sin
               muestra, HT ±20 V, registro subpíxel) — sólo si R1 no basta.
    · Reto 5: Sigma por familia validado en reserva, con mejora del interval
               score retained sobre el suelo global 0.4·σ_prior.
EOF
echo
echo "  Demo completada en $(( $(date +%s) - START )) s.  Figuras en ${OUT}/"
