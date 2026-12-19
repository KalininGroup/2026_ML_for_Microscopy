#!/usr/bin/env bash
# Afternoon 17 Dec, sequential (one CPU-heavy job at a time). Run detached:
#   nohup caffeinate -i bash scripts/afternoon_v11.sh > results/v1.1/afternoon.log 2>&1 &
# A  closed-set physics-only, 30 exact TEST cases, LJ-only (post-hoc v1.1), no API
# B  v1.0 worktree ../hrafm-v10: 13 dev cases (dev_extra_cases.csv), cap $1.50 -> dev_calib_v10;
#    confidence_signals on night_A1_dev_v23 + dev_calib_v10 (dev only); dev fit applied unchanged to night_A2_test
# C  this folder (v1.1): agent on the 15 TOAT-family exact TEST cases, --lj-only --bridged --generator, cap $1.00
#    (post-hoc AND informed)
# Caps: Guard daily cap = today's ledger spend + stage cap (the Guard reserves worst case before each call),
# plus a watchdog that kills the stage at cap - MARGIN. One ledger for both folders (HRAFM_LEDGER).
set -u
MAIN="$(cd "$(dirname "$0")/.." && pwd)"
WT="$(cd "$MAIN/.." && pwd)/hrafm-v10"
export HRAFM_LEDGER="$MAIN/results/ledger.db"
MARGIN=0.05
FILTER='^FileRead\|XYZ dim\|Reading DONE'
cd "$MAIN"
[ "$(git branch --show-current)" = v1.1 ] || { echo "not on v1.1 - abort"; exit 1; }

today() { python -c "import sys; sys.path.insert(0,'src'); from hrafm.cost_guard import Ledger; print(Ledger().used_today())"; }
maxid() { sqlite3 "$HRAFM_LEDGER" "select coalesce(max(id),0) from spend"; }
spent() { sqlite3 "$HRAFM_LEDGER" "select round(coalesce(sum(coalesce(actual,reserved)),0),4) from spend where id > $1 and status!='released'"; }

paid() {  # paid <cap> <dir> run_eval args...
  local cap=$1 dir=$2; shift 2
  local start; start=$(maxid)
  export HRAFM_DAILY_CAP_USD=$(python -c "print($(today) + $cap)")
  echo "--- dry run $(date +%T)"
  (cd "$dir" && python -u scripts/run_eval.py "$@" --dry-run 2>&1 | grep --line-buffered -v "$FILTER")
  echo "--- paid run $(date +%T) | cap \$$cap | guard daily cap \$$HRAFM_DAILY_CAP_USD"
  (cd "$dir" && python -u scripts/run_eval.py "$@" 2>&1 | grep --line-buffered -v "$FILTER") &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if awk -v s="$(spent $start)" -v c="$cap" -v m=$MARGIN 'BEGIN{exit !(s >= c - m)}'; then
      echo "CAP REACHED \$$(spent $start) >= \$$cap - $MARGIN, stopping"; pkill -f "scripts/run_eval.py"; kill $pid; break
    fi
    sleep 20
  done
  wait $pid
  echo "--- stage spend \$$(spent $start)"
}

echo "=== START $(date) | v1.1 $(git rev-parse --short HEAD) | worktree $(git -C "$WT" rev-parse --short HEAD)"

echo "=== STAGE A start $(date +%T)"
python -u scripts/closed_set_test_lj.py 2>&1 | grep -v "$FILTER"
echo "=== STAGE A done rc=${PIPESTATUS[0]} $(date +%T)"

echo "=== STAGE B start $(date +%T)"
paid 1.50 "$WT" --predictor agent --generator --input png --cases references/dev_extra_cases.csv \
  --split dev --kinds exact --name dev_calib_v10
(cd "$WT" && python scripts/confidence_signals.py "$MAIN/results/eval/night_A1_dev_v23" results/eval/dev_calib_v10 \
  --out results/dev_calibration)
mkdir -p results/v1.1/dev_calibration results/eval/dev_calib_v10
cp "$WT"/results/dev_calibration/* results/v1.1/dev_calibration/
cp "$WT"/results/eval/dev_calib_v10/{predictions.jsonl,per_case.csv,summary.md,summary.json} results/eval/dev_calib_v10/ 2>/dev/null
python scripts/apply_dev_calibration.py results/v1.1/dev_calibration/auroc_platt.json \
  --test results/eval/night_A2_test --out results/v1.1/calibration_test
echo "=== STAGE B done $(date +%T)"

echo "=== STAGE C start $(date +%T)"
python - <<'EOF'
import csv
rows = [r for r in csv.DictReader(open("results/eval/night_A2_cases.csv"))
        if r["ref_kind"] == "exact" and r["folder"] in ("TOAT_exp", "TOAT-Cl-2Br") and r["split"] == "test"]
assert len(rows) == 15, len(rows)
with open("results/v1.1/toat_test_cases.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
EOF
paid 1.00 "$MAIN" --predictor agent --generator --input png --lj-only --bridged \
  --cases results/v1.1/toat_test_cases.csv --split test --kinds exact --name v11_toat_test
echo "=== STAGE C done $(date +%T)"
echo "=== ALL DONE $(date)"
