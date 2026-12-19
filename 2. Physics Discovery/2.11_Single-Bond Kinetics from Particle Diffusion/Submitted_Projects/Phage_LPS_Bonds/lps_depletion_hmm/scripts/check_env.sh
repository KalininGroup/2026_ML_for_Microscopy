#!/usr/bin/env bash
# Check that the hackathon-microscopia environment is healthy for problem 2.11.
#   bash scripts/check_env.sh
set -uo pipefail

echo "== Interpreter =="
# Resolves $ENV_PY wherever conda is installed; prints its own error and fails if it cannot.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env_python.sh" || exit 1
"$ENV_PY" -c "import sys; print(sys.version)"
echo "path: $ENV_PY"

echo
echo "== Packages =="
"$ENV_PY" - <<'PY'
import importlib
import importlib.metadata as md
import importlib.util as iu

# What the pipeline needs: tables, numerics, fitting, plotting.
REQUIRED = ["numpy", "scipy", "pandas", "pyarrow", "matplotlib", "numba"]
# Useful for specific parts of the plan (HMM training, ML segmenters, tracking utilities).
OPTIONAL = ["torch", "scikit-learn", "statsmodels", "lmfit", "optuna", "trackpy", "joblib",
            "tqdm", "seaborn", "plotly", "dask"]
# Not in the environment; absence is expected. See docs/05-environment.md before installing.
MISSING_OK = ["hmmlearn", "pomegranate", "ruptures", "andi-datasets", "pymc", "emcee"]

IMPORT_NAME = {"scikit-learn": "sklearn", "andi-datasets": "andi_datasets"}

def report(names, label, *, load=False):
    print(f"-- {label} --")
    bad = []
    for n in names:
        mod = IMPORT_NAME.get(n, n)
        if iu.find_spec(mod):
            if load:
                try:
                    importlib.import_module(mod)
                except Exception as exc:
                    print(f"  FAILED  {n}: {exc}")
                    bad.append(n)
                    continue
            try:
                v = md.version(n)
            except Exception:
                v = "?"
            print(f"  OK      {n:<16} {v}")
        else:
            print(f"  MISSING {n}")
            bad.append(n)
    return bad

missing = report(REQUIRED, "required", load=True)
report(OPTIONAL, "optional, discovery only")
report(MISSING_OK, "nice-to-have (absence is expected, see docs/05-environment.md)")

if missing:
    print(f"\nMISSING required packages: {', '.join(missing)}")
    raise SystemExit(1)
print("\nRequired package imports OK.")
PY
STATUS=$?

echo
echo "== Project package =="
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHONPATH="$REPO_ROOT/src" "$ENV_PY" -c "import bondkin; print('bondkin', bondkin.__version__, '| data root:', bondkin.DATA_ROOT)" \
  || { echo "bondkin does not import"; STATUS=1; }

echo
echo "== GPU (informational; only an ML segmenter would use it) =="
"$ENV_PY" -c "
import torch
print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '| devices:', torch.cuda.device_count())
" 2>/dev/null || echo "torch not available"

echo
echo "== Data =="
DATA="$REPO_ROOT/data/raw/Phage_tracking_kinetics_hackaton/public"
if [[ -d "$DATA" ]]; then
  du -sh "$DATA"
  echo "For integrity run: bash scripts/download_data.sh --verify"
else
  echo "Problem 2.11 data not extracted. Run: bash scripts/download_data.sh"
  STATUS=1
fi

exit $STATUS
