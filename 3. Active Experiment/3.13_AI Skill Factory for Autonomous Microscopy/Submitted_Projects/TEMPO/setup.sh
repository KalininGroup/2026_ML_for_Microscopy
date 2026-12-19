#!/bin/bash
# One-time setup of the SIMULATOR environment (only for live runs; offline replay/verification needs none of this).
#   ./setup.sh            both benchmark profiles (recommended)
#   ./setup.sh public     public main as inspected 2026-12-17 (MLM3 2286959 / EDMORE aaf8d5f)  -> upstream/public/
#   ./setup.sh pinned     historical benchmark of all V4/V5 evidence (MLM3 d6834ac / EDMORE 82263a1) -> upstream/
# Creates one venv (upstream/.venv) with the exact package versions of requirements-sim.txt.
set -eu
cd "$(dirname "$0")"
WHICH="${1:-both}"
PY="${PYTHON:-}"
if [[ -z "$PY" ]]; then for c in python3.13 python3.12 python3.11 python3; do command -v "$c" >/dev/null && { PY="$c"; break; }; done; fi
echo "using $($PY --version) ($PY)"
mkdir -p upstream/public
fetch(){  # owner repo commit dest
  local dest="$4"
  if [[ ! -e "$dest/.git" ]]; then git clone --no-checkout "https://github.com/$1/$2.git" "$dest"; fi
  git -C "$dest" fetch -q origin "$3" 2>/dev/null || git -C "$dest" fetch -q origin
  git -C "$dest" checkout -q --detach "$3"
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$3" ]] || { echo "Unexpected version in $dest"; exit 1; }
  echo "  $2 @ ${3:0:7} -> $dest"
}
if [[ "$WHICH" == "pinned" || "$WHICH" == "both" ]]; then
  fetch christophys MLM3_Challenges d6834ac13f300287f8173b1e04aa4e862eebc360 upstream/MLM3_Challenges
  fetch ben-mengz EDMORE 82263a15a1d7be477c970e7fa24680b154ec2aea upstream/EDMORE
fi
if [[ "$WHICH" == "public" || "$WHICH" == "both" ]]; then
  fetch christophys MLM3_Challenges 22869598d4662abd09d95ef509d1f6e68bbcf054 upstream/public/MLM3_Challenges
  fetch ben-mengz EDMORE aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae upstream/public/EDMORE
fi
WHEELS=$(ls upstream/public/EDMORE/vendor/talos-twin/wheels/*.whl 2>/dev/null || ls upstream/EDMORE/vendor/talos-twin/wheels/*.whl)
if [[ ! -x upstream/.venv/bin/python ]]; then "$PY" -m venv upstream/.venv; fi
upstream/.venv/bin/python -m pip install -q --upgrade pip
upstream/.venv/bin/python -m pip install -q -r requirements-sim.txt $WHEELS || {
  echo "Exact pins failed on this platform; installing the same packages unpinned (versions are recorded by FINAL_VERIFY.sh)";
  upstream/.venv/bin/python -m pip install -q numpy scipy scikit-image pillow websockets pyyaml numba opencv-python $WHEELS; }
echo
echo "Done. Simulator Python: upstream/.venv/bin/python (FINAL_VERIFY.sh and run.sh find it automatically)."
echo "Next:  ./FINAL_VERIFY.sh            offline checks"
echo "       ./FINAL_VERIFY.sh --sim      + development twin smoke test (seeds 1-3, public profile)"
