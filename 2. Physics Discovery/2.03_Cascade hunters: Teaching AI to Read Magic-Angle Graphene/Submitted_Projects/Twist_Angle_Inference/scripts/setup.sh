#!/usr/bin/env bash
# One-time setup. macOS needs Python >= 3.10; the system python is 3.9, so we use uv's own.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || { echo "installing uv..."; brew install uv; }
uv venv --python 3.12 .venv
VIRTUAL_ENV="$PWD/.venv" uv pip install -e ".[dev]"

# ~300 MB dataset -> ~/.cache/huggingface. The test split was replaced on 15 Dec 2026:
# if you have an older cache, delete it first or you will fit the wrong ids.
./.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
print(snapshot_download("omniscale-ai/cascade-hunters", repo_type="dataset", max_workers=8))
PY

echo
echo "done. check with:  ./.venv/bin/python -m pytest -q"
