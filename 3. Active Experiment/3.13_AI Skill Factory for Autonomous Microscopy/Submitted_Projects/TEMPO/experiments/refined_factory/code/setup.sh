#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p experiments upstream
fetch_snapshot(){
  local dest="upstream/$2"
  if [[ ! -e "$dest" ]]; then
    git clone --no-checkout "https://github.com/$1/$2.git" "$dest"
    git -C "$dest" checkout --detach "$3"
  fi
  [[ "$(git -C "$dest" rev-parse HEAD)" == "$3" ]] || { echo "Unexpected version in $dest"; exit 1; }
}
fetch_snapshot christophys MLM3_Challenges d6834ac13f300287f8173b1e04aa4e862eebc360
fetch_snapshot ben-mengz EDMORE 82263a15a1d7be477c970e7fa24680b154ec2aea
python3.13 -m venv upstream/MLM3_Challenges/.venv
source env.sh
python -m pip install -r "$repo/requirements.txt" "$EDMORE"/vendor/talos-twin/wheels/*.whl
# No local model required
