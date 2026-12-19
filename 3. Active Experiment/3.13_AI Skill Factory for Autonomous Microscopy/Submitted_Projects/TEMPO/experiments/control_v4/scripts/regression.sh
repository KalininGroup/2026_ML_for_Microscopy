#!/bin/bash
set -eo pipefail
python3 - <<'PY'
import json,hashlib,pathlib
for p,v in json.load(open('experiments/configurations/regression_lock.json')).items():
 assert hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()==v,p
PY
run(){ bash experiments/scripts/session.sh "$@"; }
run reg_h0 original 41 60 h
run reg_h1 candidates/height/E2 41 60 h
run reg_a1 candidates/aperture/median 41 60 a
run reg_a0 original 41 60 a
run reg_f0 original 41 60 f
run reg_f1 candidates/autofocus/adaptive 41 60 f
