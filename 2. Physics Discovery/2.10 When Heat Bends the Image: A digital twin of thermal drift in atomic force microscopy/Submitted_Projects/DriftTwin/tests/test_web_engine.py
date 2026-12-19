"""The in-browser twin (web/engine.js) must reproduce the Python package on a noiseless run."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"

JS = r"""
const DT = require(process.argv[2]);
const D = JSON.parse(require('fs').readFileSync(process.argv[3]));
const G = JSON.parse(require('fs').readFileSync(process.argv[4]));
const sim = DT.simulate(D.cfg, G.programme, {noiseless: true});
const obs = DT.observe(sim, D.twin, {noiseless: true});
const c = DT.kalman(obs, D.twin), s = DT.sensreg(obs, D.twin.sensreg_W, []), h = DT.heathist(obs, D.twin.heathist_W, D.twin.heathist_taus), w = DT.heathistW(obs, D.twin.heathist_W, D.twin.heathist_taus, D.twin.heathist_q);
const pick = (a) => G.k.map(k => a[k]);
console.log(JSON.stringify({d: [0,1,2].map(i => pick(sim.d[i])), H: pick(sim.sensors.H), B1: pick(sim.sensors.B1),
  c_twin: [0,1,2].map(i => pick(c[i])), c_sensreg: [0,1,2].map(i => pick(s[i])), c_heathist: [0,1,2].map(i => pick(h[i])), c_heathist_w: [0,1,2].map(i => pick(w[i]))}));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_js_engine_matches_python(tmp_path):
    if not (WEB / "golden.json").exists():
        from drifttwin.export_web import main
        main()
    f = tmp_path / "run.js"; f.write_text(JS)
    out = subprocess.run(["node", str(f), str(WEB / "engine.js"), str(WEB / "twin_data.json"), str(WEB / "golden.json")],
                         capture_output=True, text=True, check=True).stdout
    js = json.loads(out); g = json.loads((WEB / "golden.json").read_text())
    assert np.allclose(js["H"], g["H"], atol=0.11)            # 0.1 C quantisation can flip at a boundary
    assert np.allclose(js["B1"], g["B1"], atol=0.011)
    assert np.allclose(js["d"], g["d"], atol=0.05)             # nm
    assert np.allclose(js["c_sensreg"], g["c_sensreg"], atol=0.5)
    assert np.allclose(js["c_twin"], g["c_twin"], atol=0.5)
    assert np.allclose(js["c_heathist"], g["c_heathist"], atol=0.5)
    assert np.allclose(js["c_heathist_w"], g["c_heathist_w"], atol=0.5)
