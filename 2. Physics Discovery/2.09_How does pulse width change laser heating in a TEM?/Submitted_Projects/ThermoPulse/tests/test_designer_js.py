"""Golden tests: the designer page's JavaScript calculations against the Python solver.

Extracts the <script id="calc"> block from designer/template.html, injects designer/design_data.json, runs it in
Node.js and compares with the golden values the Python solver wrote into design_data.json (run_all.py).
Skipped if Node.js is not installed."""
import json
import os
import re
import shutil
import subprocess

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DESIGNER = os.path.join(HERE, "designer")
NODE = shutil.which("node")

PROBE = r"""
const out={};
const G=D.golden;
S.sub="MoSe2";
for(const obs of ["mean","centre"]){S.obs=obs;
  out[obs]={end:{},mp:matchedPeak(300e-6)[0],me:{},cwf:{},zero:endRise(hNom(),0,300e-6),
            refEqual:matchedPeak(REF.w)[0],refExp:matchedExposure(REF.w,1.0).P};
  for(const w of [3e-4,1e-3,1e-2]) out[obs].end[String(w)]=D.T0+endRise(hNom(),9.2,w);
  for(const ea of [0.5,1,1.5,2,2.5]) out[obs].me[String(ea)]=matchedExposure(300e-6,ea).P;
  for(const w of [3e-4,1e-2]) out[obs].cwf[String(w)]=cwFraction(w);
}
S.obs="mean";out.beyond=matchedExposure(1e-5,0.5).status;
S.sub="graphene";out.gr10=D.T0+endRise(hNom(),9.2,1e-2);
console.log(JSON.stringify(out));
"""


def run_js():
    tpl = open(os.path.join(DESIGNER, "template.html"), encoding="utf-8").read()
    calc = re.search(r'<script id="calc">(.*?)</script>', tpl, re.S).group(1)
    data = open(os.path.join(DESIGNER, "design_data.json"), encoding="utf-8").read()
    js = calc.replace("/*__DESIGN_DATA__*/null", data) + PROBE
    out = subprocess.run([NODE, "-"], input=js, capture_output=True, text=True, check=True, cwd=HERE)
    return json.loads(out.stdout), json.loads(data)


@pytest.mark.skipif(NODE is None, reason="Node.js not installed")
def test_designer_matches_python():
    js, data = run_js()
    g = data["golden"]
    py_end = {"0.0003": g["end_T_9p2mW"]["0.0003"], "0.001": g["end_T_9p2mW"]["0.001"], "0.01": g["end_T_9p2mW"]["0.01"]}
    for obs in ("mean", "centre"):
        for w in ("0.0003", "0.001", "0.01"):
            assert abs(js[obs]["end"][w] - py_end[w][obs]) < 1.0, (obs, w)          # 1 K
        assert abs(js[obs]["zero"]) < 1e-12                                          # zero power
        assert abs(js[obs]["refEqual"] - 9.2) < 1e-6                                 # equality at reference width
        assert abs(js[obs]["refExp"] - 9.2) < 0.05
    assert abs(js["mean"]["mp"] - g["matched_peak_mW"]["hole mean"]) < 0.1             # 0.1 mW
    assert abs(js["centre"]["mp"] - g["matched_peak_mW"]["hole centre"]) < 0.1
    for ea in ("0.5", "1", "1.5", "2", "2.5"):
        assert abs(js["mean"]["me"][ea] - g["matched_exposure_300us_mW"][f"area-average | Ea {ea} eV"]) < 0.2, ea
        assert abs(js["centre"]["me"][ea] - g["matched_exposure_300us_mW"][f"centre | Ea {ea} eV"]) < 0.2, ea
    nom, lo, hi = js["mean"]["cwf"]["0.0003"]
    assert 0.53 < lo <= nom <= hi < 0.61                                               # README: 0.57 (0.54-0.60)
    nom, lo, hi = js["mean"]["cwf"]["0.01"]
    assert 0.87 < lo <= nom <= hi < 0.93                                               # README: 0.90 (0.88-0.92)
    assert js["beyond"] == "beyond"                                                    # no root inside the domain
    assert 380 < js["gr10"] < 400                                                      # README: graphene 10 ms 389 K


def test_built_page_is_self_contained():
    page = open(os.path.join(DESIGNER, "index.html"), encoding="utf-8").read()
    assert "/*__DESIGN_DATA__*/null" not in page and "fetch(" not in page
    assert "googleapis" not in page and "http://" not in page.split("<body>")[0]
