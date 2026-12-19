"""Tests for the SUPPLEMENTARY METRIX-U1 panel (read-only claude_u1/results; frozen v1 untouched).

The U1 routes read precomputed files only and must work independently of the v1 engine, so these
tests build the app with a missing processed-data dir (engine down, fast) and the real U1 files.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from workbench.engine_adapter import EnginePaths, resolve_paths
from workbench.serve import create_app
from workbench.u1_supplement import DEFAULT_U1_DIR, EVALUATION_FIELDS

PATHS = resolve_paths()
U1_DIR = DEFAULT_U1_DIR
TRACES = U1_DIR / "u1_decision_traces.csv"
MANIFEST = U1_DIR.parent / "handoff_manifest.json"
REFERENCE_KEYS = set(EVALUATION_FIELDS) | {"evaluation", "reference", "interval_inclusion"}

pytestmark = pytest.mark.skipif(not TRACES.exists(), reason="claude_u1/results not present")


def _csv_rows() -> list[dict[str, str]]:
    with TRACES.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _keys_recursive(obj) -> set[str]:
    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.add(k)
            out |= _keys_recursive(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= _keys_recursive(v)
    return out


def _app(tmp_path, *, eval_enabled: bool, u1_dir=None):
    paths = EnginePaths(tmp_path / "no_processed_data_here", PATHS.results_dir)
    return create_app(paths, eval_enabled=eval_enabled, warmup=False, u1_dir=u1_dir)


@pytest.fixture(scope="module")
def u1_client(tmp_path_factory):
    with TestClient(_app(tmp_path_factory.mktemp("u1"), eval_enabled=True)) as c:
        yield c


def test_u1_rois_endpoint_covers_12_rois_times_taus_without_reference_fields(u1_client):
    rows = _csv_rows()
    rois = sorted({r["roi"] for r in rows})
    taus = sorted({float(r["tau_pp"]) for r in rows})
    assert len(rois) == 12 and len(rows) == 12 * len(taus)
    r = u1_client.get("/api/u1/rois")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["supplementary"] is True and body["n_rows"] == 12 * len(taus) == len(rows)
    assert body["rois"] == rois and body["available_taus_pp"] == taus
    assert {(x["roi"], x["tau_pp"]) for x in body["rows"]} == {(a, t) for a in rois for t in taus}
    assert not (REFERENCE_KEYS & _keys_recursive(body)), "reference fields leaked without include_evaluation"
    assert "NOT a confidence interval" in body["range_semantics"]
    # per-tau filter
    r5 = u1_client.get("/api/u1/rois?tau=5").json()
    assert r5["n_rows"] == 12 and all(x["tau_pp"] == 5.0 for x in r5["rows"])


def test_u1_roi_values_equal_csv_and_reference_only_with_include_evaluation(u1_client):
    rows = _csv_rows()
    num = ["estimate", "bse_fraction", "se_cal_fraction", "u_sens_pp", "u_det_pp", "u_meas_pp",
           "bias_envelope_pp", "half_width_pp", "interval_lo", "interval_hi", "meas_interval_lo",
           "meas_interval_hi", "mask_disagreement_D", "cost_proxy"]
    for c in rows:
        tau = float(c["tau_pp"])
        obs = u1_client.get(f"/api/u1/roi/{c['roi']}?tau={tau:g}")
        assert obs.status_code == 200, obs.text
        o = obs.json()
        assert o["supplementary"] is True and "primary" in o["disclosure"]
        assert not (REFERENCE_KEYS & _keys_recursive(o))
        row = o["row"]
        for k in num:
            assert row[k] == float(c[k]), (c["roi"], tau, k)
        for k in ("action", "reason", "stage", "requested", "access_log", "trace", "shared_bias_status"):
            assert row[k] == c[k], (c["roi"], tau, k)
        assert row["B_train_pp"] == float(c["bias_envelope_pp"])
        assert row["bse_high_acquired_by_u1"] == ("bse_high" in c["requested"].split(";"))
        assert row["sensitivity_range"]["lo"] == float(c["meas_interval_lo"])
        assert row["envelope_range"]["hi"] == float(c["interval_hi"])
        assert row["shared_bias_identifiability"] == "NON-IDENTIFIABLE from acquired views"
        if "certified" in c["reason"]:
            assert "envelope within tolerance (heuristic)" in row["reason_gloss"]
        ev = u1_client.get(f"/api/u1/roi/{c['roi']}?tau={tau:g}&include_evaluation=1")
        assert ev.status_code == 200
        e = ev.json()
        assert e["evaluation_included"] is True and "retrospective" in e["evaluation_note"]
        evb = e["row"]["evaluation"]
        assert evb["retrospective"] is True
        assert evb["reference_fraction"] == float(c["reference_fraction"])
        assert math.isclose(evb["error_pp"], float(c["error_pp"]), rel_tol=0, abs_tol=0)
        assert evb["wrong_stop_5pp"] == (c["wrong_stop_5pp"] == "True")
        assert evb["u1_interval_includes_truth"] == (c["u1_interval_includes_truth"] == "True")


def test_u1_tau5_defaults_summary_and_no_bse_high(u1_client):
    d = u1_client.get("/api/u1/roi/AsCast_Detail_Nital").json()
    assert d["tau_pp"] == 5.0 and d["row"]["action"] == "ABSTAIN"
    assert d["row"]["bse_high_acquired_by_u1"] is False
    m = u1_client.get("/api/u1/meta").json()
    assert m["available"] is True and m["all_files_match_manifest"] is True
    s = m["summary_tau5"]
    assert (s["n_accepted"], s["n_rois"], s["wrong_stops_5pp"], s["coverage"]) == (0, 12, 0, 0.0)
    assert "not superior performance" in s["note"] and "11.6" in s["note"] and "14.6" in s["note"]
    assert all("interval_inclusion" not in c for c in m["comparison"])
    assert any(c["policy"] == "METRIX-U1_tau5" for c in m["comparison"])
    assert not any("certified" in c["semantics_display"] for c in m["comparison"])
    tau5 = [t for t in m["per_tau_actions"] if t["tau_pp"] == 5.0][0]
    assert tau5["n_bse_high_acquired"] == 0
    # sha256 shown equals the actual file digest and the handoff manifest
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))["sha256"]
    for name, f in m["files"].items():
        assert f["sha256"] == hashlib.sha256((U1_DIR / name).read_bytes()).hexdigest() == manifest[name]
    me = u1_client.get("/api/u1/meta?include_evaluation=1").json()
    assert any("interval_inclusion" in c for c in me["comparison"])


def test_u1_unknown_roi_tau_and_eval_disabled(u1_client, tmp_path):
    assert u1_client.get("/api/u1/roi/NoSuchROI?tau=5").status_code == 404
    assert u1_client.get("/api/u1/roi/AsCast_Detail_Nital?tau=7").status_code == 404
    with TestClient(_app(tmp_path, eval_enabled=False)) as c:
        assert c.get("/api/u1/roi/AsCast_Detail_Nital?tau=5").status_code == 200
        r = c.get("/api/u1/roi/AsCast_Detail_Nital?tau=5&include_evaluation=1")
        assert r.status_code == 403
        assert c.get("/api/u1/rois?include_evaluation=1").status_code == 403


def test_u1_missing_files_explicit_error_state(tmp_path):
    with TestClient(_app(tmp_path, eval_enabled=True, u1_dir=tmp_path / "missing_u1")) as c:
        for url in ("/api/u1/meta", "/api/u1/rois", "/api/u1/roi/AsCast_Detail_Nital?tau=5"):
            r = c.get(url)
            assert r.status_code == 503 and "not found" in r.json()["detail"], (url, r.text)
        # the rest of the app (frozen benchmark) is unaffected
        assert c.get("/api/benchmark").status_code == 200


def test_u1_static_panel_is_supplementary_and_uses_safe_terminology():
    static = Path(__file__).resolve().parents[1] / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    js = (static / "app.js").read_text(encoding="utf-8")
    assert 'data-tab="u1"' in html and 'id="tab-u1"' in html and "SUPPLEMENTARY" in html
    assert "Supplementary: METRIX-U1 uncertainty report — not the primary decision" in html
    start = js.index("SUPPLEMENTARY: METRIX-U1 uncertainty report")
    end = js.index("document.addEventListener('DOMContentLoaded', init);")
    u1_js = js[start:end]
    assert "NOT a confidence interval, NOT a calibrated guarantee" in u1_js
    assert "NON-IDENTIFIABLE from acquired views" in u1_js
    stripped = u1_js.replace("NOT a confidence interval, NOT a calibrated guarantee", "")
    for word in ("certified", "confidence", "guaranteed", "validated"):
        assert not re.search(word, stripped, re.IGNORECASE), f"forbidden U1 UI term {word!r}"
    assert "include_evaluation=${evalOn ? 1 : 0}" in u1_js
