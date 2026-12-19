"""Acceptance tests for the METRIX Workbench (real engine, real data, real frozen results).

Run from the repository clone:
    C:\\Python314\\python.exe -m pytest workbench\\tests -q

The first run fits the three fold models with ``fit_final_v1`` (~1 min) and caches the
fitted parameters under ``workbench/.cache``; later runs load the cache and re-verify
every ROI against frozen ``results/v1_outer/rows.csv``.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from workbench.benchmark import benchmark_public
from workbench.engine_adapter import (
    POLICY_NAME,
    EnginePaths,
    ObservationEngine,
    resolve_paths,
)
from workbench.evaluation import EvaluationService
from workbench.serve import create_app

PATHS = resolve_paths()
ROWS_PATH = PATHS.results_dir / "v1_outer" / "rows.csv"
ALL_ROIS = [
    "AsCast_Detail_Nital",
    "AsCast_Detail_Vilella",
    "AsCast_Overview_Nital",
    "AsCast_Overview_Vilella",
    "Q980_0h_WC_Detail_Nital",
    "Q980_0h_WC_Detail_Vilella",
    "Q980_0h_WC_Overview_Nital",
    "Q980_0h_WC_Overview_Vilella",
    "Q980_9h_AC_Detail_Nital",
    "Q980_9h_AC_Detail_Vilella",
    "Q980_9h_AC_Overview_Nital",
    "Q980_9h_AC_Overview_Vilella",
]
ABSTAIN_ROI = "AsCast_Detail_Nital"
ACCURATE_ROI = "AsCast_Detail_Vilella"
WRONG_ACCEPT_ROI = "Q980_9h_AC_Detail_Vilella"
FORBIDDEN_OBSERVATION_KEYS = {
    "reference_fraction",
    "reference_percent",
    "error_pp",
    "signed_error_pp",
    "wrong_stop",
    "outcome_class",
    "evaluation_only",
    "counterfactual",
    "counterfactuals",
    "stage1_candidate",
    "stage2_candidate",
    "label_source",
    "reference",
    "evaluation",
}


# ----------------------------------------------------------------------------------
# fixtures / helpers
# ----------------------------------------------------------------------------------


def load_rows() -> dict[str, dict[str, dict]]:
    with ROWS_PATH.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_policy: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_policy.setdefault(r["policy"], {})[r["roi"]] = r
    return by_policy


def frozen_adaptive(roi: str) -> dict:
    return load_rows()[POLICY_NAME][roi]


def load_sensitivity_rows() -> dict[str, dict[str, dict]]:
    with (PATHS.results_dir / "v1_outer" / "threshold_sensitivity_rows.csv").open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    out: dict[str, dict[str, dict]] = {}
    for r in rows:
        out.setdefault(r["policy"], {})[r["roi"]] = r
    return out


@pytest.fixture(scope="session")
def engine() -> ObservationEngine:
    eng = ObservationEngine(PATHS)  # fits via fit_final_v1 if cache is absent, then verifies rows.csv
    assert eng.load_error is None
    assert eng.verification["matched"] == 12, eng.verification
    return eng


@pytest.fixture(scope="session")
def app(engine):
    return create_app(PATHS, engine=engine, eval_enabled=True, warmup=False)


@pytest.fixture(scope="session")
def client(app):
    with TestClient(app) as c:
        yield c


def start(client, roi: str, sid: str | None = None) -> dict:
    body = {"roi": roi}
    if sid:
        body["sid"] = sid
    r = client.post("/api/replay/start", json=body)
    assert r.status_code == 200, r.text
    return r.json()


def step(client, sid: str) -> dict:
    r = client.post(f"/api/replay/{sid}/step")
    assert r.status_code == 200, r.text
    return r.json()


def full(client, roi: str) -> dict:
    r = client.post("/api/replay/full", json={"roi": roi})
    assert r.status_code == 200, r.text
    return r.json()


def walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from walk_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from walk_keys(item)


def assert_no_evaluation_leak(payload: dict):
    keys = set(walk_keys(payload))
    leaked = keys & FORBIDDEN_OBSERVATION_KEYS
    assert not leaked, f"evaluation-only keys leaked into observation payload: {leaked}"
    text = json.dumps(payload)
    for needle in ("reference_fraction", "error_pp", "wrong_stop", "outcome_class", "labels/"):
        assert needle not in text, f"evaluation-only string '{needle}' leaked into observation payload"


class NoLabelDataset:
    """Wraps the real dataset but raises on ANY label access (proves policy path never reads labels)."""

    def __init__(self, inner):
        self._inner = inner

    @property
    def synthetic(self):
        return self._inner.synthetic

    @property
    def regions(self):
        return self._inner.regions

    def folds(self):
        return self._inner.folds()

    def image(self, roi, view):
        return self._inner.image(roi, view)

    def label(self, roi):
        raise AssertionError(f"Reference label access attempted on the observation-only path: {roi}")


class GuardedDataset:
    """Wraps the real dataset and blocks reading an ROI's view before it has been acquired."""

    def __init__(self, inner, target_roi: str):
        self._inner = inner
        self.target = target_roi
        self.allowed_views = {"bse_low"}
        self.loaded_views: list[str] = []
        self.label_calls = 0

    @property
    def synthetic(self):
        return self._inner.synthetic

    @property
    def regions(self):
        return self._inner.regions

    def folds(self):
        return self._inner.folds()

    def image(self, roi, view):
        if roi == self.target:
            if view not in self.allowed_views:
                raise AssertionError(f"Unacquired/future view read for {roi}: {view} (allowed: {sorted(self.allowed_views)})")
            self.loaded_views.append(view)
        return self._inner.image(roi, view)

    def label(self, roi):
        self.label_calls += 1
        raise AssertionError(f"Reference label access attempted during replay: {roi}")


# ----------------------------------------------------------------------------------
# 1. dataset / meta / frozen fold logic
# ----------------------------------------------------------------------------------


def test_meta_dataset_folds_and_versions(client, engine):
    r = client.get("/api/meta")
    assert r.status_code == 200
    meta = r.json()
    assert meta["policy"] == "METRIX_adaptive"
    assert meta["method"] == "otsu"
    assert meta["config"] == {"method": "otsu", "se_offset": True, "mask_threshold": 0.7, "escalate": True, "abstain": True}
    assert meta["tolerance_pp"] == 5.0
    assert meta["dataset"]["synthetic"] is False
    assert meta["dataset"]["n_specimens"] == 3
    assert meta["dataset"]["n_rois"] == 12
    counts = {s["specimen"]: len(s["rois"]) for s in meta["dataset"]["specimens"]}
    assert counts == {"AsCast": 4, "Q980_0h_WC": 4, "Q980_9h_AC": 4}
    # frozen fold logic / calibration offsets recomputed live from the engine
    folds = {f["held_out"]: f for f in meta["folds"]}
    assert folds["AsCast"]["training_specimens"] == ["Q980_0h_WC", "Q980_9h_AC"]
    assert folds["Q980_0h_WC"]["training_specimens"] == ["AsCast", "Q980_9h_AC"]
    assert folds["Q980_9h_AC"]["training_specimens"] == ["AsCast", "Q980_0h_WC"]
    assert folds["AsCast"]["se_offset_fraction"] == pytest.approx(-0.26014459133148193, abs=1e-12)
    assert folds["Q980_0h_WC"]["se_offset_fraction"] == pytest.approx(-0.22998547554016113, abs=1e-12)
    assert folds["Q980_9h_AC"]["se_offset_fraction"] == pytest.approx(-0.17756831645965576, abs=1e-12)
    for f in folds.values():
        assert all(p["polarity"] == "dark" and p["threshold"] is None for p in f["base_parameters"].values())
    # live verification against frozen rows.csv
    assert meta["engine"]["verification_vs_frozen_rows"]["matched"] == 12
    assert meta["engine"]["verification_vs_frozen_rows"]["checked"] == 12
    assert meta["engine"]["verification_vs_frozen_rows"]["mismatches"] == 0
    # views: se_high is in the index but NOT in the frozen policy
    assert meta["views"]["se_high"]["in_frozen_v1"] is False
    assert meta["views"]["bse_low"]["in_frozen_v1"] and meta["views"]["se_low"]["in_frozen_v1"] and meta["views"]["bse_high"]["in_frozen_v1"]
    # ROI list
    rois = client.get("/api/rois").json()["rois"]
    assert [x["roi"] for x in rois] == ALL_ROIS
    for x in rois:
        assert (x["width"], x["height"]) == (1024, 1024)
        assert x["pixel_count"] == 1048576
        assert x["held_out_fold"] == x["specimen"]
        assert x["views"]["se_high"]["in_frozen_v1"] is False
        assert x["views"]["se_high"]["step_cost_proxy"] is None
        assert x["views"]["bse_low"]["detector"] == "BSE" and x["views"]["se_low"]["detector"] == "SE"
        assert "no physical scale bar" in x["scale_note"]
        assert x["views"]["bse_low"]["dwell_s"] in (3e-7, 5e-7)
        assert x["views"]["bse_high"]["dwell_s"] == 1e-5
    # view cost formula: dwell_s * 1e6 * 1024 * 1024
    a = client.get("/api/rois/AsCast_Detail_Nital").json()
    assert a["views"]["bse_low"]["step_cost_proxy"] == pytest.approx(3e-7 * 1e6 * 1048576)
    assert a["views"]["se_low"]["step_cost_proxy"] == pytest.approx(314572.8)
    assert a["views"]["bse_high"]["step_cost_proxy"] == pytest.approx(10485760.0)
    assert a["views"]["se_high"]["in_frozen_v1"] is False
    assert "no physical scale" in a["scale_note"].lower()
    assert client.get("/api/rois/Not_A_ROI").status_code == 404


# ----------------------------------------------------------------------------------
# 2. observation viewer: acquired views only, no se_high, no invented scale
# ----------------------------------------------------------------------------------


def test_observation_viewer_acquired_only_and_se_high_unavailable(client):
    st = start(client, ACCURATE_ROI)
    sid = st["session_id"]
    assert st["acquired"] == ["bse_low"]
    assert st["state"] == "awaiting_se_low"
    assert st["decision"] is None
    assert st["measurement"]["status"] == "pending" and st["measurement"]["fraction"] is None
    obs = st["observations"][0]
    assert obs["view"] == "bse_low" and obs["detector"] == "BSE" and obs["view_label"] == "BSE-low"
    assert obs["dwell_s"] == pytest.approx(5e-7) and obs["file_id"] == 240
    assert (obs["width"], obs["height"]) == (1024, 1024)
    assert st["cost"]["cumulative_cost_proxy"] == pytest.approx(524288.0)

    # acquired BSE-low is served as a real PNG
    r = client.get(f"/api/replay/{sid}/image/bse_low.png")
    assert r.status_code == 200 and r.headers["content-type"] == "image/png" and r.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get(f"/api/replay/{sid}/mask/bse_low.png").status_code == 200
    assert client.get(f"/api/replay/{sid}/overlay/bse_low.png").status_code == 200

    # future/unacquired views are blocked (not just hidden)
    for view in ("se_low", "bse_high", "se_high"):
        for kind in ("image", "mask", "overlay"):
            rr = client.get(f"/api/replay/{sid}/{kind}/{view}.png")
            assert rr.status_code == 403, (view, kind, rr.text)
            assert ("not part of frozen METRIX v1" in rr.json()["detail"]) if view == "se_high" else ("has not been acquired" in rr.json()["detail"])
    # explicit manual request of se_high or out-of-order bse_high is refused
    rr = client.post(f"/api/replay/{sid}/request", json={"view": "se_high"})
    assert rr.status_code == 409 and "not part of frozen METRIX v1" in rr.json()["detail"]
    rr = client.post(f"/api/replay/{sid}/request", json={"view": "bse_high"})
    assert rr.status_code == 409 and "next requires 'se_low'" in rr.json()["detail"]
    # state unchanged by refused requests
    assert client.get(f"/api/replay/{sid}").json()["acquired"] == ["bse_low"]

    # after Stage-1 ACCEPT, BSE-high was never acquired and remains unavailable
    st2 = step(client, sid)
    assert st2["state"] == "decided" and st2["acquired"] == ["bse_low", "se_low"]
    for kind in ("image", "mask", "overlay"):
        assert client.get(f"/api/replay/{sid}/{kind}/bse_high.png").status_code == 403
        assert client.get(f"/api/replay/{sid}/{kind}/se_high.png").status_code == 403
    # stepping past termination is a no-op; requesting more views is refused
    st3 = step(client, sid)
    assert st3["last_was_noop"] is True
    assert st3["decision"] == st2["decision"] and st3["cost"] == st2["cost"] and len(st3["history"]) == 2
    rr = client.post(f"/api/replay/{sid}/request", json={"view": "bse_high"})
    assert rr.status_code == 409 and "already terminated" in rr.json()["detail"]
    rr = client.post(f"/api/replay/{sid}/request", json={"view": "se_high"})
    assert rr.status_code == 409 and "not part of frozen METRIX v1" in rr.json()["detail"]


def test_unknown_session_returns_404(client):
    assert client.get("/api/replay/doesnotexist").status_code == 404
    assert client.post("/api/replay/doesnotexist/step").status_code == 404
    assert client.get("/api/replay/doesnotexist/image/bse_low.png").status_code == 404


# ----------------------------------------------------------------------------------
# 3. measurement / reliability / decisions for all 12 ROIs vs frozen rows.csv
# ----------------------------------------------------------------------------------


@pytest.mark.parametrize("roi", ALL_ROIS)
def test_all_rois_replay_matches_frozen_rows_csv(client, roi):
    frozen = frozen_adaptive(roi)
    st = full(client, roi)
    assert st["mode"] == "observation"
    assert st["roi"] == roi
    assert st["state"] == "decided"
    dec = st["decision"]
    accepted = frozen["accepted"] == "True"
    assert dec["final"] is True
    assert dec["accepted"] is accepted
    assert dec["action"] == ("ACCEPT" if accepted else "ABSTAIN")
    assert dec["reason"] == frozen["reason"]
    assert ";".join(dec["requested"]) == frozen["requested"]
    assert dec["stage"] == frozen["stop_stage"]
    assert st["acquired"] == frozen["requested"].split(";")
    # cost proxy exact against frozen CSV (tolerance 1e-6 absolute; recomputed in memory)
    assert st["cost"]["cumulative_cost_proxy"] == pytest.approx(float(frozen["cost_proxy"]), abs=1e-6)
    assert st["observations"][-1]["cumulative_cost_proxy"] == pytest.approx(float(frozen["cost_proxy"]), abs=1e-6)
    # reliability indicators equal the engine's frozen values
    ind = {i["key"]: i for i in st["reliability"]["indicators"]}
    assert ind["mask_risk_low_se"]["value"] == pytest.approx(float(frozen["mask_risk_low_se"]), abs=1e-12)
    assert ind["mask_iou_low_se"]["value"] == pytest.approx(float(frozen["mask_iou_low_se"]), abs=1e-12)
    assert ind["d_at_stop"]["value"] == pytest.approx(float(frozen["risk_at_stop_pp"]) / 100.0, abs=1e-12)
    assert ind["reliability_score"]["value"] == pytest.approx(float(frozen["reliability_score"]), abs=1e-12)
    assert ind["risk_at_stop_pp"]["value"] == pytest.approx(float(frozen["risk_at_stop_pp"]), abs=1e-9)
    if "bse_high" in st["acquired"]:
        assert ind["mask_risk_high_se"]["value"] == pytest.approx(float(frozen["mask_risk_high_se"]), abs=1e-12)
        assert ind["mask_iou_high_se"]["value"] == pytest.approx(float(frozen["mask_iou_high_se"]), abs=1e-12)
    else:
        assert ind["mask_risk_high_se"]["available"] is False and ind["mask_risk_high_se"]["value"] is None
        assert ind["mask_iou_high_se"]["value"] is None
    # unavailable indicators are explicit N/A
    for key in ("uncertainty_interval_95", "error_probability", "se_high_crosscheck"):
        assert ind[key]["available"] is False and ind[key]["value"] is None and ind[key]["na_reason"].startswith("N/A")
    assert "NOT an error estimate" in st["reliability"]["definition"]
    assert "NOT an error estimate" in ind["mask_risk_low_se"]["definition"]
    # measurement reporting / withholding
    meas = st["measurement"]
    if accepted:
        assert meas["status"] == "accepted"
        assert meas["fraction"] == pytest.approx(float(frozen["prediction_fraction"]), abs=1e-12)
        assert meas["percent"] == pytest.approx(100.0 * float(frozen["prediction_fraction"]), abs=1e-10)
        assert dec["prediction_fraction"] == pytest.approx(float(frozen["prediction_fraction"]), abs=1e-12)
        # fused measurement is not the area of the displayed mask
        assert meas["accepted_measurement"] is True
        assert "not the area of one displayed mask" in meas["fusion_note"]
        dm = st["displayed_mask"]
        assert dm["is_accepted_mask"] is True
        expected_mask_view = "bse_low" if frozen["stop_stage"] == "low+se" else "bse_high"
        assert dm["view"] == expected_mask_view
        assert dm["mask_area_fraction"] == pytest.approx(float(frozen["low_pred"] if expected_mask_view == "bse_low" else frozen["high_pred"]), abs=1e-12)
        assert dm["fused_measurement_fraction"] == pytest.approx(float(frozen["prediction_fraction"]), abs=1e-12)
        if expected_mask_view == "bse_low":
            assert abs(dm["mask_area_fraction"] - dm["fused_measurement_fraction"]) > 1e-6
            assert meas["components"]["se_low_offset"] == pytest.approx(st["fold"]["se_offset_fraction"], abs=1e-15)
            assert meas["components"]["se_low_calibrated_fraction"] == pytest.approx(float(frozen["se_pred"]), abs=1e-12)
            assert meas["components"]["se_low_raw_fraction"] == pytest.approx(float(frozen["se_raw"]), abs=1e-12)
    else:
        assert meas["status"] == "withheld" and meas["fraction"] is None and meas["percent"] is None
        assert meas["accepted_measurement"] is False
        assert "ABSTAINED" in meas["note"]
        assert "prediction_fraction" not in dec
        assert st["displayed_mask"]["is_accepted_mask"] is False
        assert st["displayed_mask"]["mask_area_fraction"] is None
    # trace: one history entry per acquired view, costs reconcile with total
    hist = st["history"]
    assert len(hist) == len(st["acquired"])
    assert [h["step"] for h in hist] == list(range(1, len(hist) + 1))
    assert [h["view"] for h in hist] == st["acquired"]
    assert hist[-1]["cost"]["cumulative_cost_proxy"] == pytest.approx(float(frozen["cost_proxy"]), abs=1e-6)
    assert sum(h["cost"]["step_cost_proxy"] for h in hist) == pytest.approx(float(frozen["cost_proxy"]), abs=1e-6)
    for prev, cur in zip(hist, hist[1:]):
        assert cur["cost"]["cumulative_cost_proxy"] == pytest.approx(prev["cost"]["cumulative_cost_proxy"] + cur["cost"]["step_cost_proxy"], abs=1e-9)
        assert cur["cost"]["cumulative_cost_proxy"] > prev["cost"]["cumulative_cost_proxy"]
    assert hist[-1]["decision"]["action"] == dec["action"] and hist[-1]["decision"]["reason"] == dec["reason"]
    # observation state never contains evaluation-only information
    assert_no_evaluation_leak(st)


def test_withheld_candidate_never_appears_for_abstained_roi(client):
    frozen = frozen_adaptive(ABSTAIN_ROI)
    st = full(client, ABSTAIN_ROI)
    assert st["decision"]["action"] == "ABSTAIN"
    assert st["measurement"]["status"] == "withheld" and st["measurement"]["fraction"] is None
    assert "components" not in st["measurement"]
    raw = json.dumps(st)
    # candidate values from rows.csv must not leak in observation mode:
    # prediction_fraction (Stage-2 fused candidate), fused_low_se, high_pred, low_pred, se_raw, se_pred
    for value in (frozen["prediction_fraction"], frozen["fused_low_se"], frozen["high_pred"], frozen["low_pred"], frozen["se_raw"], frozen["se_pred"], frozen["fused_high_se"]):
        assert value not in raw, f"withheld candidate value {value} leaked into observation payload"
    assert '"prediction_fraction"' not in raw
    # only reliability evidence (D_low, D_high) explains the decision
    assert "0.9248877249382986" in raw  # D_low = 1 - IoU(bse_low, se_low) is observable evidence
    assert all(h["evidence"]["fractions_reported"] is False for h in st["history"] if h["evidence"] is not None)
    assert st["history"][0]["evidence"] is None


# ----------------------------------------------------------------------------------
# 4. escalation → abstention (AsCast_Detail_Nital), REQUEST state, evaluation
# ----------------------------------------------------------------------------------


def test_escalation_to_abstention_trace(client):
    frozen = frozen_adaptive(ABSTAIN_ROI)
    st = start(client, ABSTAIN_ROI)
    sid = st["session_id"]
    assert st["state"] == "awaiting_se_low"
    assert st["acquired"] == ["bse_low"] and len(st["history"]) == 1
    assert st["decision"] is None
    assert st["reliability"]["indicators"][1]["value"] is None  # D_low needs SE-low

    st = step(client, sid)  # acquire SE-low -> Stage-1 gate fails -> REQUEST bse_high
    assert st["state"] == "awaiting_bse_high"
    assert st["acquired"] == ["bse_low", "se_low"]
    assert st["decision"]["action"] == "REQUEST"
    assert st["decision"]["final"] is False and st["decision"]["accepted"] is None
    assert st["decision"]["next_view"] == "bse_high"
    assert st["decision"]["reason"] == "request_bse_high_low_se_mask_disagree"
    assert st["decision"]["D_at_stop"] == pytest.approx(float(frozen["mask_risk_low_se"]), abs=1e-12)
    assert "D_low = 0.9249 > T = 0.70" in st["decision"]["trigger"]
    assert st["cost"]["cumulative_cost_proxy"] == pytest.approx(629145.6, abs=1e-6)
    assert st["measurement"]["status"] == "withheld_pending_escalation" and st["measurement"]["fraction"] is None
    assert st["next_action"] == "acquire_bse_high"
    # stage-1 evidence: D_low visible, candidate fractions withheld
    ev1 = st["history"][1]["evidence"]
    assert ev1["fractions_reported"] is False and ev1["gate_passed"] is False
    assert ev1["D_low"] == pytest.approx(float(frozen["mask_risk_low_se"]), abs=1e-12)
    for key in ("bse_low_fraction", "se_low_calibrated_fraction", "fused_low_se", "fused_high_se"):
        assert key not in ev1
    ind = {i["key"]: i for i in st["reliability"]["indicators"]}
    assert ind["mask_risk_low_se"]["available"] is True
    assert "gate failed" in ind["mask_risk_low_se"]["gate"]
    assert ind["mask_risk_high_se"]["available"] is False and ind["mask_risk_high_se"]["value"] is None
    assert ind["risk_at_stop_pp"]["value"] == pytest.approx(100.0 * float(frozen["mask_risk_low_se"]), abs=1e-9)
    # BSE-high is announced as requested but its pixels are still blocked
    assert [v["status"] for v in st["views_status"] if v["view"] == "bse_high"] == ["requested"]
    assert client.get(f"/api/replay/{sid}/image/bse_high.png").status_code == 403
    assert client.get(f"/api/replay/{sid}/image/se_low.png").status_code == 200
    assert client.get(f"/api/replay/{sid}/image/se_high.png").status_code == 403
    # evaluation is refused before the decision is final
    assert client.get(f"/api/evaluation/session/{sid}").status_code == 409

    st = step(client, sid)  # acquire BSE-high -> Stage-2 gate fails -> ABSTAIN
    assert st["state"] == "decided"
    assert st["acquired"] == ["bse_low", "se_low", "bse_high"]
    assert st["decision"]["action"] == "ABSTAIN"
    assert st["decision"]["reason"] == "abstain_high_se_mask_disagree"
    assert st["decision"]["final"] is True and st["decision"]["accepted"] is False
    assert st["decision"]["D_at_stop"] == pytest.approx(float(frozen["mask_risk_high_se"]), abs=1e-12)
    assert st["cost"]["cumulative_cost_proxy"] == pytest.approx(11114905.6, abs=1e-6)
    assert [o["step_cost_proxy"] for o in st["observations"]] == pytest.approx([314572.8, 314572.8, 10485760.0], abs=1e-6)
    assert st["measurement"]["status"] == "withheld" and st["measurement"]["fraction"] is None
    ev2 = st["history"][2]["evidence"]
    assert ev2["fractions_reported"] is False and ev2["gate_passed"] is False
    assert ev2["D_high"] == pytest.approx(float(frozen["mask_risk_high_se"]), abs=1e-12)
    assert "fused_high_se" not in ev2 and "bse_high_fraction" not in ev2
    assert st["displayed_mask"]["view"] == "bse_high" and st["displayed_mask"]["is_accepted_mask"] is False

    # evaluation mode (retrospective, after decision)
    r = client.get(f"/api/evaluation/session/{sid}")
    assert r.status_code == 200
    ev = r.json()
    assert ev["evaluation_only"] is True and ev["retrospective"] is True
    assert ev["session_check"]["consistent_with_session_decision"] is True
    act = ev["actual"]
    assert act["accepted"] is False and act["reason"] == "abstain_high_se_mask_disagree"
    assert act["prediction_fraction"] == pytest.approx(float(frozen["prediction_fraction"]), abs=1e-12)
    assert act["reference_fraction"] == pytest.approx(float(frozen["reference_fraction"]), abs=1e-12)
    assert act["error_pp"] == pytest.approx(float(frozen["error_pp"]), abs=1e-9)
    assert act["iou"] == pytest.approx(float(frozen["iou"]), abs=1e-12)
    assert act["wrong_stop"] is False
    assert act["outcome_class"] == "abstention_avoided_wrong_accept"
    assert "counterfactual" in act["accepted_measurement_status"]
    s1 = ev["stage1_candidate"]
    assert s1["fraction"] == pytest.approx(float(frozen["fused_low_se"]), abs=1e-12)
    assert s1["wrong_stop_if_accepted"] is True and s1["was_accepted_by_policy"] is False
    cf_pair = ev["counterfactuals"]["METRIX_pair"]
    pair_row = load_rows()["METRIX_pair"][ABSTAIN_ROI]
    assert cf_pair["prediction_fraction"] == pytest.approx(float(pair_row["prediction_fraction"]), abs=1e-12)
    assert cf_pair["error_pp"] == pytest.approx(float(pair_row["error_pp"]), abs=1e-9)
    assert cf_pair["wrong_stop"] is True
    assert cf_pair["counterfactual"] is True
    # reference mask assets are PNG and only reachable under /api/evaluation after decision
    for url_key in ("reference_mask_png", "reference_overlay_png"):
        rr = client.get(ev["assets"][url_key])
        assert rr.status_code == 200 and rr.content[:8] == b"\x89PNG\r\n\x1a\n"


# ----------------------------------------------------------------------------------
# 5. wrong acceptance visible ONLY in evaluation mode
# ----------------------------------------------------------------------------------


def test_wrong_acceptance_visible_only_in_evaluation_mode(client):
    frozen = frozen_adaptive(WRONG_ACCEPT_ROI)
    st = full(client, WRONG_ACCEPT_ROI)
    assert st["decision"]["action"] == "ACCEPT" and st["decision"]["reason"] == "accept_low_se_mask_agree"
    assert st["measurement"]["status"] == "accepted"
    assert st["measurement"]["fraction"] == pytest.approx(0.401807, abs=1e-5)
    assert_no_evaluation_leak(st)
    sid = st["session_id"]
    ev = client.get(f"/api/evaluation/session/{sid}").json()
    act = ev["actual"]
    assert act["accepted"] is True and act["wrong_stop"] is True
    assert act["outcome_class"] == "wrong_accept"
    assert act["reference_fraction"] == pytest.approx(float(frozen["reference_fraction"]), abs=1e-12)
    assert act["error_pp"] == pytest.approx(float(frozen["error_pp"]), abs=1e-9)
    assert act["error_pp"] > ev["actual"]["tolerance_pp"]
    assert act["signed_error_pp"] == pytest.approx(100.0 * (act["prediction_fraction"] - act["reference_fraction"]), abs=1e-9)
    assert act["signed_error_pp"] > 0  # over-estimate
    assert act["iou"] == pytest.approx(float(frozen["iou"]), abs=1e-12)
    assert ev["session_check"]["consistent_with_session_decision"] is True
    # the observation payload for the same session is unchanged by evaluation access
    st_again = client.get(f"/api/replay/{sid}").json()
    for key in ("decision", "measurement", "reliability", "history", "cost", "displayed_mask"):
        assert st_again[key] == st[key]


# ----------------------------------------------------------------------------------
# 6. access isolation: future views / reference labels cannot influence the decision path
# ----------------------------------------------------------------------------------


def test_future_view_pixels_and_labels_are_never_read_before_acquisition(engine):
    base_dataset = engine.dataset
    guarded = GuardedDataset(base_dataset, ABSTAIN_ROI)
    # cache-hit engine: rebuilds fitted fold parameters from the local cache, no label access needed
    eng = ObservationEngine(PATHS, dataset=guarded, use_cache=True, verify=False, verify_rows=False)
    eng.warmup()  # cache-hit: only rebuilds fitted fold parameters; no label access
    assert eng.cache_status["loaded"] is True
    session = eng.start(ABSTAIN_ROI)
    guarded.allowed_views = {"bse_low"}
    assert session.state == "awaiting_se_low"
    guarded.allowed_views = {"bse_low", "se_low"}
    eng.step(session)
    assert session.state == "awaiting_bse_high"
    assert set(guarded.loaded_views) == {"bse_low", "se_low"}  # BSE-high pixels untouched
    # attempting to read BSE-high now would raise; we allow it only at the step that acquires it
    guarded.allowed_views = {"bse_low", "se_low", "bse_high"}
    eng.step(session)
    assert session.state == "decided" and session.decision_kind == "ABSTAIN"
    assert "se_high" not in guarded.loaded_views  # se_high is never read by the policy
    assert set(guarded.loaded_views) == {"bse_low", "se_low", "bse_high"}
    assert guarded.label_calls == 0
    frozen = frozen_adaptive(ABSTAIN_ROI)
    assert session.final_decision["reason"] == frozen["reason"]
    assert session.final_decision["cost_proxy"] == pytest.approx(float(frozen["cost_proxy"]), abs=1e-6)


def test_hiding_evaluation_data_does_not_change_any_decision(engine, client):
    # Observation-only engine on a dataset where every label access raises, evaluation layer disabled.
    poisoned = NoLabelDataset(engine.dataset)
    eng_obs = ObservationEngine(PATHS, dataset=poisoned, use_cache=True, verify=False, verify_rows=False)
    eng_obs.warmup()  # cache-hit: rebuilds fitted fold parameters; never calls label()
    assert eng_obs.cache_status["loaded"] is True
    app_obs = create_app(PATHS, engine=eng_obs, eval_enabled=False, warmup=False)
    with TestClient(app_obs) as c_obs:
        assert c_obs.get("/api/meta").json()["evaluation_enabled"] is False
        for roi in ALL_ROIS:
            a = c_obs.post("/api/replay/full", json={"roi": roi}).json()
            b = client.post("/api/replay/full", json={"roi": roi}).json()
            for key in ("state", "decision", "measurement", "reliability", "history", "cost", "displayed_mask", "acquired", "observations"):
                assert a[key] == b[key], f"{roi}: field {key} changed when evaluation data/layer was hidden"
            # evaluation endpoints are closed on the evaluation-disabled instance
            sid = a["session_id"]
            assert c_obs.get(f"/api/evaluation/session/{sid}").status_code == 403
            assert c_obs.get(f"/api/evaluation/session/{sid}/reference-mask.png").status_code == 403
            rr = c_obs.get(f"/api/export/{sid}?format=json&include_evaluation=1")
            assert rr.status_code == 403
            # observation export still works and contains no evaluation data
            rr = c_obs.get(f"/api/export/{sid}?format=json")
            assert rr.status_code == 200 and rr.json()["evaluation_included"] is False and rr.json()["evaluation_only"] is None


# ----------------------------------------------------------------------------------
# 7. reset / replay determinism / sequential == full
# ----------------------------------------------------------------------------------


def test_reset_and_replay_determinism(client):
    roi = ABSTAIN_ROI
    st = start(client, roi)
    sid = st["session_id"]
    first_states = [copy.deepcopy(st)]
    for _ in range(3):
        st = step(client, sid)
        first_states.append(copy.deepcopy(st))
    assert st["state"] == "decided" and st["epoch"] == 1
    final_first = copy.deepcopy(st)

    rr = client.post(f"/api/replay/{sid}/reset")
    assert rr.status_code == 200
    fresh = rr.json()
    assert fresh["session_id"] == sid and fresh["roi"] == roi
    assert fresh["state"] == "ready" and fresh["acquired"] == [] and fresh["observations"] == [] and fresh["history"] == []
    assert fresh["cost"]["cumulative_cost_proxy"] == 0.0
    assert fresh["decision"] is None and fresh["measurement"]["status"] == "pending"
    assert fresh["epoch"] == 2 and fresh["state_version"] == 0

    # sequential replay from the reset session gives byte-identical observation-state output
    replay_states = []
    for _ in range(3):
        replay_states.append(step(client, sid))
    final_again = replay_states[-1]
    assert final_again["epoch"] == 2
    for key in ("state", "decision", "measurement", "reliability", "history", "cost", "displayed_mask", "acquired", "observations", "decision_kind"):
        assert final_again[key] == final_first[key], f"reset+replay differs in {key}"
    # per-step equivalence: the state right after start (BSE-low acquired) corresponds to replay step 1 after reset
    for a, b in zip(first_states[:3], replay_states):
        assert a["state"] == b["state"] and a["decision"] == b["decision"] and a["cost"] == b["cost"] and a["history"] == b["history"]

    # reset mid-replay also clears any stale state
    st_mid = start(client, roi)
    sid2 = st_mid["session_id"]
    st_mid = step(client, sid2)  # awaiting_bse_high (REQUEST)
    assert st_mid["decision"]["action"] == "REQUEST"
    mid = client.post(f"/api/replay/{sid2}/reset").json()
    assert mid["state"] == "ready" and mid["decision"] is None and mid["history"] == [] and mid["acquired"] == []
    st_mid2 = step(client, sid2)  # acquire BSE-low again
    assert st_mid2["state"] == "awaiting_se_low" and st_mid2["acquired"] == ["bse_low"]
    assert st_mid2["cost"]["cumulative_cost_proxy"] == pytest.approx(314572.8)

    # sequential stepping on a fresh session equals the one-shot /api/replay/full output
    seq = start(client, roi)
    sid3 = seq["session_id"]
    for _ in range(5):
        seq = step(client, sid3)
        if seq["state"] == "decided":
            break
    one_shot = full(client, roi)
    for key in ("state", "decision", "measurement", "reliability", "history", "cost", "displayed_mask", "acquired"):
        assert seq[key] == one_shot[key], f"sequential replay differs from /full in {key}"


def test_sessions_are_isolated_per_roi(client):
    a = start(client, ACCURATE_ROI)
    b = start(client, "Q980_0h_WC_Detail_Nital")
    assert a["session_id"] != b["session_id"]
    a2 = step(client, a["session_id"])
    assert a2["roi"] == ACCURATE_ROI and a2["state"] == "decided"
    b_again = client.get(f"/api/replay/{b['session_id']}").json()
    assert b_again["roi"] == "Q980_0h_WC_Detail_Nital" and b_again["state"] == "awaiting_se_low" and b_again["acquired"] == ["bse_low"]
    # providing an existing sid for a different ROI creates a new session instead of reusing stale state
    c = start(client, ABSTAIN_ROI, sid=a["session_id"])
    assert c["session_id"] != a["session_id"] and c["roi"] == ABSTAIN_ROI and c["state"] == "awaiting_se_low"
    assert client.get(f"/api/replay/{a['session_id']}").json()["roi"] == ACCURATE_ROI


# ----------------------------------------------------------------------------------
# 8. evaluation layer vs frozen controls and threshold sweep
# ----------------------------------------------------------------------------------


def test_evaluation_payload_matches_frozen_controls_and_thresholds(client):
    rows = load_rows()
    sensitivity = load_sensitivity_rows()
    for roi in ALL_ROIS:
        st = full(client, roi)
        sid = st["session_id"]
        r = client.get(f"/api/evaluation/session/{sid}")
        assert r.status_code == 200
        ev = r.json()
        assert ev["session_check"]["consistent_with_session_decision"] is True
        act = ev["actual"]
        fr = rows[POLICY_NAME][roi]
        assert act["accepted"] == (fr["accepted"] == "True")
        assert act["reason"] == fr["reason"]
        assert ";".join(act["requested"]) == fr["requested"]
        assert act["prediction_fraction"] == pytest.approx(float(fr["prediction_fraction"]), abs=1e-12)
        assert act["reference_fraction"] == pytest.approx(float(fr["reference_fraction"]), abs=1e-12)
        assert act["error_pp"] == pytest.approx(float(fr["error_pp"]), abs=1e-9)
        assert act["iou"] == pytest.approx(float(fr["iou"]), abs=1e-12)
        assert act["wrong_stop"] == (fr["wrong_stop"] == "True")
        assert act["cost_proxy"] == pytest.approx(float(fr["cost_proxy"]), abs=1e-6)
        # counterfactual frozen controls
        for name, cf in ev["counterfactuals"].items():
            row = rows[name][roi]
            assert cf["counterfactual"] is True
            assert cf["prediction_fraction"] == pytest.approx(float(row["prediction_fraction"]), abs=1e-12), (roi, name)
            assert cf["error_pp"] == pytest.approx(float(row["error_pp"]), abs=1e-9), (roi, name)
            assert cf["iou"] == pytest.approx(float(row["iou"]), abs=1e-12), (roi, name)
            assert cf["wrong_stop"] == (row["wrong_stop"] == "True"), (roi, name)
            assert cf["accepted"] is True
            assert cf["cost_proxy"] == pytest.approx(float(row["cost_proxy"]), abs=1e-6), (roi, name)
        # threshold counterfactual on the frozen grid equals the frozen sensitivity rows
        grid = {g["threshold"]: g for g in ev["threshold_counterfactual"]["grid"]}
        assert sorted(grid) == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
        for t, g in grid.items():
            srow = sensitivity[f"METRIX_adaptive_T{t:.2f}"][roi]
            assert g["primary"] == (abs(t - 0.70) < 1e-12)
            assert g["accepted"] == (srow["accepted"] == "True")
            assert g["reason"] == srow["reason"]
            assert g["prediction_fraction"] == pytest.approx(float(srow["prediction_fraction"]), abs=1e-12)
            assert g["error_pp"] == pytest.approx(float(srow["error_pp"]), abs=1e-9)
            assert g["wrong_stop"] == (srow["wrong_stop"] == "True")
            assert g["cost_proxy"] == pytest.approx(float(srow["cost_proxy"]), abs=1e-6)
        # primary T row equals the real decision
        assert grid[0.7]["accepted"] == act["accepted"] and grid[0.7]["prediction_fraction"] == pytest.approx(act["prediction_fraction"], abs=1e-12)
        # evidence fractions for the full model agree with frozen rows
        evd = ev["evidence"]
        for col in ("low_pred", "se_raw", "se_pred", "high_pred", "fused_low_se", "fused_high_se", "mask_iou_low_se", "mask_risk_low_se", "mask_iou_high_se", "mask_risk_high_se"):
            assert evd[col] == pytest.approx(float(fr[col]), abs=1e-12), (roi, col)


def test_evaluation_reference_mask_is_real_and_matches_rows(client):
    st = full(client, ACCURATE_ROI)
    sid = st["session_id"]
    ev = client.get(f"/api/evaluation/session/{sid}").json()
    assert ev["reference"]["label_source"] == f"labels/{ACCURATE_ROI}.npy"
    fr = frozen_adaptive(ACCURATE_ROI)
    assert ev["reference"]["fraction"] == pytest.approx(float(fr["reference_fraction"]), abs=1e-12)
    rr = client.get(ev["assets"]["reference_mask_png"])
    assert rr.status_code == 200
    from PIL import Image

    img = Image.open(io.BytesIO(rr.content))
    assert img.size == (1024, 1024)
    import numpy as np

    arr = np.asarray(img)
    assert set(np.unique(arr)).issubset({0, 255})
    assert float((arr == 255).mean()) == pytest.approx(float(fr["reference_fraction"]), abs=1e-6)


# ----------------------------------------------------------------------------------
# 9. benchmark numbers vs frozen CSVs
# ----------------------------------------------------------------------------------


def test_benchmark_numbers_and_crosschecks(client):
    r = client.get("/api/benchmark")
    assert r.status_code == 200
    b = r.json()
    assert b["available"] is True
    rows = load_rows()[POLICY_NAME]
    # independent recomputation from rows.csv inside the test
    errors = [float(rows[roi]["error_pp"]) for roi in ALL_ROIS]
    acc_errors = [float(rows[roi]["error_pp"]) for roi in ALL_ROIS if rows[roi]["accepted"] == "True"]
    costs = [float(rows[roi]["cost_proxy"]) for roi in ALL_ROIS]
    expected_all_region = sum(errors) / 12.0
    expected_acc_macro = (
        sum(sum(float(rows[roi]["error_pp"]) for roi in ALL_ROIS if roi.startswith(spec) and rows[roi]["accepted"] == "True")
            / sum(1 for roi in ALL_ROIS if roi.startswith(spec) and rows[roi]["accepted"] == "True") for spec in ("AsCast", "Q980_0h_WC", "Q980_9h_AC")) / 3.0
    )
    k = b["key_checks"]
    assert k["n_accepted"] == 11
    assert k["coverage"] == pytest.approx(11 / 12, abs=1e-12)
    assert k["accepted_mae_macro_pp"] == pytest.approx(8.200461334652372, abs=1e-6)
    assert k["accepted_mae_macro_pp"] == pytest.approx(expected_acc_macro, abs=1e-9)
    assert k["accepted_mae_pooled_pp"] == pytest.approx(sum(acc_errors) / 11.0, abs=1e-9)
    assert k["all_region_mae_macro_pp"] == pytest.approx(11.315176, abs=1e-5)
    assert k["all_region_mae_macro_pp"] == pytest.approx(expected_all_region, abs=1e-9)
    assert k["all_region_mae_pooled_pp"] == pytest.approx(expected_all_region, abs=1e-9)
    assert k["wrong_stop_fraction_of_all"] == pytest.approx(7 / 12, abs=1e-12)
    # macro over specimens of within-specimen conditional wrong-stop: (1/3 + 1/2 + 1) / 3 = 11/18
    assert k["wrong_stop_fraction_of_accepted"] == pytest.approx((1 / 3 + 1 / 2 + 1.0) / 3.0, abs=1e-12)
    assert k["total_cost_proxy_all_rois"] == pytest.approx(20552089.6, abs=1e-4)
    assert k["total_cost_proxy_all_rois"] == pytest.approx(sum(costs), abs=1e-6)
    assert "NOT an accepted-measurement metric" in b["all_region_mae_note"]

    # policy table and cross-checks
    assert len(b["main_policies"]) == 7
    names = [p["policy"] for p in b["main_policies"]]
    assert names == ["training_mean", "METRIX_fixed_low", "METRIX_fixed_high", "METRIX_se_calibrated", "METRIX_pair", "METRIX_high_pair", "METRIX_adaptive"]
    assert b["crosscheck"]["policies_summary_vs_rows_consistent"] is True
    assert b["crosscheck"]["policies_summary_mismatches"] == []
    assert b["crosscheck"]["summary_json_vs_rows_consistent"] is True
    assert b["crosscheck"]["summary_json_mismatches"] == []
    assert b["threshold_crosscheck"]["consistent"] is True
    main = {p["policy"]: p for p in b["main_policies"]}
    assert main["METRIX_pair"]["total_cost_proxy_all_rois"] == pytest.approx(10066329.6, abs=1e-4)
    assert main["METRIX_fixed_high"]["total_cost_proxy_all_rois"] == pytest.approx(130862284.8, abs=1e-3)
    assert main["METRIX_pair"]["all_region_mae_macro_pp"] == pytest.approx(main["METRIX_pair"]["accepted_mae_macro_pp"], abs=1e-12)
    assert main["training_mean"]["accepted_iou_macro"] is None
    assert main["METRIX_adaptive"]["percent_of_always_high_cost"] == pytest.approx(100.0 * 20552089.6 / 130862284.8, abs=1e-9)
    assert main["METRIX_adaptive"]["n_abstained"] == 1 and main["METRIX_adaptive"]["escalated_rois"] == 1

    # per-specimen results (from rows.csv)
    ps = {e["specimen"]: e for e in main["METRIX_adaptive"]["per_specimen"]}
    assert ps["AsCast"]["coverage"] == pytest.approx(0.75)
    assert ps["AsCast"]["accepted_mae_pp"] == pytest.approx(3.1691, abs=1e-4)
    assert ps["AsCast"]["total_cost_proxy"] == pytest.approx(13841203.2, abs=1e-3)
    as_cast_errors = [float(rows[roi]["error_pp"]) for roi in ALL_ROIS if roi.startswith("AsCast")]
    assert ps["AsCast"]["all_region_mae_pp"] == pytest.approx(sum(as_cast_errors) / len(as_cast_errors), abs=1e-9)
    assert ps["Q980_0h_WC"]["accepted_mae_pp"] == pytest.approx(8.3242, abs=1e-4)
    assert ps["Q980_9h_AC"]["accepted_mae_pp"] == pytest.approx(13.1081, abs=1e-4)
    assert ps["Q980_9h_AC"]["wrong_stop_fraction_of_accepted"] == pytest.approx(1.0)

    # equal-cost random: equal cost, NOT matched coverage
    rc = b["random_equal_cost"]
    assert rc["n_seeds"] == 20
    assert rc["matched_coverage_with_adaptive"] is False
    assert rc["coverage"]["mean"] == pytest.approx(1.0) and rc["coverage"]["sd"] == 0.0
    assert rc["total_cost_proxy_all_rois"]["mean"] == pytest.approx(20552089.6, abs=1e-3)
    assert rc["accepted_mae_macro_pp"]["mean"] == pytest.approx(11.266, abs=1e-3)
    assert 11.19 < rc["accepted_mae_macro_pp"]["mean"] < 11.34
    assert rc["accepted_mae_macro_pp"]["mean"] > k["accepted_mae_macro_pp"]
    assert rc["wrong_stop_fraction_of_all"]["mean"] == pytest.approx(2 / 3, abs=1e-9)

    # threshold sensitivity from budget_sweep.csv
    ts = b["threshold_sensitivity"]
    assert [p["threshold"] for p in ts] == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    t70 = next(p for p in ts if p["primary"])
    assert t70["threshold"] == 0.70
    assert t70["coverage"] == pytest.approx(11 / 12) and t70["accepted_mae_macro_pp"] == pytest.approx(8.200461, abs=1e-5)
    assert t70["escalated_rois"] == 1 and t70["total_cost_proxy_all_rois"] == pytest.approx(20552089.6, abs=1e-3)
    assert [p["escalated_rois"] for p in ts] == [12, 8, 8, 5, 1, 1, 1, 1, 1, 0]
    assert ts[0]["coverage"] == pytest.approx(0.25) and ts[-1]["coverage"] == pytest.approx(1.0)

    # random budget sweep k = 0..4
    rb = b["random_budget_sweep"]
    assert [p["k_per_fold"] for p in rb] == [0, 1, 2, 3, 4]
    assert rb[0]["accepted_mae_macro_mean_pp"] == pytest.approx(11.302019, abs=1e-4)
    assert rb[4]["accepted_mae_macro_mean_pp"] == pytest.approx(10.463864, abs=1e-4)
    assert rb[0]["total_cost_proxy_mean"] == pytest.approx(10066329.6, abs=1e-3)
    assert rb[4]["total_cost_proxy_mean"] == pytest.approx(135895449.6, abs=1e-2)
    assert [p["escalated_rois_mean"] for p in rb] == [0, 3, 6, 9, 12]

    # disclosures
    assert "not pristine" in b["outer_test_exposure_disclosure"]
    joined = " ".join(b["disclosures"])
    assert "OUTER-TEST EXPOSURE" in joined and "UNEQUAL COVERAGE" in joined and "NOT MATCHED ON COVERAGE" in joined
    assert "not measured acquisition time and not electron dose" in b["cost_note"]
    # source files available read-only
    assert all(f["available"] for f in b["files"])
    rr = client.get("/api/benchmark/source/policies_summary.csv")
    assert rr.status_code == 200 and b"METRIX_adaptive" in rr.content
    rr = client.get("/api/benchmark/source/error_cost_coverage.png")
    assert rr.status_code == 200 and rr.content[:8] == b"\x89PNG\r\n\x1a\n"
    assert client.get("/api/benchmark/source/rows.csv").status_code == 200
    assert client.get("/api/benchmark/source/..%2F..%2FREADME.md").status_code == 404
    assert client.get("/api/benchmark/source/not_a_file.csv").status_code == 404
    # cross-check with the module-level loader directly
    direct = benchmark_public(PATHS.results_dir)
    assert direct["key_checks"]["all_region_mae_macro_pp"] == pytest.approx(11.315176, abs=1e-5)


# ----------------------------------------------------------------------------------
# 10. export reflects actual selected state
# ----------------------------------------------------------------------------------


def _zip(resp) -> zipfile.ZipFile:
    assert resp.status_code == 200, resp.text
    assert resp.headers["content-type"] == "application/zip"
    return zipfile.ZipFile(io.BytesIO(resp.content))


def test_export_reflects_actual_selected_state(client):
    # ---- mid-replay state (only BSE-low acquired)
    st = start(client, ACCURATE_ROI)
    sid = st["session_id"]
    z = _zip(client.get(f"/api/export/{sid}?format=zip"))
    names = set(z.namelist())
    assert names == {
        "manifest.json", "trace.csv", "roi_summary.csv",
        f"observations/{ACCURATE_ROI}__bse_low.png",
        f"masks/{ACCURATE_ROI}__bse_low__otsu-mask.png",
        f"overlays/{ACCURATE_ROI}__bse_low__overlay.png",
    }
    manifest = json.loads(z.read("manifest.json"))
    assert manifest["observation_state"]["state"] == "awaiting_se_low"
    assert manifest["observation_state"]["decision"] is None
    assert manifest["evaluation_only"] is None and manifest["evaluation_included"] is False
    assert [a["id"] for a in manifest["assets"] if a["class"] == "acquired_observation"] == [f"observation:{ACCURATE_ROI}:bse_low"]
    trace_rows = list(csv.DictReader(io.StringIO(z.read("trace.csv").decode("utf-8"))))
    assert len(trace_rows) == 1 and trace_rows[0]["view"] == "bse_low" and trace_rows[0]["decision_after_step"] == ""
    summary = list(csv.DictReader(io.StringIO(z.read("roi_summary.csv").decode("utf-8"))))
    assert len(summary) == 1 and summary[0]["state"] == "awaiting_se_low" and summary[0]["reported_fraction"] == ""

    # ---- decided, accepted (after one step)
    st = step(client, sid)
    assert st["state"] == "decided" and st["decision"]["action"] == "ACCEPT"
    z = _zip(client.get(f"/api/export/{sid}?format=zip"))
    names = set(z.namelist())
    for expected in (
        "manifest.json", "trace.csv", "roi_summary.csv",
        f"observations/{ACCURATE_ROI}__bse_low.png", f"observations/{ACCURATE_ROI}__se_low.png",
        f"masks/{ACCURATE_ROI}__bse_low__otsu-mask.png", f"masks/{ACCURATE_ROI}__se_low__otsu-mask.png",
        f"overlays/{ACCURATE_ROI}__bse_low__overlay.png", f"overlays/{ACCURATE_ROI}__se_low__overlay.png",
    ):
        assert expected in names, expected
    assert not any(n.startswith("evaluation/") for n in names)
    for n in names:
        if n.endswith(".png"):
            assert z.read(n)[:8] == b"\x89PNG\r\n\x1a\n"
    manifest = json.loads(z.read("manifest.json"))
    assert manifest["evaluation_only"] is None
    assert manifest["provenance"]["policy"] == "METRIX_adaptive"
    assert manifest["provenance"]["engine"]["verification_vs_frozen_rows_csv"]["matched"] == 12
    assert manifest["provenance"]["fold"]["se_offset_pp"] == pytest.approx(-26.014459133148193, abs=1e-9)
    ids = manifest["identifiers"]
    assert f"observation:{ACCURATE_ROI}:bse_low" in ids["observation_ids"] and f"observation:{ACCURATE_ROI}:se_low" in ids["observation_ids"]
    assert all(a["units"] and a["provenance"] for a in manifest["assets"])
    assert manifest["observation_state"]["measurement"]["fraction"] == pytest.approx(st["measurement"]["fraction"], abs=1e-15)
    trace_rows = list(csv.DictReader(io.StringIO(z.read("trace.csv").decode("utf-8"))))
    assert [r["view"] for r in trace_rows] == ["bse_low", "se_low"]
    assert trace_rows[-1]["decision_after_step"] == "ACCEPT" and trace_rows[-1]["decision_reason"] == "accept_low_se_mask_agree"
    assert float(trace_rows[-1]["fused_fraction_reported"]) == pytest.approx(st["measurement"]["fraction"], abs=1e-12)
    assert float(trace_rows[-1]["cumulative_cost_proxy"]) == pytest.approx(st["cost"]["cumulative_cost_proxy"], abs=1e-6)
    summary = list(csv.DictReader(io.StringIO(z.read("roi_summary.csv").decode("utf-8"))))[0]
    assert summary["decision_action"] == "ACCEPT" and summary["accepted"] == "True"
    assert float(summary["reported_fraction"]) == pytest.approx(st["measurement"]["fraction"], abs=1e-12)
    assert summary["evaluation_included"] == "False" and "evaluation_error_pp" not in summary
    assert "no physical scale bar" in summary["scale_note"].lower()

    # ---- evaluation-only inclusion: refused before decision; included after
    z2 = _zip(client.get(f"/api/export/{sid}?format=zip&include_evaluation=1"))
    m2 = json.loads(z2.read("manifest.json"))
    assert m2["evaluation_included"] is True and m2["evaluation_only"]["evaluation_only"] is True
    assert f"evaluation/{ACCURATE_ROI}__reference-mask.png" in z2.namelist()
    assert f"evaluation/{ACCURATE_ROI}__reference-overlay.png" in z2.namelist()
    assert "evaluation/evaluation_only.json" in z2.namelist() and "evaluation/evaluation_only.csv" in z2.namelist()
    s2 = list(csv.DictReader(io.StringIO(z2.read("roi_summary.csv").decode("utf-8"))))[0]
    assert s2["evaluation_included"] == "True"
    ev = client.get(f"/api/evaluation/session/{sid}").json()
    assert float(s2["evaluation_error_pp"]) == pytest.approx(ev["actual"]["error_pp"], abs=1e-9)
    assert abs(float(s2["evaluation_reference_fraction"]) - 0.458143) < 1e-5

    # ---- JSON export reflects the same state
    rj = client.get(f"/api/export/{sid}?format=json")
    assert rj.status_code == 200
    j = rj.json()
    assert j["export_format"] == "metrix-workbench-roi-export-v1"
    assert j["evaluation_only"] is None and j["evaluation_included"] is False
    assert j["observation_state"]["decision"]["action"] == "ACCEPT"
    assert "trace.csv" in j["csv"] and "roi_summary.csv" in j["csv"]
    assert {a["class"] for a in j["assets"]} == {"acquired_observation", "predicted_mask", "overlay_png"}
    rj_eval = client.get(f"/api/export/{sid}?format=json&include_evaluation=1").json()
    assert rj_eval["evaluation_only"]["evaluation_only"] is True
    assert rj_eval["identifiers"]["evaluation_asset_ids"]

    # ---- export while not decided with include_evaluation is refused
    st_mid = start(client, ABSTAIN_ROI)
    sid_mid = st_mid["session_id"]
    assert client.get(f"/api/export/{sid_mid}?format=zip&include_evaluation=1").status_code == 409


def test_export_of_abstained_roi_withholds_candidate(client):
    frozen = frozen_adaptive(ABSTAIN_ROI)
    st = full(client, ABSTAIN_ROI)
    sid = st["session_id"]
    z = _zip(client.get(f"/api/export/{sid}?format=zip"))
    trace_text = z.read("trace.csv").decode("utf-8")
    summary_text = z.read("roi_summary.csv").decode("utf-8")
    manifest_text = z.read("manifest.json").decode("utf-8")
    summary = list(csv.DictReader(io.StringIO(summary_text)))[0]
    assert summary["decision_action"] == "ABSTAIN" and summary["accepted"] == "False"
    assert summary["reported_fraction"] == "" and summary["reported_fraction_percent"] == ""
    assert summary["measurement_status"] == "withheld"
    assert summary["evaluation_included"] == "False"
    for value in (frozen["prediction_fraction"], frozen["fused_low_se"], frozen["high_pred"], frozen["low_pred"], frozen["se_raw"], frozen["se_pred"]):
        assert value not in summary_text and value not in trace_text and value not in manifest_text, value
    rows = list(csv.DictReader(io.StringIO(trace_text)))
    assert [r["view"] for r in rows] == ["bse_low", "se_low", "bse_high"]
    assert rows[1]["decision_after_step"] == "REQUEST" and rows[1]["bse_low_fraction"] == ""
    assert rows[2]["decision_after_step"] == "ABSTAIN" and rows[2]["fused_fraction_reported"] == ""
    assert float(rows[2]["cumulative_cost_proxy"]) == pytest.approx(11114905.6, abs=1e-6)
    names = set(z.namelist())
    for view in ("bse_low", "se_low", "bse_high"):
        assert f"observations/{ABSTAIN_ROI}__{view}.png" in names
        assert f"masks/{ABSTAIN_ROI}__{view}__otsu-mask.png" in names
        assert f"overlays/{ABSTAIN_ROI}__{view}__overlay.png" in names
    assert not any("__se_high" in n for n in names)
    assert not any(n.startswith("evaluation/") for n in names)
    # with explicit include_evaluation the counterfactual values appear only in evaluation/ files and eval_* columns
    z_eval = _zip(client.get(f"/api/export/{sid}?format=zip&include_evaluation=1"))
    ev_only = json.loads(z_eval.read("evaluation/evaluation_only.json"))
    assert ev_only["evaluation_only"] is True
    assert ev_only["actual"]["prediction_fraction"] == pytest.approx(float(frozen["prediction_fraction"]), abs=1e-12)
    ev_csv = z_eval.read("evaluation/evaluation_only.csv").decode("utf-8")
    assert frozen["prediction_fraction"] in ev_csv
    # observation-state files in the eval-inclusive export are identical to the observation-only export
    for n in ("manifest.json", "trace.csv"):
        if n == "trace.csv":
            assert z_eval.read(n) == z.read(n)
        else:
            m_eval = json.loads(z_eval.read(n))
            m_obs = json.loads(z.read(n))
            assert m_eval["observation_state"] == m_obs["observation_state"]


# ----------------------------------------------------------------------------------
# 11. explicit error states & static UI
# ----------------------------------------------------------------------------------


def test_missing_data_is_reported_explicitly(tmp_path):
    missing = tmp_path / "no_processed_data_here"
    paths = EnginePaths(missing, PATHS.results_dir)
    app_bad = create_app(paths, eval_enabled=True, warmup=False)
    with TestClient(app_bad) as c:
        h = c.get("/api/health")
        assert h.status_code == 200 and h.json()["status"] == "degraded" and h.json()["engine_ready"] is False
        assert "not found" in h.json()["engine_error"]
        m = c.get("/api/meta")
        assert m.status_code == 503 and "not found" in m.json()["detail"]
        assert c.post("/api/replay/start", json={"roi": ACCURATE_ROI}).status_code == 503
        assert c.get("/api/evaluation/session/whatever").status_code == 403
        # benchmark files are independent of the missing processed data and still load
        b = c.get("/api/benchmark")
        assert b.status_code == 200 and b.json()["available"] is True


def test_static_ui_and_health_are_served(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and h["engine_ready"] is True and h["evaluation_enabled"] is True
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    html = r.text
    assert "METRIX" in html and "/static/app.js" in html and "/static/styles.css" in html
    js = client.get("/static/app.js")
    assert js.status_code == 200 and len(js.content) > 5000
    css = client.get("/static/styles.css")
    assert css.status_code == 200 and len(css.content) > 1000
    # the UI must never embed concept-mockup example values as results
    for blob in (html, js.text):
        for forbidden in ("20.83", "0.929", "5 µm", "5 µm", "5 &#181;m", "2.11 pp", "± 2.11"):
            assert forbidden not in blob, f"mockup value '{forbidden}' must not be embedded in the UI"


def test_benchmark_isolated_from_undecided_replay_session(client):
    """W3: /api/benchmark holds retrospective reference/error rows, clearly flagged; it never feeds replay state."""
    roi = WRONG_ACCEPT_ROI
    st = start(client, roi)
    sid = st["session_id"]
    assert st["state"] == "awaiting_se_low" and st["decided"] is False
    assert_no_evaluation_leak(st)
    assert "0.1932" not in json.dumps(st) and "20.861" not in json.dumps(st)
    b = client.get("/api/benchmark").json()
    assert b["retrospective"] is True and b["evaluation_only"] is True and b["contains_reference_annotations"] is True
    assert "never called by" in b["replay_isolation_note"]
    row = next(r for r in b["primary_roi_rows"] if r["roi"] == roi)
    assert row["reference_note"].startswith("evaluation-only")
    assert row["prediction_note"] == "accepted measurement"
    assert row["reference_fraction"] == pytest.approx(float(frozen_adaptive(roi)["reference_fraction"]), abs=1e-12)
    # calling the retrospective benchmark endpoint must not touch the undecided replay session or leak into observation state
    again = client.get(f"/api/replay/{sid}").json()
    for key in ("state", "decision", "measurement", "reliability", "history", "cost", "displayed_mask", "acquired", "observations"):
        assert again[key] == st[key], key
    assert_no_evaluation_leak(again)
    raw = json.dumps(again)
    for needle in ("reference_fraction", "error_pp", "wrong_stop", "primary_roi_rows", "labels/"):
        assert needle not in raw
    # evaluation endpoints remain closed before the decision is final, and the benchmark does not change the decision
    assert client.get(f"/api/evaluation/session/{sid}").status_code == 409
    assert client.get(f"/api/evaluation/session/{sid}/reference-mask.png").status_code == 409
    r2 = client.post(f"/api/replay/{sid}/auto").json()
    frozen = frozen_adaptive(roi)
    assert r2["state"] == "decided" and r2["decision"]["reason"] == frozen["reason"] and r2["decision"]["accepted"] is True
    assert r2["measurement"]["fraction"] == pytest.approx(float(frozen["prediction_fraction"]), abs=1e-12)
    assert_no_evaluation_leak(r2)
    # undecided abstention path (REQUEST state) also carries no evaluation fields
    mid = step(client, start(client, ABSTAIN_ROI)["session_id"])
    assert mid["state"] == "awaiting_bse_high" and mid["decision"]["action"] == "REQUEST"
    assert_no_evaluation_leak(mid)


def test_static_ui_result_values_are_bound_to_api_not_hardcoded(engine):
    """W1 + W2 guard: no benchmark/result literals in the static UI; charts bind to /api/benchmark values."""
    static = Path(__file__).resolve().parents[1] / "static"
    js = (static / "app.js").read_text(encoding="utf-8")
    html = (static / "index.html").read_text(encoding="utf-8")
    forbidden = [
        "8.20", "11.32", "11.27", "11.30", "10.46", "8.66", "10.19", "15.67", "14.26", "14.41",
        "0.9167", "0.92", "20.55M", "20,552", "0.9249", "0.9241", "0.5136", "45.53", "49.10",
        "40.18", "19.32", "20.86", "40.55", "21.50", "62.05", "12.51", "13.11", "8.32", "3.17",
        "0.583", "0.611", "0.521", "7 wrong", "T = 0.70", "T=0.70",
    ]
    for literal in forbidden:
        assert literal not in js, f"hard-coded result literal {literal!r} found in static/app.js"
    for literal in ["8.20", "0.9167", "11.32", "20.83", "0.929", "2.11 pp"]:
        assert literal not in html, f"hard-coded result literal {literal!r} found in static/index.html"
    # values are fetched from /api/benchmark and rendered through the API-derived facts helper
    assert "api('/api/benchmark')" in js
    assert "function benchFacts(b)" in js and "function thresholdText()" in js
    for binding in (
        "F.primMae", "F.allMae", "F.poolMae", "F.cov", "F.randMean", "F.pairMae", "F.highPairMae",
        "F.wrongAll", "F.wrongAcc", "F.threshold", "F.ctrlCov", "F.randCovShort", "F.costM", "F.plateauText",
    ):
        assert binding in js, f"UI does not bind {binding} from /api/benchmark"
    # W2: the error-coverage chart shows accepted-only AND all-region adaptive MAE at the same coverage,
    # the equal-cost random value at full coverage, and an explicit unequal-coverage label
    chart = js[js.index("function svgCoverageChart"):js.index("function svgCostChart")]
    assert "UNEQUAL COVERAGE" in chart
    assert "all-region candidate MAE" in chart and "accepted-only" in chart
    assert "Full-coverage controls & random" in chart
    for binding in ("F.allMae", "F.primMae", "F.randMean", "F.cov", "F.randCovShort", "F.ctrlCov", "F.pairMae", "F.highPairMae"):
        assert binding in chart, f"coverage chart missing API binding {binding}"
    # the cost chart and MAE chart also bind their annotations
    cost_chart = js[js.index("function svgCostChart"):js.index(" * About tab")]
    for binding in ("F.primMae", "F.allMae", "F.randMean", "F.threshold", "F.costM"):
        assert binding in cost_chart, f"cost chart missing API binding {binding}"
    mae_chart = js[js.index("function svgMaeChart"):js.index("function svgCoverageChart")]
    for binding in ("F.covShort", "F.ctrlCov", "F.randN", "F.threshold"):
        assert binding in mae_chart, f"MAE chart missing API binding {binding}"
    # the bindings resolve to the frozen values served by /api/benchmark (proves they are live, not dead code)
    b = benchmark_public(PATHS.results_dir)
    assert f"{b['primary']['accepted_mae_macro_pp']:.2f}" == "8.20"
    assert f"{b['primary']['all_region_mae_macro_pp']:.2f}" == "11.32"
    assert f"{b['primary']['accepted_mae_pooled_pp']:.2f}" == "8.66"
    assert f"{b['primary']['coverage']:.4f}" == "0.9167"
    assert f"{b['random_equal_cost']['accepted_mae_macro_pp']['mean']:.2f}" == "11.27"
    assert f"{b['main_policies'][1]['coverage']:.2f}" == "1.00"


# ----------------------------------------------------------------------------------
# 12. slow: full refit with fit_final_v1 (no cache) + Stage-1 partial evidence equivalence
# ----------------------------------------------------------------------------------


def test_full_refit_matches_frozen_rows_and_stage1_equivalence(engine):
    """Re-fit all fold models from scratch with fit_final_v1 and compare with frozen rows.csv."""
    fresh = ObservationEngine(PATHS, use_cache=False, verify=False)  # no cache read, no cache write
    fresh.warmup(force_refit=True)
    assert fresh.cache_status["loaded"] is False
    v = fresh.verification
    assert v["available"] is True and v["checked"] == 12 and v["matched"] == 12 and v["mismatches"] == []
    folds = {f["held_out"]: f for f in fresh.folds_public()}
    assert folds["AsCast"]["se_offset_fraction"] == pytest.approx(-0.26014459133148193, abs=1e-12)
    assert folds["Q980_0h_WC"]["se_offset_fraction"] == pytest.approx(-0.22998547554016113, abs=1e-12)
    assert folds["Q980_9h_AC"]["se_offset_fraction"] == pytest.approx(-0.17756831645965576, abs=1e-12)

    # Stage-1 partial evidence built by the adapter (low + se only) equals the engine's full evidence fields
    for region in fresh.regions:
        roi = region["roi"]
        model = fresh._fold_model_for_roi(roi)
        session = fresh.create_session(roi)
        session.acquired = ["bse_low", "se_low"]
        built = fresh._step1_evidence(session)
        partial = built["partial"]
        full_ev = model.evidence(region, fresh.store)
        for field in ("low_pred", "se_raw", "se_pred", "fused_low_se", "mask_iou_low_se", "mask_risk_low_se", "low_cost", "se_cost"):
            assert getattr(partial, field) == pytest.approx(getattr(full_ev, field), abs=1e-15), (roi, field)
        assert partial.high_mask is None and partial.high_pred != partial.high_pred  # NaN: BSE-high not evaluated
        assert np.array_equal(partial.low_mask, full_ev.low_mask) and np.array_equal(partial.se_mask, full_ev.se_mask)

    # full replay on the freshly fitted engine equals frozen rows for the two headline cases
    for roi in (ACCURATE_ROI, ABSTAIN_ROI, WRONG_ACCEPT_ROI):
        session = fresh.auto(fresh.start(roi))
        pub = fresh.public_state(session)
        fr = frozen_adaptive(roi)
        assert pub["decision"]["reason"] == fr["reason"]
        assert pub["decision"]["accepted"] == (fr["accepted"] == "True")
        assert pub["cost"]["cumulative_cost_proxy"] == pytest.approx(float(fr["cost_proxy"]), abs=1e-6)


import numpy as np  # noqa: E402  (used in the slow test above and helper checks)
