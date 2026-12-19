"""Checks of ours.measure with --rule fitted (the preregistered fitted risk check, kept for
comparison; the default agreement rule is checked in test_ours_agreement), on the starter's
synthetic demo with the fabricated outer cache and hand-built risk models of
test_ours_policy: dataset mode from the cache equals ours.policy's
rule on every region of both arms; accept, request-then-accept and abstain end to end (console
lines, plain bound, card, overlay, appended decision log); labels read only with --evaluate and
only after the log is written; the model path runs the model only on requested views; image-file
mode refuses bad images, refuses --evaluate and prints REQUEST for a view not supplied (stub
model); the tool's predictor reproduces ours.predict's cache exactly (random-weight U-Net, CPU);
no torch import from the cache."""

import contextlib
import csv
import io
import json
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("matplotlib")

import cv2  # noqa: E402

from reliable_sem.core import Dataset  # noqa: E402
from reliable_sem.demo import make_demo  # noqa: E402
from ours import card, measure, policy  # noqa: E402
from ours import reliability as rel  # noqa: E402
from ours.common import REPO_ROOT, cache_dir  # noqa: E402
from test_ours_policy import members, risk_doc, write_outer_cache  # noqa: E402

SIDE = 128
BSE = ("bse_low", "bse_high")
PREREG = ("bse_low", "se_low", "bse_high")
STATES = ("bse_low", "bse_low+se_low", "bse_low+se_low+bse_high", "bse_low+bse_high")
FOLDS = ("outer_synthetic_0", "outer_synthetic_1", "outer_synthetic_2")
LABEL_WORDS = ("reference", "label", "actual error", "evaluation", "right decision", "wrong decision")


def bound_of(fold, state):
    return 3.0 + STATES.index(state) + 0.1 * FOLDS.index(fold)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("measure")
    data = root / "demo"
    make_demo(data, side=SIDE)
    write_outer_cache(data, root / "cache", 0)
    risk = root / "risk_models.json"
    risk.write_text(json.dumps(risk_doc()))
    calib = root / "calibration.csv"
    with calib.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["fold", "state", "roi", "error_pp"])
        for fold in FOLDS:
            for state in STATES:
                for j in range(8):
                    w.writerow([fold, state, f"cal{j}", bound_of(fold, state) - 0.3 * j])
    return {"root": root, "data": data, "cache": root / "cache", "risk": risk, "calib": calib,
            "runs": root / "runs"}


def common(w, out):
    """The fitted rule (--rule fitted; the default is the agreement rule, tests/test_ours_agreement.py)."""
    return ["--rule", "fitted", "--data", str(w["data"]), "--cache-root", str(w["cache"]), "--risk-models",
            str(w["risk"]), "--calibration", str(w["calib"]), "--runs", str(w["runs"]), "--out", str(out),
            "--dpi", "50"]


def quiet(argv):
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        r = measure.run(argv)
    return r, buf.getvalue().splitlines()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def no_outputs(monkeypatch):
    monkeypatch.setattr(measure, "save_card", lambda path, dpi, **kw: None)
    monkeypatch.setattr(measure, "save_overlay", lambda *a, **k: None)


def capture_cards(monkeypatch):
    figs = []
    real = card.card_figure

    def keep(**kw):
        figs.append(real(**kw))
        return figs[-1]

    monkeypatch.setattr(card, "card_figure", keep)
    return figs


def fig_texts(fig):
    from matplotlib.text import Text

    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


# ------------------------------------------------------------ dataset mode


def policy_outcomes(w, arm):
    """ours.policy.run_fold at B100 on every fold (cap 4 of 4: it never binds)."""
    doc = json.loads(w["risk"].read_text())
    out = {}
    for held, _, test in Dataset(w["data"]).folds():
        fold = f"outer_{held}"
        d = cache_dir(w["cache"], fold, 0)
        meta = json.loads((d / "meta.json").read_text())
        sources = {r["roi"]: policy.RegionSource(d, r, meta["entries"]) for r in test}
        for o in policy.run_fold(test, sources, rel.chosen_models(doc, fold), arm, "B100", {}):
            out[o["roi"]] = o
    return out


PATHS = {BSE: {(1, "accept"), (2, "accept"), (2, "abstain")},
         PREREG: {(1, "accept"), (2, "accept"), (3, "accept"), (3, "abstain")}}


@pytest.mark.parametrize("arm", [BSE, PREREG], ids=["bse only", "preregistered"])
def test_from_cache_equals_the_policy_rule_on_every_region(world, tmp_path, monkeypatch, arm):
    no_outputs(monkeypatch)
    kinds = set()
    for roi, o in policy_outcomes(world, arm).items():
        r, _ = quiet(["--roi", roi, "--from-cache", "--arm", *arm, *common(world, tmp_path)])
        assert r["final_state"] == rel.state_name(o["final_state"]) and r["stage"] == o["stage"]
        assert r["estimate"] == o["estimate"] and r["predicted_error_pp"] == o["predicted_error_pp"]
        assert r["accepted"] == o["accepted"]
        assert [(s["state"], s["decision"], s["reason"]) for s in r["steps"]] == [
            (rel.state_name(s["state"]), s["decision"], s["reason"]) for s in o["steps"]]
        kinds.add((r["stage"], r["decision"].split()[0]))
    assert PATHS[arm] <= kinds  # every path is exercised


CASES = {  # BSE-only arm, fold outer_synthetic_0 (stage bases of test_ours_policy.DESIGN)
    "synthetic_0_0": ("accept", ["predicted error 2.00 pp is at most 5 pp; accepted"], "bse_low", 1.0),
    "synthetic_0_2": ("accept", ["predicted error 9.00 pp is above 5 pp; requested bse_high",
                                 "predicted error 4.00 pp is at most 5 pp; accepted"], "bse_low+bse_high", 21.0),
    "synthetic_0_3": ("abstain", ["predicted error 9.00 pp is above 5 pp; requested bse_high",
                                  "predicted error 8.00 pp is above 5 pp and the arm has no further view; abstained"],
                      "bse_low+bse_high", 1 + 1e-5 / 3e-7),
}


@pytest.mark.parametrize("roi", list(CASES))
def test_accept_request_abstain_end_to_end(world, tmp_path, capsys, monkeypatch, roi):
    figs = capture_cards(monkeypatch)
    decision, reasons, state, cost = CASES[roi]
    r = measure.run(["--roi", roi, "--from-cache", *common(world, tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    assert r["decision"] == decision and r["final_state"] == state
    assert [s["reason"] for s in r["steps"]] == reasons
    assert lines[-1] == card.CROP_NOTE == "Area fraction of this crop, not a bulk volume fraction."
    assert f"decision: {decision.upper()}" in lines and f"reason: {reasons[-1]}" in lines
    tail = "" if decision == "accept" else " (not accepted)"
    assert f"carbide area fraction {100 * r['estimate']:.1f} %{tail}" in lines
    assert f"predicted error {r['predicted_error_pp']:.1f} pp (tolerance 5 pp)" in lines
    assert f"cost so far: {cost:.1f} low-view units (1 = one bse_low image of this region)" in lines
    bound = bound_of("outer_synthetic_0", state)
    assert f"largest cross-fitted error seen at this state on the training specimens: {bound:.1f} pp (8 regions)" \
        in lines
    assert r["bound_pp"] == pytest.approx(bound)
    if len(reasons) == 2:
        assert any(x.startswith("step 1") and x.endswith("REQUEST bse_high") for x in lines)
    out = "\n".join(lines)
    assert "±" not in out and "evaluation" not in out
    # the card: written, label-free, the point prediction not shown as a bound
    assert r["card"].is_file() and r["overlay"].is_file()
    img = cv2.imdecode(np.frombuffer(r["card"].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (card.HEIGHT // 2, card.WIDTH // 2, 3)  # --dpi 50
    texts = fig_texts(figs[-1])
    assert not [t for t in texts for w in LABEL_WORDS if w in t.lower()]
    assert not [t for t in texts if "≤" in t]
    assert any(t.startswith(f"predicted error {r['predicted_error_pp']:.1f} pp, ") for t in texts)
    tiles = sorted(ax.get_label() for ax in figs[-1].axes if ax.get_label().startswith("tile "))
    assert tiles == ["tile bse_high", "tile bse_low", "tile disagreement", "tile fused"]  # the arm's views only
    # labelled as the preregistered check that failed, on the console and on the card
    assert measure.FITTED_WORDS in lines and "2 and 3 wrong accepts" in measure.FITTED_WORDS
    assert measure.FITTED_BANNER in texts


def test_decision_log_rows_are_appended_with_e4_columns(world, tmp_path, monkeypatch):
    no_outputs(monkeypatch)
    log = tmp_path / "decision_log.csv"
    r1, _ = quiet(["--roi", "synthetic_0_2", "--from-cache", *common(world, tmp_path)])
    r2, _ = quiet(["--roi", "synthetic_0_0", "--from-cache", *common(world, tmp_path)])
    with log.open(encoding="utf-8", newline="") as f:
        header = next(csv.reader(f))
    assert tuple(header) == measure.LOG_FIELDS and tuple(header[:len(policy.DECISION_FIELDS)]) == policy.DECISION_FIELDS
    rows = read_csv(log)
    assert len(rows) == 3
    assert [(x["roi"], x["step"], x["state"], x["decision"]) for x in rows] == [
        ("synthetic_0_2", "1", "bse_low", "request bse_high"), ("synthetic_0_2", "2", "bse_low+bse_high", "accept"),
        ("synthetic_0_0", "1", "bse_low", "accept")]
    assert all(x["level"] == "B100" and x["fold"] == "outer_synthetic_0" and x["high_cap"] == "1"
               and x["arm"] == "bse_low -> bse_high" and x["maps_from"].startswith("cache ") for x in rows)
    assert rows[1]["model"] == "tta_spread" and rows[1]["model_inputs"].startswith("tta_spread=")
    assert float(rows[1]["cost_charged_so_far"]) == pytest.approx(21 * 5e-7 * 1e6 * SIDE * SIDE)
    assert float(rows[1]["estimate"]) == r1["estimate"] and float(rows[2]["predicted_error_pp"]) == r2["predicted_error_pp"]
    log.write_text("other,columns\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="other columns"):
        quiet(["--roi", "synthetic_0_0", "--from-cache", *common(world, tmp_path)])


def test_labels_only_with_evaluate_and_after_the_log(world, tmp_path, monkeypatch):
    figs = capture_cards(monkeypatch)
    reads = []
    real_label, real_load = Dataset.label, np.load

    def label(self, roi):
        rows = read_csv(tmp_path / "decision_log.csv")
        reads.append((roi, [x["roi"] for x in rows]))  # the decision is logged before the label is read
        return real_label(self, roi)

    def guarded_load(file, *a, **k):
        if "labels" in str(file).replace("\\", "/").split("/") and not reads:
            raise AssertionError(f"label file opened outside Dataset.label: {file}")
        return real_load(file, *a, **k)

    monkeypatch.setattr(Dataset, "label", label)
    monkeypatch.setattr(np, "load", guarded_load)
    r, lines = quiet(["--roi", "synthetic_0_3", "--from-cache", *common(world, tmp_path)])
    assert reads == [] and r["reference_fraction"] is None and r["error_pp"] is None
    assert not [x for x in lines if not x.startswith("wrote ") and ("label" in x or "evaluation" in x)]
    r, lines = quiet(["--roi", "synthetic_0_3", "--from-cache", "--evaluate", *common(world, tmp_path)])
    assert reads == [("synthetic_0_3", ["synthetic_0_3"] * 4)]
    truth = real_label(Dataset(world["data"]), "synthetic_0_3")
    assert r["reference_fraction"] == pytest.approx(truth.mean())
    assert r["error_pp"] == pytest.approx(abs(r["estimate"] - truth.mean()) * 100)
    assert any(x.startswith("evaluation: label fraction") for x in lines) and lines[-1] == card.CROP_NOTE
    assert "evaluation card: reference shown" in fig_texts(figs[-1])


def test_budget_level_and_refusals_in_dataset_mode(world, tmp_path, monkeypatch):
    no_outputs(monkeypatch)
    r, _ = quiet(["--roi", "synthetic_0_2", "--from-cache", "--level", "B50", *common(world, tmp_path)])
    assert r["decision"] == "abstain" and r["steps"][-1]["reason"].endswith(
        "the high-dwell cap of this fold (0 of 1 regions at B50) is used up; abstained")
    r, _ = quiet(["--roi", "synthetic_0_2", "--from-cache", "--level", "B0", *common(world, tmp_path)])
    assert r["steps"][-1]["reason"].endswith("budget level B0 allows no extra view; abstained")
    bad = [(["--roi", "nowhere", "--from-cache"], "unknown region"),
           (["--roi", "synthetic_0_2", "--fold", "outer_synthetic_1", "--from-cache"], "held out only in"),
           (["--roi", "synthetic_0_2", "--from-cache", "--high", "x.png"], "for image files"),
           (["--roi", "synthetic_0_2", "--from-cache", "--arm", "se_low", "bse_low"], "--arm"),
           (["--roi", "synthetic_0_2", "img.png"], "not both"),
           ([], "not both")]
    for args, message in bad:
        with pytest.raises(SystemExit, match=message):
            quiet([*args, *common(world, tmp_path)])
    calib = tmp_path / "calibration.csv"
    calib.write_text("fold,state,roi,error_pp\nouter_synthetic_0,bse_low,a,1.0\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="no calibration row of fold outer_synthetic_0 at state bse_low\\+bse_high"):
        quiet(["--roi", "synthetic_0_2", "--from-cache", *common(world, tmp_path), "--calibration", str(calib)])


# -------------------------------------------------------- model, stubbed


class CacheModel:
    """Stand-in for ModelPredictor: returns the cached map and entry of the image it is given
    (found by its bytes), and records which views it was run on."""

    def __init__(self, world):
        self.lookup, self.calls = {}, []
        ds = Dataset(world["data"])
        for held, _, test in ds.folds():
            d = cache_dir(world["cache"], f"outer_{held}", 0)
            meta = json.loads((d / "meta.json").read_text())
            for r in test:
                for v in ("bse_low", "se_low", "bse_high"):
                    key = ds.image(r["roi"], v).tobytes()
                    self.lookup[key] = (f"{r['roi']}__{v}", np.load(d / f"{r['roi']}__{v}.npy"),
                                        meta["entries"][f"{r['roi']}__{v}"])

    def factory(self, final_path, fold, seed, device="cuda", tta_batch=4):
        self.training_rois, self.sha256, self.device = (), "0" * 64, "stub"
        return self

    def __call__(self, image):
        name, p, entry = self.lookup[np.asarray(image).tobytes()]
        self.calls.append(name)
        return p.copy(), dict(entry)

    def close(self):
        self.calls.append("closed")


def test_model_path_runs_the_model_only_on_requested_views(world, tmp_path, monkeypatch):
    no_outputs(monkeypatch)
    stub = CacheModel(world)
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    for roi, arm in (("synthetic_0_0", BSE), ("synthetic_0_2", BSE), ("synthetic_0_1", PREREG)):
        stub.calls.clear()
        r, _ = quiet(["--roi", roi, "--arm", *arm, *common(world, tmp_path)])
        cached, _ = quiet(["--roi", roi, "--from-cache", "--arm", *arm, *common(world, tmp_path)])
        assert stub.calls == [f"{roi}__{v}" for v in arm[:r["stage"]]] + ["closed"]
        for k in ("decision", "final_state", "estimate", "predicted_error_pp"):
            assert r[k] == cached[k]
        assert all(s["maps_from"].startswith("model ") for s in r["steps"])


# ----------------------------------------------------------- image files


class SpreadModel:
    """Stand-in for ModelPredictor on image files: map = image / 255; member fractions with
    the next population std from `spreads` (the stage-model risk = 1000 x tta_spread)."""

    def __init__(self, spreads):
        self.spreads, self.calls, self.made = list(spreads), [], 0

    def factory(self, final_path, fold, seed, device="cuda", tta_batch=4):
        self.made += 1
        self.sha256, self.device = "0" * 64, "stub"
        return self

    def __call__(self, image):
        self.calls.append(image.shape)
        p = (np.asarray(image, np.float32) / 255).astype(np.float16)
        f50 = float((p.astype(np.float32) > 0.5).mean())
        return p, {"member_fraction_p50": members(f50, self.spreads.pop(0)), "fraction_p50": f50}

    def close(self):
        pass


def write_views(world, tmp_path, roi="synthetic_0_2"):
    ds = Dataset(world["data"])
    (tmp_path / "in").mkdir(exist_ok=True)
    paths = {}
    for v in ("bse_low", "bse_high", "se_low"):
        paths[v] = tmp_path / "in" / f"{v}.png"
        assert cv2.imwrite(str(paths[v]), ds.image(roi, v))
    return paths


def files_args(world, tmp_path, *extra, fold="outer_synthetic_0"):
    return [*extra, "--fold", fold, *common(world, tmp_path)]


def test_file_mode_requests_a_view_that_was_not_supplied(world, tmp_path, monkeypatch):
    paths = write_views(world, tmp_path)
    stub = SpreadModel([0.009])  # bse_low: predicted error 9 pp
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    r, lines = quiet(files_args(world, tmp_path, str(paths["bse_low"])))
    assert r["decision"] == "request bse_high" and r["missing_view"] == "bse_high" and r["final_state"] == "bse_low"
    assert [s["reason"] for s in r["steps"]] == ["predicted error 9.00 pp is above 5 pp; requested bse_high"]
    assert "decision: REQUEST bse_high" in lines
    assert "REQUEST bse_high: bse_high was not supplied; acquire it and run again with --high" in lines
    assert stub.calls == [(SIDE, SIDE)]  # nothing was predicted or guessed for bse_high
    assert "cost: not reported (dwell unknown; give --dwell VIEW=SECONDS for every view of the arm)" in lines
    assert ("The risk models were fitted for the training specimens of outer_synthetic_0 (the training specimens of "
            "outer_synthetic_0); an image from a different material or microscope is outside what was tested.") in lines
    assert any("outside what was tested" in x and "1024 x 1024" in x for x in lines)  # 128 px demo images
    assert f"largest cross-fitted error seen at this state on the training specimens: {bound_of(FOLDS[0], 'bse_low'):.1f}" \
           " pp (8 regions)" in lines and lines[-1] == card.CROP_NOTE
    assert not [x for x in lines if "cost so far" in x]
    row = read_csv(tmp_path / "decision_log.csv")[-1]
    assert row["decision"] == "request bse_high" and row["cost_charged_so_far"] == row["cost_se_free_so_far"] == ""
    assert row["images"] == f"bse_low={paths['bse_low'].as_posix()}" and row["specimen"] == ""
    assert r["card"].is_file() and r["overlay"].is_file()

    stub = SpreadModel([0.009, 0.003])  # bse_low + bse_high: -10 + 1000 (0.009 + 0.003) = 2 pp
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    r, lines = quiet(files_args(world, tmp_path, str(paths["bse_low"]), "--high", str(paths["bse_high"]),
                                "--se", str(paths["se_low"]), "--dwell", "bse_low=5e-7", "bse_high=1e-5"))
    assert r["decision"] == "accept" and r["final_state"] == "bse_low+bse_high" and r["missing_view"] is None
    assert r["steps"][-1]["reason"] == "predicted error 2.00 pp is at most 5 pp; accepted"
    assert "views used: bse_low + bse_high" in lines and "note: se_low supplied but not in the arm; not used" in lines
    assert "cost so far: 21.0 low-view units (1 = one bse_low image of this region)" in lines

    stub = SpreadModel([0.009])
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    r, lines = quiet(files_args(world, tmp_path, str(paths["bse_low"]), "--high", str(paths["bse_high"]),
                                "--arm", *PREREG))
    assert r["decision"] == "request se_low" and stub.calls == [(SIDE, SIDE)]
    assert "REQUEST se_low: se_low was not supplied; acquire it and run again with --se" in lines


def test_file_mode_refuses_bad_images_and_evaluate(world, tmp_path, monkeypatch):
    paths = write_views(world, tmp_path)
    stub = SpreadModel([])
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    rgb = tmp_path / "rgb.png"
    cv2.imwrite(str(rgb), np.dstack([Dataset(world["data"]).image("synthetic_0_2", "bse_low")] * 3))
    tiny = tmp_path / "tiny.png"
    cv2.imwrite(str(tiny), np.zeros((40, 40), np.uint8))
    floats = tmp_path / "floats.npy"
    np.save(floats, np.zeros((SIDE, SIDE), np.float32))
    other = tmp_path / "other.png"
    cv2.imwrite(str(other), np.zeros((SIDE, SIDE + 8), np.uint8))
    low = str(paths["bse_low"])
    bad = [([str(rgb)], "not a 2-D grayscale image"),
           ([str(tiny)], "between 65 and 2048 px"),
           ([str(floats)], "pixel type float32"),
           ([str(tmp_path / "missing.png")], "not found"),
           ([low, "--high", str(other)], "must have the size of the bse_low image"),
           ([low, "--evaluate"], "--evaluate needs a dataset region"),
           ([low, "--from-cache"], "--from-cache needs a dataset region"),
           ([low, "--arm", "bse_low", "se_high"], "image files can supply"),
           ([low, "--dwell", "bse_low=5e-7"], "dwell of every view"),
           ([low, "--dwell", "bse_low=0", "bse_high=1e-5"], "positive dwell")]
    for args, message in bad:
        with pytest.raises(SystemExit, match=message):
            quiet(files_args(world, tmp_path, *args))
    with pytest.raises(SystemExit, match="outer folds only"):
        quiet(files_args(world, tmp_path, low, fold="inner_synthetic_0"))
    with pytest.raises(SystemExit, match="--fold is required"):
        quiet([low, *common(world, tmp_path)])
    with pytest.raises(SystemExit, match="would overwrite an input image"):  # card bse_low.png next to the input
        quiet([low, "--fold", "outer_synthetic_0", *common(world, paths["bse_low"].parent)])
    assert paths["bse_low"].stat().st_size > 0 and stub.made == 0  # every refusal comes before a model is loaded


# ------------------------------------------------------------ real code


def test_predictor_reproduces_the_predict_cache(world, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    from ours import predict
    from ours.common import SETTINGS, resolve_fold
    from ours.model import build_model

    fold, ds = "outer_synthetic_0", Dataset(world["data"])
    run = tmp_path / "runs" / fold / "seed0"
    run.mkdir(parents=True)
    torch.manual_seed(0)
    spec = resolve_fold(ds, fold)
    torch.save({"model": build_model("resnet34", weights=None).state_dict(), "fold": fold, "seed": 0,
                "settings": dict(SETTINGS), "config": {"training_rois": spec.train_rois}}, run / "final.pt")
    cache = tmp_path / "cache"
    with contextlib.redirect_stdout(io.StringIO()):
        assert predict.main(["--data", str(world["data"]), "--fold", fold, "--seed", "0", "--out-root",
                             str(tmp_path / "runs"), "--cache-root", str(cache), "--device", "cpu"]) == 0
    meta = json.loads((cache / fold / "seed0" / "meta.json").read_text())
    tool = measure.ModelPredictor(run / "final.pt", fold, 0, "cpu")
    assert tool.training_rois == tuple(spec.train_rois) and tool.sha256 == meta["checkpoint_sha256"]
    for roi, view in (("synthetic_0_1", "bse_low"), ("synthetic_0_3", "bse_high")):
        p, entry = tool(ds.image(roi, view))
        cached = np.load(cache / fold / "seed0" / f"{roi}__{view}.npy")
        assert p.dtype == np.float16 and np.array_equal(p, cached)
        e = meta["entries"][f"{roi}__{view}"]
        assert entry["member_fraction_p50"] == e["member_fraction_p50"]
        assert entry["fraction_p50"] == e["fraction_p50"] and entry["shape"] == e["shape"]
    tool.close()
    with pytest.raises(SystemExit, match="is fold outer_synthetic_0 seed 0, not outer_synthetic_1"):
        measure.ModelPredictor(run / "final.pt", "outer_synthetic_1", 0, "cpu")


def test_from_cache_never_imports_torch(world, tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from ours import measure; measure.main(sys.argv[2:]); "
            "print('TORCH', sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src"), "--roi", "synthetic_0_2",
                           "--from-cache", *common(world, tmp_path)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.strip().splitlines()
    assert lines[-1] == "TORCH []" and lines[-2] == card.CROP_NOTE
