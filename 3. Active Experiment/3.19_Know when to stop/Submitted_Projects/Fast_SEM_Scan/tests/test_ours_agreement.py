"""Checks of the agreement rule (E12) as the default of the one-field tool ours.measure.

On the starter's synthetic demo with a fabricated three-seed outer cache: dataset mode from the
cache equals ours.agreement applied directly to the cached maps on every region, and every path
(accept at the fast scan, accept after the slow scan, abstain) is taken; console lines, the
appended agreement log and the card; labels read only with --evaluate and only after the log is
written; options of the other rule refused; the model path runs the three models only on
requested views; image-file mode prints REQUEST bse_high when the slow scan is needed and not
supplied (nothing guessed), and notes sizes and bit depths outside what was tested; the card's
text does not overlap; no torch import from the cache; the E12 script uses the same functions.

On the real cache (skipped without it): the tool reproduces results/e12_seed_agreement_rule
exactly on all 12 fields at every tau of the sweep (decision, per-seed fractions, modes,
estimates, ranges, beam), and its evaluation matches E12's errors.
"""

import contextlib
import csv
import importlib.util
import io
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("matplotlib")

import cv2  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from reliable_sem.core import Dataset  # noqa: E402
from reliable_sem.demo import make_demo  # noqa: E402
from ours import agreement, card, fuse, measure  # noqa: E402
from ours.common import REPO_ROOT, cache_dir, index_sha256  # noqa: E402

SIDE = 128
SEEDS = agreement.SEEDS
LABEL_WORDS = ("reference", "label", "actual error", "evaluation", "right decision", "wrong decision")
# demo region index -> (extra carbide in % of the field, per seed, on bse_low; the same on bse_high)
DESIGN = {
    0: ((1.0, 1.5, 2.0), (1.0, 1.0, 1.0)),  # fast range 1 pp: accept at the fast scan
    1: ((0.0, 3.0, 6.0), (1.0, 1.5, 2.0)),  # fast range 6 pp, fused range 1 pp: accept after the slow scan
    2: ((0.0, 3.0, 6.0), (0.0, 2.0, 5.0)),  # fused range 5 pp: abstain
    3: ((2.0, 2.0, 4.3), (2.0, 2.0, 2.0)),  # fast range 2.3 pp: accept at 2.5, not at 2.0
}
PATH_OF = {0: ("accept", 1), 1: ("accept", 2), 2: ("abstain", 2), 3: ("accept", 1)}


def seed_maps_of(lab, i, seed):
    fast_pct, slow_pct = DESIGN.get(i, ((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)))
    bg = np.random.default_rng([seed, i]).permutation(np.flatnonzero(~lab))
    a, h = round(fast_pct[seed] / 100 * lab.size), round(slow_pct[seed] / 100 * lab.size)
    low = np.where(lab, 0.8, 0.2)
    low.flat[bg[:a]] = 0.8  # false carbide on bse_low only: (0.8 + 0) / 2 < 0.5 after fusion
    high = np.where(lab, 1.0, 0.0)
    high.flat[bg[a:a + h]] = 1.0  # false carbide on bse_high: (0.2 + 1) / 2 > 0.5 after fusion
    return {"bse_low": low.astype(np.float16), "bse_high": high.astype(np.float16)}


def write_seed_cache(data, root):
    ds = Dataset(data)
    index = [r["roi"] for r in ds.regions]
    for held, train, test in ds.folds():
        fold = f"outer_{held}"
        for seed in SEEDS:
            d = cache_dir(root, fold, seed)
            d.mkdir(parents=True, exist_ok=True)
            entries = {}
            for r in test:
                maps = seed_maps_of(ds.label(r["roi"]), index.index(r["roi"]), seed)
                for view, p in maps.items():
                    np.save(d / f"{r['roi']}__{view}.npy", p)
                    entries[f"{r['roi']}__{view}"] = {"fraction_p50": float((p.astype(np.float32) > 0.5).mean())}
            meta = {"fold": fold, "seed": seed, "data_index_sha256": index_sha256(data),
                    "predict_rois": [r["roi"] for r in test], "training_rois": [r["roi"] for r in train],
                    "entries": entries}
            (d / "meta.json").write_text(json.dumps(meta))


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("agreement")
    data = root / "demo"
    make_demo(data, side=SIDE)
    write_seed_cache(data, root / "cache")
    return {"root": root, "data": data, "cache": root / "cache", "runs": root / "runs"}


def common(w, out):
    return ["--data", str(w["data"]), "--cache-root", str(w["cache"]), "--runs", str(w["runs"]), "--out", str(out),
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
    real = card.agreement_card_figure

    def keep(**kw):
        figs.append(real(**kw))
        return figs[-1]

    monkeypatch.setattr(card, "agreement_card_figure", keep)
    return figs


def fig_texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def expected(w, roi, tau):
    """ours.agreement applied directly to the cached maps of the three seeds."""
    ds = Dataset(w["data"])
    region = next(r for r in ds.regions if r["roi"] == roi)
    maps = {v: [np.load(cache_dir(w["cache"], f"outer_{region['specimen']}", k) / f"{roi}__{v}.npy")
                for k in SEEDS] for v in ("bse_low", "bse_high")}
    fast = [agreement.fast_fraction(m)[0] for m in maps["bse_low"]]
    fused = [agreement.fused_fraction(f, s) for f, s in zip(maps["bse_low"], maps["bse_high"])]
    d = agreement.decide(fast, [f for f, _ in fused], tau)
    return d, fast, fused


# ------------------------------------------------------------ the shared rule


def test_the_e12_script_uses_the_shared_rule():
    path = REPO_ROOT / "scripts" / "e12_seed_agreement_rule.py"
    spec = importlib.util.spec_from_file_location("e12_shared_check", path)
    e12 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e12)
    for name in ("mean3", "range_pp", "decide", "charged", "fused_fraction", "SEEDS", "NAMED_TAU", "FAST", "SLOW",
                 "FUSED"):
        assert getattr(e12, name) is getattr(agreement, name), name


def test_fast_fraction_is_the_single_view_estimate():
    p = np.random.default_rng(1).random((96, 96)).astype(np.float16)
    assert agreement.fast_fraction(p) == (float(np.mean(p.astype(np.float32) > 0.5)), "single")


# ------------------------------------------------------------ dataset mode


@pytest.mark.parametrize("tau", [2.0, 2.5])
def test_from_cache_equals_the_rule_on_every_region(world, tmp_path, monkeypatch, tau):
    no_outputs(monkeypatch)
    paths = set()
    for r in Dataset(world["data"]).regions:
        got, _ = quiet(["--roi", r["roi"], "--from-cache", "--tau", str(tau), *common(world, tmp_path)])
        d, fast, fused = expected(world, r["roi"], tau)
        assert got["e12_decision"] == d["decision"] and got["stage"] == d["stage"]
        assert got["accepted"] == d["accepted"] and got["slow_scan"] == d["slow_scan"]
        assert got["estimate"] == d["final_estimate"] and got["fast_fractions"] == fast
        assert got["fast_range_pp"] == d["fast_range_pp"] and got["fused_range_pp"] == d["fused_range_pp"]
        if d["slow_scan"]:
            assert got["fused_fractions"] == [f for f, _ in fused] and got["fused_modes"] == ["pixel"] * 3
        cost_fast = 1e6 * r["views"]["bse_low"]["dwell_s"] * SIDE * SIDE
        cost_slow = 1e6 * r["views"]["bse_high"]["dwell_s"] * SIDE * SIDE
        assert got["cost_charged"] == pytest.approx(agreement.charged(cost_fast, cost_slow, d["slow_scan"]))
        paths.add(d["decision"])
    assert paths == {"accept_fast", "accept_slow", "abstain"}


def test_tau_is_inclusive_and_changes_the_decision(world, tmp_path, monkeypatch):
    no_outputs(monkeypatch)
    rng = expected(world, "synthetic_0_3", 2.5)[0]["fast_range_pp"]
    assert 2.0 < rng < 2.5
    r, _ = quiet(["--roi", "synthetic_0_3", "--from-cache", "--tau", str(rng), *common(world, tmp_path)])
    assert r["decision"] == "accept" and r["stage"] == 1  # a range equal to tau is accepted
    r, _ = quiet(["--roi", "synthetic_0_3", "--from-cache", "--tau", "2.0", *common(world, tmp_path)])
    assert r["stage"] == 2 and r["slow_scan"]  # 2.0: not accepted at the fast scan, so the slow scan is taken


@pytest.mark.parametrize("i", [0, 1, 2])
def test_console_log_and_card_for_each_path(world, tmp_path, capsys, monkeypatch, i):
    figs = capture_cards(monkeypatch)
    roi = f"synthetic_0_{i}"
    decision, stage = PATH_OF[i]
    r = measure.run(["--roi", roi, "--from-cache", *common(world, tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    assert r["decision"] == decision and r["stage"] == stage and r["tau_pp"] == 2.5
    assert lines[-1] == card.CROP_NOTE and f"decision: {decision.upper()}" in lines
    assert lines[2].startswith("rule: agreement of three trainings (default; E12, post hoc)")
    step_lines = [x for x in lines if x.startswith("step ")]
    assert len(step_lines) == stage and all("(limit 2.5 pp)" in x for x in step_lines)
    assert f"readings {measure.readings(r['fast_fractions'])}" in step_lines[0]
    if stage == 2:
        assert step_lines[0].endswith("REQUEST bse_high")
        assert f"readings {measure.readings(r['fused_fractions'])}" in step_lines[1]
    words = "within" if decision == "accept" else "above"
    assert f"reason: {'fused ' if stage == 2 else ''}range {r['steps'][-1]['range_pp']:.2f} pp is {words} the 2.5 pp " \
           f"limit; {'accepted the mean' if decision == 'accept' else 'abstained'}" in lines
    tail = "" if decision == "accept" else ", not accepted"
    assert f"carbide area fraction {100 * r['estimate']:.1f} % (mean of the three readings){tail}" in lines
    low_dwell = Dataset(world["data"]).regions[i]["views"]["bse_low"]["dwell_s"]
    beam = 1 + (1e-5 / low_dwell if stage == 2 else 0)
    assert r["beam_fast_units"] == pytest.approx(beam)
    assert any(x.startswith(f"beam used: {beam:.1f} fast-scan units") for x in lines)
    assert not [x for x in lines if not x.startswith("wrote ") and ("label" in x or "evaluation" in x)]
    rows = read_csv(tmp_path / measure.AGREE_LOG)
    assert tuple(rows[0]) == measure.AGREE_LOG_FIELDS and len(rows) == stage
    assert [x["decision"] for x in rows] == [s["decision"] for s in r["steps"]]
    assert all(x["rule"] == "agreement" and x["tau_pp"] == "2.5" and x["maps_from"].startswith("cache ") for x in rows)
    assert float(rows[-1]["estimate"]) == r["estimate"]
    assert r["card"].is_file() and r["overlay"].is_file()
    img = cv2.imdecode(np.frombuffer(r["card"].read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (card.HEIGHT // 2, card.WIDTH // 2, 3)  # --dpi 50
    texts = fig_texts(figs[-1])
    assert not [t for t in texts for w in LABEL_WORDS if w in t.lower()]
    assert decision.upper() in texts and "Decision log (limit: range at most 2.5 pp)" in texts
    who = "3 trainings read" if stage == 1 else "3 fused readings"
    last = r["steps"][-1]
    shown = " · ".join(f"{100 * float(last[f'fraction_seed{k}']):.1f}" for k in SEEDS)
    assert f"{who} {shown} %; range {last['range_pp']:.2f} pp" in texts
    assert f"reason: {r['steps'][-1]['reason']}" in texts and "2.5 pp limit" in r["steps"][-1]["reason"]
    for s in r["steps"]:
        assert all(f"{100 * float(s[f'fraction_seed{k}']):.1f} %" in texts for k in SEEDS)


def test_labels_only_with_evaluate_and_after_the_log(world, tmp_path, monkeypatch):
    figs = capture_cards(monkeypatch)
    reads = []
    real_label = Dataset.label

    def label(self, roi):
        rows = read_csv(tmp_path / measure.AGREE_LOG)
        reads.append((roi, [x["roi"] for x in rows]))  # the decision is logged before the label is read
        return real_label(self, roi)

    real_load = np.load

    def guarded_load(file, *a, **k):
        if "labels" in str(file).replace("\\", "/").split("/") and not reads:
            raise AssertionError(f"label file opened outside Dataset.label: {file}")
        return real_load(file, *a, **k)

    monkeypatch.setattr(Dataset, "label", label)
    monkeypatch.setattr(np, "load", guarded_load)
    r, lines = quiet(["--roi", "synthetic_0_2", "--from-cache", *common(world, tmp_path)])
    assert reads == [] and r["reference_fraction"] is None and r["error_pp"] is None
    r, lines = quiet(["--roi", "synthetic_0_2", "--from-cache", "--evaluate", *common(world, tmp_path)])
    assert reads == [("synthetic_0_2", ["synthetic_0_2"] * 4)]
    truth = real_label(Dataset(world["data"]), "synthetic_0_2")
    assert r["reference_fraction"] == pytest.approx(truth.mean())
    assert r["error_pp"] == pytest.approx(abs(r["estimate"] - truth.mean()) * 100)
    assert any(x.startswith("evaluation: label fraction") for x in lines) and lines[-1] == card.CROP_NOTE
    assert "evaluation card: reference shown" in fig_texts(figs[-1])


def test_options_of_the_other_rule_are_refused(world, tmp_path):
    roi = ["--roi", "synthetic_0_0", "--from-cache"]
    bad = [([*roi, "--seed", "1"], "--seed: only with --rule fitted"),
           ([*roi, "--arm", "bse_low", "bse_high"], "--arm: only with --rule fitted"),
           ([*roi, "--level", "B50"], "--level: only with --rule fitted"),
           ([*roi, "--risk-models", "x.json"], "--risk-models: only with --rule fitted"),
           ([*roi, "--tau", "-1"], "a range in pp"),
           ([*roi, "--rule", "fitted", "--tau", "2.5"], "--tau is for the agreement rule"),
           (["img.png", "--fold", "outer_synthetic_0", "--se", "se.png"], "the agreement rule uses BSE only"),
           (["img.png", "--fold", "inner_synthetic_0"], "use an outer fold"),
           ([*roi, "--fold", "outer_synthetic_1"], "held out only in")]
    for args, message in bad:
        with pytest.raises(SystemExit, match=message):
            quiet([*args, *common(world, tmp_path)])


# -------------------------------------------------------- models, stubbed


class SeedModels:
    """Stand-in for ModelPredictor: one per seed; returns the cached map of the image it is given
    (found by its bytes) for its own seed, and records each call."""

    def __init__(self, world):
        self.lookup, self.calls, self.made = {}, [], []
        ds = Dataset(world["data"])
        for held, _, test in ds.folds():
            for r in test:
                for v in ("bse_low", "bse_high"):
                    self.lookup[ds.image(r["roi"], v).tobytes()] = (r["roi"], v, f"outer_{held}")
        self.cache = world["cache"]

    def factory(self, final_path, fold, seed, device="cuda", tta_batch=4):
        models = self

        class One:
            path, sha256, device, training_rois = Path(final_path), "0" * 64, "stub", ()
            training_specimens = ("synthetic_1", "synthetic_2")

            def __call__(self, image):
                a = np.asarray(image)
                key = (a // 257).astype(np.uint8).tobytes() if a.dtype == np.uint16 else a.tobytes()
                roi, view, f = models.lookup[key]
                models.calls.append((seed, roi, view))
                return np.load(cache_dir(models.cache, f, seed) / f"{roi}__{view}.npy"), {}

            def close(self):
                models.calls.append((seed, "closed"))

        self.made.append(seed)
        return One()


def test_model_path_runs_three_models_only_on_requested_views(world, tmp_path, monkeypatch):
    no_outputs(monkeypatch)
    stub = SeedModels(world)
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    for roi, views in (("synthetic_0_0", ("bse_low",)), ("synthetic_0_1", ("bse_low", "bse_high"))):
        stub.calls.clear()
        r, _ = quiet(["--roi", roi, *common(world, tmp_path)])
        cached, _ = quiet(["--roi", roi, "--from-cache", *common(world, tmp_path)])
        assert stub.calls == [(k, roi, v) for v in views for k in SEEDS] + [(k, "closed") for k in SEEDS]
        for key in ("decision", "estimate", "fast_fractions", "fused_fractions", "cost_charged"):
            assert r[key] == cached[key]
        assert all(s["maps_from"].startswith("models ") for s in r["steps"])


def write_views(world, tmp_path, roi, dtype=np.uint8):
    ds = Dataset(world["data"])
    (tmp_path / "in").mkdir(exist_ok=True)
    paths = {}
    for v in ("bse_low", "bse_high"):
        paths[v] = tmp_path / "in" / f"{roi}_{v}.png"
        image = ds.image(roi, v)
        assert cv2.imwrite(str(paths[v]), image.astype(np.uint16) * 257 if dtype == np.uint16 else image)
    return paths


def test_file_mode_requests_the_slow_scan_when_not_supplied(world, tmp_path, monkeypatch):
    stub = SeedModels(world)
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    roi = "synthetic_0_1"  # needs the slow scan
    paths = write_views(world, tmp_path, roi)
    files = ["--fold", "outer_synthetic_0", *common(world, tmp_path)]
    r, lines = quiet([str(paths["bse_low"]), *files])
    assert r["decision"] == "request bse_high" and r["missing_view"] == "bse_high" and r["stage"] == 1
    assert r["e12_decision"] is None and not r["accepted"] and r["fused_fractions"] is None
    assert "decision: REQUEST bse_high" in lines
    assert "REQUEST bse_high: the slow BSE scan (bse_high) was not supplied; acquire it and run again with --high" \
        in lines
    assert stub.calls == [(k, roi, "bse_low") for k in SEEDS] + [(k, "closed") for k in SEEDS]  # nothing guessed
    assert "beam: not reported (dwell unknown; give --dwell bse_low=SECONDS bse_high=SECONDS)" in lines
    assert ("The models of outer_synthetic_0 were trained on synthetic_1, synthetic_2 only; an image from a "
            "different material or microscope is outside what was tested.") in lines
    assert any("outside what was tested" in x and "1024 x 1024" in x for x in lines)  # 128 px demo images
    row = read_csv(tmp_path / measure.AGREE_LOG)[-1]
    assert row["decision"] == "request bse_high" and row["cost_charged_so_far"] == "" and row["specimen"] == ""
    assert r["card"].is_file() and r["overlay"].is_file()

    cached, _ = quiet(["--roi", roi, "--from-cache", *common(world, tmp_path)])
    r, lines = quiet([str(paths["bse_low"]), "--high", str(paths["bse_high"]), "--dwell", "bse_low=3e-7",
                      "bse_high=1e-5", *files])
    assert r["decision"] == "accept" and r["stage"] == 2 and r["missing_view"] is None
    for key in ("estimate", "fast_fractions", "fused_fractions", "fused_range_pp", "beam_fast_units"):
        assert r[key] == cached[key]
    assert "views used: bse_low + bse_high" in lines

    paths0 = write_views(world, tmp_path, "synthetic_0_0")
    r, lines = quiet([str(paths0["bse_low"]), "--high", str(paths0["bse_high"]), *files])
    assert r["decision"] == "accept" and r["stage"] == 1
    assert "views used: bse_low (supplied, not needed: bse_high)" in lines


def test_file_mode_16_bit_images(world, tmp_path, monkeypatch):
    stub = SeedModels(world)
    monkeypatch.setattr(measure, "ModelPredictor", stub.factory)
    paths = write_views(world, tmp_path, "synthetic_0_1", np.uint16)
    assert cv2.imread(str(paths["bse_low"]), cv2.IMREAD_UNCHANGED).dtype == np.uint16
    r, lines = quiet([str(paths["bse_low"]), "--high", str(paths["bse_high"]), "--fold", "outer_synthetic_0",
                      *common(world, tmp_path)])
    assert r["decision"] == "accept" and r["stage"] == 2
    assert ("note: bse_low is 16-bit, bse_high is 16-bit; the models were trained and tested on 8-bit images (each "
            "image is z-scored before the model).") in lines


def test_from_cache_never_imports_torch(world, tmp_path):
    code = ("import sys; sys.path.insert(0, sys.argv[1]); from ours import measure; measure.main(sys.argv[2:]); "
            "print('TORCH', sorted(m for m in sys.modules if m.split('.')[0] == 'torch'))")
    done = subprocess.run([sys.executable, "-c", code, str(REPO_ROOT / "src"), "--roi", "synthetic_0_1",
                           "--from-cache", *common(world, tmp_path)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    lines = done.stdout.strip().splitlines()
    assert lines[-1] == "TORCH []" and lines[-2] == card.CROP_NOTE


# ------------------------------------------------------------------ card


def blobs(seed, n=160):
    from scipy import ndimage

    f = ndimage.gaussian_filter(np.random.default_rng(seed).normal(size=(n, n)), 4.0)
    return f / f.std()


def card_inputs(final, reference=False, decision=None):
    f = blobs(0)
    maps = {v: [(1 / (1 + np.exp(-3 * (f + 0.1 * k + np.random.default_rng(10 * k + j).normal(0, 0.2, f.shape)))))
                .astype(np.float32) for k in SEEDS] for j, v in enumerate(final)}
    images = {v: (np.clip(0.5 - 0.25 * np.tanh(f), 0, 1) * 255).astype(np.uint8) for v in final}
    steps = []
    for k in range(1, len(final) + 1):
        state = final[:k]
        reads = tuple(fuse.fuse_views({v: maps[v][s] for v in state}).fraction for s in range(3))
        last = k == len(final)
        steps.append(card.ReadingStep(state, reads, agreement.mean3(reads), agreement.range_pp(reads),
                                      decision if last else "request bse_high",
                                      "fused range 1.23 pp is within the 2.5 pp limit; accepted the mean" if k == 2
                                      else "range 4.32 pp is above the 2.5 pp limit; requested bse_high",
                                      1.0 if k == 1 else 34.3))
    kw = dict(roi="synthetic_01", images=images, seed_maps=maps, steps=steps, tau_pp=2.5,
              view_costs={"bse_low": 1.0, "bse_high": 33.3}, notes="synthetic notes " * 12)
    if reference:
        kw.update(reference_fraction=0.31, label=f > 0.1)
    return kw


CARD_CASES = {"accept fast": (("bse_low",), "accept"), "request": (("bse_low",), "request bse_high"),
              "accept slow": (("bse_low", "bse_high"), "accept"), "abstain": (("bse_low", "bse_high"), "abstain")}


@pytest.mark.parametrize("reference", [False, True], ids=["no reference", "reference"])
@pytest.mark.parametrize("name", list(CARD_CASES))
def test_agreement_card_text_fits_and_does_not_overlap(tmp_path, name, reference):
    final, decision = CARD_CASES[name]
    kw = card_inputs(final, reference, decision)
    fig = card.agreement_card_figure(**kw)
    fig.canvas.draw()  # tick and axis labels get their places when the figure is drawn
    renderer = fig.canvas.get_renderer()
    items = [(t.get_text(), t.get_window_extent(renderer)) for t in fig.findobj(Text)
             if t.get_text().strip() and t.get_visible()]
    for text, box in items:  # inside the card
        assert box.x0 >= -0.5 and box.y0 >= -0.5 and box.x1 <= card.WIDTH + 0.5 and box.y1 <= card.HEIGHT + 0.5, text
    for (a, box_a), (b, box_b) in itertools.combinations(items, 2):
        both = Bbox.intersection(box_a, box_b)
        assert both is None or both.width < 1 or both.height < 1, (a, b)
    texts = [t for t, _ in items]
    words = decision.split()
    assert " ".join([words[0].upper(), *words[1:]]) in texts and card.CROP_NOTE in texts
    labelled = [t for t in texts for w in LABEL_WORDS if w in t.lower()]
    assert bool(labelled) == reference, labelled
    path = tmp_path / "card.png"
    card.render_agreement_card(path, **kw)
    img = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (card.HEIGHT, card.WIDTH, 3)


def test_agreement_card_refuses_bad_inputs():
    kw = card_inputs(("bse_low", "bse_high"), decision="accept")
    with pytest.raises(ValueError, match="prefix of the arm"):
        card.agreement_card_figure(**{**kw, "arm": ("bse_high", "bse_low")})
    with pytest.raises(ValueError, match="map per training"):
        card.agreement_card_figure(**{**kw, "seed_maps": {v: m[:2] for v, m in kw["seed_maps"].items()}})
    with pytest.raises(ValueError, match="steps is empty"):
        card.agreement_card_figure(**{**kw, "steps": []})


def test_range_words():
    assert card.range_words(4.3234, 2.5) == "range 4.32 pp is above the 2.5 pp limit"
    assert card.range_words(2.5, 2.5) == "range 2.50 pp is within the 2.5 pp limit"
    assert card.range_words(2.50004, 2.5) == "range 2.5000 pp is above the 2.5 pp limit"  # 4 decimals near the limit


# -------------------------------------------------------- the real cache


E12_ROWS = REPO_ROOT / "results" / "e12_seed_agreement_rule" / "main_fields_rows.csv"
REAL = {"data": REPO_ROOT / "data" / "processed", "cache": REPO_ROOT / "cache" / "probs"}


def real_ready():
    if not E12_ROWS.is_file() or not (REAL["data"] / "index.json").is_file():
        return False
    return all((REAL["cache"] / f / f"seed{k}" / "meta.json").is_file()
               for f in ("outer_AsCast", "outer_Q980_0h_WC", "outer_Q980_9h_AC") for k in SEEDS)


DECISION_OF = {"accept_fast": ("accept", 1), "accept_slow": ("accept", 2), "abstain": ("abstain", 2)}


@pytest.mark.skipif(not real_ready(), reason="needs data/processed, cache/probs/outer_*/seed0-2 and the E12 results")
def test_tool_reproduces_e12_on_the_12_fields(tmp_path, monkeypatch):
    no_outputs(monkeypatch)
    rows = read_csv(E12_ROWS)
    assert len(rows) == 12 * 7
    n = 0
    for row in rows:
        tau = float(row["tau_pp"])
        args = ["--roi", row["roi"], "--from-cache", "--tau", row["tau_pp"], "--data", str(REAL["data"]),
                "--cache-root", str(REAL["cache"]), "--out", str(tmp_path)]
        if tau == agreement.NAMED_TAU:
            args.append("--evaluate")
        r, _ = quiet(args)
        decision, stage = DECISION_OF[row["decision"]]
        assert (r["decision"], r["stage"], r["e12_decision"]) == (decision, stage, row["decision"]), row["roi"]
        assert str(r["accepted"]) == row["accepted"] and str(r["slow_scan"]) == row["slow_scan"]
        assert r["fast_fractions"] == [float(row[f"fast_fraction_seed{k}"]) for k in SEEDS]
        assert r["fast_estimate"] == float(row["fast_estimate"]) and r["fast_range_pp"] == float(row["fast_range_pp"])
        if stage == 2:
            assert r["fused_fractions"] == [float(row[f"fused_fraction_seed{k}"]) for k in SEEDS]
            assert r["fused_modes"] == [row[f"fused_mode_seed{k}"] for k in SEEDS]
            assert r["fused_estimate"] == float(row["fused_estimate"])
            assert r["fused_range_pp"] == float(row["fused_range_pp"])
        assert r["estimate"] == float(row["final_estimate"])
        assert r["cost_fast"] == float(row["cost_fast"]) and r["cost_slow"] == float(row["cost_slow"])
        assert r["cost_charged"] == float(row["cost_charged"])
        if tau == agreement.NAMED_TAU:
            assert r["reference_fraction"] == float(row["reference_fraction"])
            assert r["error_pp"] == float(row["error_pp"])
        n += 1
    assert n == 84
