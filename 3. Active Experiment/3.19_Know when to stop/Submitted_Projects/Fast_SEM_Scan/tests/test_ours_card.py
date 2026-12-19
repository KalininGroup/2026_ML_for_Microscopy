"""Checks of ours.card on synthetic blobs: a 1600 x 1000 px card for every decision path
(1-view accept, 2-view accept with a disagreement tile, 3-view abstain, fusion fallback), with
and without a reference; no label-derived text without a reference; unacquired views greyed;
the predicted error shown as a point estimate; tiles only for the arm's views; no overlapping
text in the decision log; inputs unchanged; any image dtype; the disagreement codes;
render_overlay."""

import copy
import itertools
from dataclasses import replace

import numpy as np
import pytest
from scipy import ndimage

pytest.importorskip("matplotlib")
pytest.importorskip("cv2")

import cv2  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.transforms import Bbox  # noqa: E402

from ours import card, fuse  # noqa: E402
from ours.card import Step  # noqa: E402

N, O = 160, 40  # map side (> 2 x fuse.MAX_SHIFT) and canvas margin for shifted windows
ORDER = ("bse_low", "se_low", "bse_high")
SHIFT = {"bse_low": (0, 0), "se_low": (3, -2), "bse_high": (0, 0)}
LABEL_WORDS = ("reference", "label", "actual error", "evaluation", "right decision", "wrong decision")


def canvas(seed):
    rng = np.random.default_rng(seed)
    f = ndimage.gaussian_filter(rng.normal(size=(N + 2 * O, N + 2 * O)), 4.0)
    return f / f.std()


def window(c, dy, dx):
    return c[O + dy:O + dy + N, O + dx:O + dx + N]


def prob(f, seed):
    noise = np.random.default_rng(seed).normal(0, 0.2, f.shape)
    return (1 / (1 + np.exp(-3 * (f + noise)))).astype(np.float32)


def image(f, seed, dtype=np.uint8, scale=255.0):
    noise = np.random.default_rng(seed).normal(0, 0.05, f.shape)
    return (np.clip(0.5 - 0.25 * np.tanh(f) + noise, 0, 1) * scale).astype(dtype)


C = canvas(0)
MAPS = {v: prob(window(C, *SHIFT[v]), i) for i, v in enumerate(ORDER)}
IMAGES = {v: image(window(C, *SHIFT[v]), 10 + i) for i, v in enumerate(ORDER)}
LABEL = window(C, 0, 0) > 0.1
OTHER = canvas(7)
FALLBACK_MAPS = {"bse_low": MAPS["bse_low"], "se_low": prob(window(OTHER, 0, 0), 20)}
FALLBACK_IMAGES = {"bse_low": IMAGES["bse_low"], "se_low": image(window(OTHER, 0, 0), 21)}


def log(n_views, last, maps=MAPS):
    """Decision log acquiring ORDER[:n_views]: request the next view, then `last`."""
    rows, costs = [], (1.0, 2.0, 6.0)
    for k in range(1, n_views + 1):
        state = ORDER[:k]
        fraction = fuse.fuse_views({v: maps[v] for v in state}).fraction
        decision = last if k == n_views else f"request {ORDER[k]}"
        rows.append(Step(state, fraction, 8.0 - 2 * k, decision, f"plain reason {k}", costs[k - 1]))
    return rows


SCENARIOS = {
    "1-view accept": dict(images={"bse_low": IMAGES["bse_low"]}, maps={"bse_low": MAPS["bse_low"]},
                          steps=log(1, "accept")),
    "2-view accept": dict(images=IMAGES, maps={v: MAPS[v] for v in ORDER[:2]}, steps=log(2, "accept")),
    "3-view abstain": dict(images=IMAGES, maps=MAPS, steps=log(3, "abstain")),
    "fusion fallback": dict(images=FALLBACK_IMAGES, maps=FALLBACK_MAPS,
                            steps=log(2, "request bse_high", FALLBACK_MAPS)),
}


def kwargs(name, reference=False, **extra):
    kw = dict(roi="synthetic_01", **SCENARIOS[name], **extra)
    if reference:
        kw.update(reference_fraction=0.31, label=LABEL)
    return kw


def texts(fig):
    return [t.get_text() for t in fig.findobj(Text) if t.get_text()]


def axes(fig, label):
    (ax,) = [a for a in fig.axes if a.get_label() == label]
    return ax


def read_png(path):
    a = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    assert a is not None
    return a


# ------------------------------------------------------------------- cards


def test_scenario_maps_take_the_intended_fusion_path():
    assert fuse.fuse_views({v: MAPS[v] for v in ORDER[:2]}).mode == "pixel"
    assert fuse.fuse_views(MAPS).mode == "pixel"
    assert fuse.fuse_views(FALLBACK_MAPS).mode == "fraction_mean"


@pytest.mark.parametrize("reference", [False, True], ids=["no reference", "reference"])
@pytest.mark.parametrize("name", list(SCENARIOS))
def test_card_is_written_at_the_expected_size(tmp_path, name, reference):
    path = tmp_path / "card.png"
    card.render_card(path, **kwargs(name, reference, pixel_size_um=0.05, notes="synthetic"))
    assert path.stat().st_size > 10_000
    assert read_png(path).shape == (card.HEIGHT, card.WIDTH, 3)


@pytest.mark.parametrize("name,word", [("1-view accept", "ACCEPT"), ("3-view abstain", "ABSTAIN"),
                                       ("fusion fallback", "REQUEST bse_high")])
def test_decision_is_the_largest_text_and_the_number_is_shown(name, word):
    fig = card.card_figure(**kwargs(name))
    largest = max(fig.findobj(Text), key=lambda t: t.get_fontsize() if t.get_text() else 0)
    assert largest.get_text() == word
    fraction = SCENARIOS[name]["steps"][-1].fraction
    assert f"carbide area fraction {100 * fraction:.1f} %" in texts(fig)
    assert card.CROP_NOTE in texts(fig)


def test_predicted_error_is_shown_as_a_point_estimate():
    for name in SCENARIOS:
        fig = card.card_figure(**kwargs(name))
        e = SCENARIOS[name]["steps"][-1].predicted_error_pp
        side = "within" if e <= 5 else "above"
        assert f"predicted error {e:.1f} pp, {side} the 5.0 pp tolerance" in texts(fig)
        assert not [s for s in texts(fig) if "≤" in s or "<=" in s], name  # not a bound


BSE_ARM = ("bse_low", "bse_high")
REAL_REASONS = ("predicted error 9.38 pp is above 5 pp; requested se_low",
                "predicted error 8.08 pp is above 5 pp; requested bse_high",
                "predicted error 7.00 pp is above 5 pp and the arm has no further view; abstained")


def bse_log(n_views, last):
    rows = []
    for k in range(1, n_views + 1):
        state = BSE_ARM[:k]
        fraction = fuse.fuse_views({v: MAPS[v] for v in state}).fraction
        decision = last if k == n_views else f"request {BSE_ARM[k]}"
        rows.append(Step(state, fraction, 9.0 - 6.0 * (k - 1), decision, f"plain reason {k}", (1.0, 34.3)[k - 1]))
    return rows


def tile_labels(fig):
    return sorted(a.get_label() for a in fig.axes if a.get_label().startswith("tile "))


def test_arm_gives_tiles_only_to_its_views():
    one = card.card_figure(roi="r", images={"bse_low": IMAGES["bse_low"]}, maps={"bse_low": MAPS["bse_low"]},
                           steps=bse_log(1, "request bse_high"), arm=BSE_ARM)
    assert tile_labels(one) == ["tile bse_high", "tile bse_low", "tile disagreement", "tile fused"]
    assert "requested next" in axes(one, "tile bse_high").texts[0].get_text()
    two = card.card_figure(roi="r", images=IMAGES, maps={v: MAPS[v] for v in BSE_ARM}, steps=bse_log(2, "accept"),
                           arm=BSE_ARM, reference_fraction=0.31, label=LABEL)
    assert tile_labels(two) == tile_labels(one) and len(axes(two, "tile bse_high").get_images()) == 1
    default = card.card_figure(**kwargs("1-view accept"))
    assert tile_labels(default) == ["tile bse_high", "tile bse_low", "tile disagreement", "tile fused", "tile se_low"]
    assert tile_labels(card.card_figure(**kwargs("1-view accept"), arm=ORDER)) == tile_labels(default)
    # fewer view tiles: the segmentation group keeps its place and the view legend ends before it
    assert axes(two, "tile fused").get_position().x0 == pytest.approx(axes(default, "tile fused").get_position().x0)
    renderer = two.canvas.get_renderer()
    heading = next(t for t in two.texts if t.get_text() == "Segmentation").get_window_extent(renderer)
    assert two.legends[0].get_window_extent(renderer).x1 < heading.x0


def test_the_final_state_must_be_a_prefix_of_the_arm():
    kw = kwargs("2-view accept")  # final state bse_low + se_low
    with pytest.raises(ValueError, match="prefix of the arm"):
        card.card_figure(**kw, arm=BSE_ARM)
    with pytest.raises(ValueError, match="prefix of the arm"):
        card.card_figure(**kw, arm=("bse_low", "se_low", "se_low"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_decision_log_text_does_not_overlap(name):
    kw = kwargs(name, reference=True, notes="synthetic")
    kw["steps"] = [replace(s, reason=REAL_REASONS[k]) for k, s in enumerate(kw["steps"])]
    fig = card.card_figure(**kw)
    renderer = fig.canvas.get_renderer()
    log_texts = [t for t in axes(fig, "decision log").texts if t.get_text()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in log_texts]
    for (a, box_a), (b, box_b) in itertools.combinations(boxes, 2):
        both = Bbox.intersection(box_a, box_b)
        assert both is None or both.width < 0.5 or both.height < 0.5, (a, b)
    footer = next(t for t in fig.texts if t.get_text().startswith("total cost")).get_window_extent(renderer)
    assert min(box.y0 for _, box in boxes) > footer.y1  # the table stays above the footer
    if name == "3-view abstain":  # the state breaks between views only
        cells = [t.get_text() for t in log_texts]
        assert "bse_low + se_low" in cells and "+ bse_high" in cells


@pytest.mark.parametrize("roi", ["synthetic_01", "Q980_9h_AC_Overview_Vilella_with_a_longer_name"])
def test_banner_stays_between_the_region_name_and_the_evaluation_box(roi):
    banner = "--rule fitted: the preregistered check, which failed"
    fig = card.card_figure(**{**kwargs("1-view accept", reference=True), "roi": roi}, banner=banner)
    renderer = fig.canvas.get_renderer()
    boxes = {t.get_text(): t.get_window_extent(renderer) for t in fig.texts if t.get_text()}
    shown = [k for k in boxes if k == banner or k.startswith(banner[:10])]
    assert len(shown) == 1
    b = boxes[shown[0]]
    assert b.x0 > boxes[f"region {roi}"].x1 and b.x1 < boxes["evaluation card: reference shown"].x0


def test_no_label_derived_text_without_a_reference():
    for name in SCENARIOS:
        fig = card.card_figure(**kwargs(name, pixel_size_um=0.05, notes="synthetic"))
        found = [s for s in texts(fig) for w in LABEL_WORDS if w in s.lower()]
        assert found == [], (name, found)


def test_evaluation_card_shows_reference_error_and_verdict():
    fig = card.card_figure(**kwargs("2-view accept", reference=True))
    joined = " ".join(texts(fig))
    assert "evaluation card: reference shown" in joined
    error = abs(SCENARIOS["2-view accept"]["steps"][-1].fraction - 0.31) * 100
    assert f"actual error {error:.1f} pp" in joined
    assert ("right decision" in joined) != ("wrong decision" in joined)
    label_only = card.card_figure(**kwargs("1-view accept"), label=LABEL)
    assert "evaluation card: reference shown" in texts(label_only)
    assert not any("actual error" in s for s in texts(label_only))


@pytest.mark.parametrize("kind,error,right", [("accept", 2.0, True), ("accept", 6.0, False),
                                              ("abstain", 6.0, True), ("abstain", 2.0, False)])
def test_verdict(kind, error, right):
    assert card._verdict(kind, error, 5.0).startswith("right" if right else "wrong")


def test_unacquired_views_are_greyed():
    fig = card.card_figure(**kwargs("1-view accept"))
    assert len(axes(fig, "tile bse_low").get_images()) == 1
    for view in ("se_low", "bse_high", "disagreement"):
        ax = axes(fig, f"tile {view}")
        assert ax.get_images() == []
        assert ax.get_facecolor() == to_rgba(card.GREY_TILE)
    assert [t.get_text() for t in axes(fig, "tile se_low").texts] == ["not acquired"]
    requested = card.card_figure(**kwargs("fusion fallback"))
    assert "requested next" in axes(requested, "tile bse_high").texts[0].get_text()


def test_images_given_for_views_outside_the_final_state_are_not_shown():
    kw = kwargs("1-view accept")
    kw["images"], kw["maps"] = IMAGES, MAPS
    fig = card.card_figure(**kw)
    assert axes(fig, "tile se_low").get_images() == []
    assert axes(fig, "tile disagreement").get_images() == []


def test_disagreement_tile_and_fallback_wording():
    fig = card.card_figure(**kwargs("2-view accept"))
    assert len(axes(fig, "tile disagreement").get_images()) == 1
    assert any(s.startswith("masks differ on") for s in texts(fig))
    fallback = " ".join(texts(card.card_figure(**kwargs("fusion fallback"))))
    assert "no fused map" in fallback and "own mask" in fallback and "not aligned" in fallback


def test_scale_bar_only_with_pixel_size():
    assert any("µm" in s for s in texts(card.card_figure(**kwargs("1-view accept", pixel_size_um=0.05))))
    assert not any("µm" in s for s in texts(card.card_figure(**kwargs("1-view accept"))))


def test_logged_fraction_that_disagrees_with_the_fusion_is_flagged():
    kw = kwargs("1-view accept")
    kw["steps"] = [Step(("bse_low",), 0.9, 1.0, "accept", "plain reason", 1.0)]
    assert any("differs from the fusion" in s for s in texts(card.card_figure(**kw)))
    assert not any("differs from the fusion" in s for s in texts(card.card_figure(**kwargs("1-view accept"))))


def test_inputs_are_not_modified(tmp_path):
    for name in SCENARIOS:
        kw = kwargs(name, reference=True, pixel_size_um=0.05)
        before = copy.deepcopy(kw)
        card.render_card(tmp_path / "card.png", **kw)
        for key in ("images", "maps"):
            assert list(kw[key]) == list(before[key])
            for v in kw[key]:
                assert kw[key][v].dtype == before[key][v].dtype
                assert np.array_equal(kw[key][v], before[key][v])
        assert np.array_equal(kw["label"], before["label"])
        assert kw["steps"] == before["steps"]


@pytest.mark.parametrize("dtype,scale", [(np.uint8, 255.0), (np.uint16, 65535.0), (np.float32, 1.0),
                                         (np.float64, 1000.0)])
def test_any_image_dtype(tmp_path, dtype, scale):
    images = {v: image(window(C, *SHIFT[v]), 10, dtype, scale) for v in ORDER[:2]}
    kw = kwargs("2-view accept")
    kw["images"] = images
    card.render_card(tmp_path / "card.png", **kw)
    assert read_png(tmp_path / "card.png").shape == (card.HEIGHT, card.WIDTH, 3)
    shown = card._display(images["bse_low"])
    assert shown.min() >= 0 and shown.max() <= 1
    reference = card._display(image(window(C, 0, 0), 10, np.float64, 1.0))
    assert np.abs(shown - reference).max() < 0.02  # the same picture whatever the dtype


def test_bad_inputs_raise():
    kw = kwargs("2-view accept")
    with pytest.raises(ValueError):
        card.card_figure(**{**kw, "steps": []})
    with pytest.raises(ValueError):
        card.card_figure(**{**kw, "maps": {"bse_low": MAPS["bse_low"]}})
    with pytest.raises(ValueError):
        card.card_figure(**{**kw, "images": {"bse_low": IMAGES["bse_low"][:-1], "se_low": IMAGES["se_low"]}})
    with pytest.raises(ValueError):
        card.card_figure(**{**kw, "label": LABEL[:-1]})


# ------------------------------------------------------------- helpers


def test_step_costs_from_the_log():
    assert card.step_costs(log(3, "abstain")) == {"bse_low": 1.0, "se_low": 1.0, "bse_high": 4.0}
    jumped = [Step(("bse_low", "se_low"), 0.3, 1.0, "accept", "r", 2.0)]
    assert card.step_costs(jumped) == {}


def test_disagreement_codes_against_hand_values():
    bse = MAPS["bse_low"]
    se = bse.copy()
    se[40:80, 40:80] = 0.0  # SE says no carbide in this block
    se[100:120, 100:140] = 1.0  # SE says carbide in this block
    codes, share, ok = card.disagreement({"bse_low": bse, "se_low": se})
    assert ok
    b, s = bse > 0.5, se > 0.5
    assert np.array_equal(codes == 3, b & ~s)
    assert np.array_equal(codes == 4, ~b & s)
    assert np.array_equal(codes == 2, b & s)
    assert np.array_equal(codes == 1, ~b & ~s)
    assert share == pytest.approx(np.mean(b != s))


def test_render_overlay_writes_a_file(tmp_path):
    img = IMAGES["bse_low"]
    for name, label in (("plain.png", None), ("with_label.png", LABEL)):
        card.render_overlay(tmp_path / name, img, MAPS["bse_low"] > 0.5, label=label)
        a = read_png(tmp_path / name)
        assert a.shape[1] == N and a.shape[0] > N  # the image at its own size under a key
    yellow = np.all(read_png(tmp_path / "plain.png") == (66, 228, 240), axis=-1)  # BGR of #F0E442
    assert yellow.any()
    blue = np.all(read_png(tmp_path / "with_label.png") == (233, 180, 86), axis=-1)  # BGR of #56B4E9
    assert blue.any()
