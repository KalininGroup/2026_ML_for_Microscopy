"""Tests for feature detection and cataloging."""

import json

import numpy as np
import pytest

from find_it_measure_it.config import load_config
from find_it_measure_it.features import (
    _features,
    catalog,
    dice,
    dice_and_chance,
    features_stage,
    pits,
    regions,
    scratches,
)
from find_it_measure_it.pipeline import Context
from find_it_measure_it.ingestion import load
from find_it_measure_it.core import Channel, Scene


def channel_of(a, px_um) -> Channel:
    return Channel("t", np.asarray(a, float), np.ones(np.shape(a), bool), (px_um, px_um), "nm", {})


def synthetic_grooves(angle_deg, n, depth_nm, noise_nm, px_um, shape, seed) -> Channel:
    rng = np.random.default_rng(seed)
    i, j = np.mgrid[: shape[0], : shape[1]].astype(float)
    t = np.deg2rad(angle_deg)
    height_channel = rng.normal(0.0, noise_nm, shape)
    # lines through the middle column, at rows 100, 200, and 300; they rise to the right: i decreases when j increases
    for k in range(n):
        d = (i - 100 * (k + 1)) * np.cos(t) + (j - shape[1] / 2) * np.sin(t)
        height_channel -= depth_nm * np.exp(-0.5 * (d / 2.0) ** 2)
    return channel_of(height_channel, px_um)


def test_dice_exact_count():
    a = np.zeros((10, 10), bool)
    a[:, :5] = True
    b = np.zeros((10, 10), bool)
    b[:, 3:8] = True
    empty = np.zeros((10, 10), bool)
    assert dice(a, b) == pytest.approx(0.4) and dice(a, a) == 1.0 and dice(empty, empty) == 1.0


def test_dice_and_chance():
    rng = np.random.default_rng(3)
    a, b, m = rng.random((300, 300)) < 0.5, rng.random((300, 300)) < 0.3, np.ones((300, 300), bool)
    d, chance = dice_and_chance(a, b, m)
    assert chance == pytest.approx(2 * 0.5 * 0.3 / 0.8, abs=0.01) and d == pytest.approx(chance, abs=0.01)
    assert dice_and_chance(a, a, m)[0] == 1.0
    half = np.zeros_like(m)
    half[:, :150] = True  # what lies outside the mask does not count
    assert dice_and_chance(a, b, half) == dice_and_chance(a[:, :150], b[:, :150], m[:, :150])
    assert dice_and_chance(a, b, np.zeros_like(m)) == (1.0, 1.0)  # empty mask: the dice convention


def test_brass_pit_in_se_and_afm(data):
    scene = load("brass", data)
    reg = json.loads((data / "Brass/data/Brass/metadata/cross_modal_registration.json").read_text(encoding="utf-8"))[
        "afm_to_sem"
    ]
    for name, key in (("se", "anchor_sem_xy_pixels"), ("afm_trace", "anchor_afm_xy_pixels")):
        c = scene.channels[name]
        mx, my = reg[key]
        p = pits(c)
        assert len(p) == 1
        assert np.hypot(p[0].center_um[0] - my * c.px_um[0], p[0].center_um[1] - mx * c.px_um[1]) <= 1.5


def test_synthetic_scratches():
    three = synthetic_grooves(angle_deg=30, n=3, depth_nm=10, noise_nm=1, px_um=0.02, shape=(400, 400), seed=0)
    r = scratches(three)
    assert len(r) >= 3 and np.mean([abs((f.orientation_deg - 30 + 90) % 180 - 90) <= 10 for f in r]) >= 0.9
    noise_only = synthetic_grooves(angle_deg=30, n=0, depth_nm=10, noise_nm=1, px_um=0.02, shape=(400, 400), seed=1)
    assert scratches(noise_only) == []


def test_regions_and_disk():
    rotation = np.zeros((200, 200), int)
    yy, xx = np.mgrid[:200, :200]
    rotation[(yy - 60) ** 2 + (xx - 60) ** 2 <= 20**2] = 1
    rotation[140:150, 40:160] = 1
    fs = regions(rotation, 1, "soft", channel_of(rotation, px_um=0.05), kind="domain")
    assert sorted(f.kind for f in fs) == ["disk", "domain"]


def test_catalog_declares_the_segmenter():
    c = catalog([])
    assert c["segmenter"] == "classical" and "integrated" in c["reason"] and c["features"] == []


def test_line_measures_its_own_length():
    m = np.zeros((9, 40), bool)
    m[4, 5:26] = True  # 21 px at 0.05 µm: 1.05 µm by 0.05 µm
    measurements = []
    _features(
        m,
        channel_of(m, 0.05),
        "scratch",
        None,
        lambda area, major, minor: measurements.append((major, minor)) or True,
    )
    assert measurements == [pytest.approx((1.05, 0.05))]


def test_minimum_area_in_pixels_on_the_coarse_grid():
    rotation = np.zeros((90, 90), int)
    # 2 px at 0.4444 µm/px: 0.39 µm², above 0.3 µm² and below 20 px
    rotation[10, 10:12] = 1
    rotation[40:46, 40:45] = 1  # 30 px
    fs = regions(rotation, 1, "Zn-rich", channel_of(rotation, px_um=0.4444), kind="region")
    assert [round(f.area_um2 / 0.4444**2) for f in fs] == [30]


def test_stage_with_and_without_the_class(tmp_path):
    rng = np.random.default_rng(0)
    channel = lambda name, a: Channel(name, a, np.ones(a.shape, bool), (0.044, 0.044), "a.u.", {})
    ctx = Context("polymer", load_config("polymer"), tmp_path, tmp_path)
    ctx.scene = Scene(
        "polymer",
        {
            "fire_stiffness": channel("fire_stiffness", rng.normal(size=(200, 200))),
            "afm_trace": channel("afm_trace", rng.normal(0.0, 1e-3, (200, 200))),
        },
        {},
        [],
    )
    yy, xx = np.mgrid[:200, :200]
    rotation = np.ones((200, 200), int)
    rotation[(yy - 60) ** 2 + (xx - 60) ** 2 <= 20**2] = 0  # "soft" is class 0 in the polymer
    ctx.results["materials"] = {"channel": "fire_stiffness", "classes": ["soft", "stiff"], "labels": rotation}
    features_stage(ctx)
    assert [f["kind"] for f in ctx.results["features"]["features"] if f["kind"] != "scratch"] == ["disk"]
    cat = ctx.results["features"]
    ledger = {e.conclusion: e for e in cat["ledger"]}  # one evidence per (kind, channel), with the count
    assert ledger["disk in fire_stiffness"].value == 1 and sum(e.value for e in ledger.values()) == len(cat["features"])
    assert all(e.state == "hypothesis" and e.scale_um == 0.044 and e.contributions == {} for e in ledger.values())
    assert ledger["disk in fire_stiffness"].test == f"{cat['segmenter']} segmenter ({cat['reason']})"
    ctx.results["materials"] = {"channel": "fire_stiffness", "classes": ["single"], "labels": np.zeros((200, 200), int)}
    features_stage(ctx)
    assert [f["kind"] for f in ctx.results["features"]["features"] if f["kind"] != "scratch"] == []
    assert all(not e.conclusion.startswith("disk") for e in ctx.results["features"]["ledger"])
