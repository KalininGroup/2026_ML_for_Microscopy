"""Tests for the polymer materials stage."""

import numpy as np
import pytest

from find_it_measure_it.config import load_config
from find_it_measure_it.pipeline import Context
from find_it_measure_it.ingestion import load
from find_it_measure_it.polymer_materials import polymer_classes, si_k_dispersion, blind_eds, polymer_materials_stage
from find_it_measure_it.core import Channel, Scene
from find_it_measure_it.sensors.fire import log_stiffness
from synthetic_cases import generate


def test_log_stiffness_has_floor_and_mask(data):
    c = load("polymer", data).channels["fire_stiffness"]
    l = log_stiffness(c)
    assert np.isnan(l[~c.mask]).all() and np.nanmin(l) >= 0.0


def test_polymer_has_two_classes(data):
    m, logv, ledger = polymer_classes(load("polymer", data))
    assert m.D == pytest.approx(2.79, abs=0.005) and m.weight[0] == pytest.approx(0.116, abs=0.002)
    assert np.exp(m.mu) == pytest.approx([15_860, 53_790], rel=0.01) and set(logv) == {"soft", "stiff"}
    e = next(e for e in ledger if e.conclusion == "stiffness classes in FIRE")
    assert e.value == 2 and e.state == "probable"


def test_posterior_with_the_weights_reproduces_the_labels(data, tmp_path):
    # The posterior is softmax(logv + log weight); its maximum must be the reported label.
    ctx = Context("polymer", load_config("polymer"), data, tmp_path)
    ctx.scene = load("polymer", data)
    polymer_materials_stage(ctx)
    mat = ctx.results["materials"]
    v = mat["labels"] >= 0
    post = np.stack([mat["logv"][c] + np.log(mat["weights"][c]) for c in mat["classes"]])
    assert list(mat["weights"]) == mat["classes"] and sum(mat["weights"].values()) == pytest.approx(1.0)
    assert mat["not_applicable"] == {}
    assert (post.argmax(0)[v] == mat["labels"][v]).all()


def test_polymer_eds_is_blind(data):
    scene = load("polymer", data)
    dispersion, poisson = si_k_dispersion(scene)
    assert dispersion == pytest.approx(92.9, abs=0.05) and poisson == pytest.approx(90.7, abs=0.05)
    e = blind_eds(scene)
    assert e.contributions == {"eds_cube": 0.0} and e.state == "established"


def test_single_class_fire_gives_a_single_label(tmp_path):
    # The one-class Gaussian world, at the size where the rule was validated (256 × 256).
    rng = np.random.default_rng(0)
    stiffness = np.exp(10.0 + 0.3 * generate(rng, "1 class, Gaussian"))
    mask = np.ones(stiffness.shape, bool)
    mask[0, 0] = False
    e = np.arange(0.0, 3.0, 0.01)
    channels = {
        "fire_stiffness": Channel("fire_stiffness", stiffness, mask, (0.044, 0.044), "nN/µm", {}),
        "eds_cube": Channel(
            "eds_cube",
            rng.poisson(50.0, (20, 20, e.size)).astype(float),
            np.ones((20, 20), bool),
            (0.44, 0.44),
            "counts",
            {},
            e,
        ),
    }
    ctx = Context("polymer", load_config("polymer"), tmp_path, tmp_path)
    ctx.scene = Scene("polymer", channels, {}, [])
    polymer_materials_stage(ctx)
    mat = ctx.results["materials"]
    assert mat["classes"] == ["single"] and mat["logv"] is None and mat["weights"] is None
    assert mat["labels"][0, 0] == -1 and (mat["labels"][mask] == 0).all()
    fire = next(x for x in mat["ledger"] if x.conclusion == "stiffness classes in FIRE")
    assert fire.value == 1 and fire.contributions == {"fire_stiffness": 0.0}
