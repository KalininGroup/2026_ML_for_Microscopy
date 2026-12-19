"""A synthetic Context with all keys that the report reads, without real data."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from find_it_measure_it.config import load_config
from find_it_measure_it.features import Feature
from find_it_measure_it.pipeline import Context
from find_it_measure_it.core import Action, Channel, Scene, Evidence
from find_it_measure_it.report import report_stage
from find_it_measure_it.report.texts import num
from find_it_measure_it.replay import EXEMPTIONS, no_replay_stage


def _channel(name: str, shape: tuple, px: float) -> Channel:
    g = np.random.default_rng(len(name))
    return Channel(name, g.normal(size=shape), np.ones(shape[:2], bool), (px, px), "a.u.", {"file": f"{name}.tif"})


def _disk(n: int, cy: int, cx: int, r: int) -> np.ndarray:
    y, x = np.mgrid[:n, :n]
    return (y - cy) ** 2 + (x - cx) ** 2 <= r * r


def synthetic_ctx(sample: str, output: Path) -> Context:
    """Each stage publishes a ledger and not_applicable; mechanics does not apply and the rest has value."""
    cfg = load_config(sample)
    # the grid is a synthetic channel
    cfg = cfg.model_copy(update={"state": cfg.state.model_copy(update={"grid": "se"})})
    ctx = Context(sample, cfg, output / "data", output)
    channels = {"se": _channel("se", (40, 40), 0.05), "eds_cube": _channel("eds_cube", (10, 10, 4), 0.2)}
    ctx.scene = Scene(
        sample,
        channels,
        {},
        [{"kind": "empty file", "file": "x_raw.tif", "detail": "x_raw: no finite value in x_raw.tif"}],
    )
    ev = Evidence
    rotation = np.zeros((10, 10), int)
    rotation[:, 5:] = 1
    rotation[0, 0] = -1
    class_name = np.zeros((40, 40), int)
    class_name[:, 20:] = 1
    class_name[0] = -1
    fs = [
        Feature("pit", "se", None, _disk(40, 20, 20, 6), (1.0, 1.0), 0.28, None, 1.0, 0.9),
        Feature("region", "eds_cube", "Cu-rich", rotation == 0, (1.0, 0.5), 2.0, 90.0, 2.0, 0.6),
    ]
    ctx.results = {
        "registration": {
            "bridges": [{"fixed": "se", "moving": "eds_cube", "A": np.eye(2, 3), "cov": np.eye(6) * 1e-4}],
            "not_applicable": {},
            "ledger": [ev("registration of eds_cube on se", 10.3, None, {}, 1.48, "z = 10.3", "undecidable")],
        },
        "materials": {
            "channel": "eds_cube",
            "classes": ["Cu-rich", "Zn-rich"],
            "labels": rotation,
            "not_applicable": {},
            "ledger": [
                ev(
                    "composition classes in the EDS",
                    2,
                    None,
                    {"eds_cube": 6.17},
                    0.444,
                    "D = 2.81 against 2",
                    "probable",
                )
            ],
        },
        "state": {
            "grid": "se",
            "classes": ["Cu-rich", "Zn-rich"],
            "prob": {"Cu-rich": np.full((40, 40), 0.6), "Zn-rich": np.full((40, 40), 0.4)},
            "coverage": np.ones((40, 40)),
            "class_name": class_name,
            "ceiling": "probable",
            "pixel_states": {"established": 0, "probable": 1500, "undecidable": 60, "hypothesis": 0},
            "dice": {"value": 0.41, "chance": 0.35, "interval": (0.30, 0.52)},
            "height_um": np.zeros((40, 40)),
            "height_source": np.ones((40, 40), int),
            "height_variance": {"0.111 to 0.334 µm": np.full((40, 40), 1e-6)},
            "not_applicable": {"mechanics": "the brass configuration has no mechanical channel"},
            "ledger": [
                ev(
                    "Cu-rich phase in the grid",
                    0.42,
                    (0.38, 0.47),
                    {"eds_cube": 1.2, "bsd_composition": 0.0},
                    0.444,
                    "64 draws of the registration",
                    "probable",
                )
            ],
        },
        "contrast": {
            "bands": [
                {
                    "response": "bsd_composition",
                    "band_um": (0.111, 0.334),
                    "applies": {"composition": True},
                    "unique_composition": 0.12,
                    "unique_relief": 0.30,
                    "shared": 0.05,
                },
                {"response": "se", "band_um": (0.0279, 0.111), "applies": False, "reason": "σ1 < 1 px"},
            ],
            "not_applicable": {"composition itself": "σ1 of 0.56 px, below 1 px"},
            "ledger": [
                ev(
                    "contrast of bsd_composition between 0.111 and 0.334 µm: relief",
                    0.30,
                    (0.25, 0.36),
                    {"afm_trace": 0.30, "eds_cube": 0.12},
                    0.334,
                    "partial R² in the bootstrap",
                    "probable",
                )
            ],
        },
        "geometry": {
            "bands": [
                {
                    "band_um": (0.0279, 0.111),
                    "applies": True,
                    "ratio_ours": 0.26,
                    "ratio_saved": 0.30,
                    "interval_ours": (np.float64(0.21), np.float64(0.31)),
                    "interval_saved": (np.float64(0.27), np.float64(0.34)),
                },
                {
                    "band_um": (0.111, 0.334),
                    "applies": True,
                    "ratio_ours": 0.60,
                    "ratio_saved": 0.60,
                    "interval_ours": (0.55, 0.65),
                    "interval_saved": (0.55, 0.65),
                },
            ],
            "height_nm": np.zeros((40, 40)),
            "not_applicable": {},
            "ledger": [
                ev(
                    "the saved height follows the AFM between 0.0279 and 0.111 µm",
                    np.float64(0.2955),
                    (np.float64(0.266), np.float64(0.342)),
                    {"bsd_quadrants": 0.057, "saved_height": 0.077},
                    0.111,
                    "ratio r ÷ ceiling, blocks outside the fit",
                    "established",
                )
            ],
        },
        "features": {
            "segmenter": "classical",
            "features": [{"kind": f.kind, "channel": f.channel} for f in fs],
            "not_applicable": {},
            "ledger": [ev("pit in se", 1, None, {}, 0.05, "classical detector", "hypothesis")],
        },
        "feature_objects": fs,
        "relief": {
            "channel": "se",
            "noise_nm": 1.08,
            "rms_nm": np.full((17, 17), np.nan),
            "not_applicable": {},
            "ledger": [
                ev(
                    "AFM noise in the band",
                    1.0804,
                    None,
                    {"afm_trace": 0.5, "afm_retrace": 0.5},
                    1.11,
                    "trace − retrace ÷ √2 <lower limit> & edge",
                    "established",
                )
            ],
        },
        "feature_relief": {
            "channel": "se",
            "not_applicable": {},
            "features": [
                {
                    "index": 0,
                    "kind": "pit",
                    "channel": "se",
                    "n_blocks": 20,
                    "rms_nm": 46.95,
                    "rms_interval_nm": (5.73, 167.0),
                    "rms_over_background": 16.2,
                    "depth_nm": 326.5,
                    "depth_interval_nm": (315.5, 341.9),
                    "n_null": 23,
                    "null_nm": (6.4, 72.7),
                },
                {
                    "index": 1,
                    "kind": "region",
                    "channel": "eds_cube",
                    "not_applicable": "outside the se grid; the relief of the eds_cube candidates is that of the plane",
                },
            ],
            "ledger": [
                ev("depth of pit 0 in se", 326.5, (315.5, 341.9), {"se": 1.0}, 1.35, "ring of 1.35 µm", "hypothesis")
            ],
        },
        "plan": {
            "query": {"text": ctx.cfg.example_request},
            "response": [{"index": 0, "p": 0.7, "rms_nm": np.nan}],
            "plan": [
                {
                    "index": 0,
                    "decide": "material",
                    "action": Action("eds_block", (0, 0, 1, 1), 30.0, "Cu-rich"),
                    "cumulative_cost_s": 30.0,
                },
                {
                    "index": 0,
                    "decide": "relief",
                    "action": Action("afm_window", (0, 0, 1, 1), 64.0, "relief"),
                    "cumulative_cost_s": 94.0,
                },
            ],
            "cost": {"plan_s": 94.0, "reposition_sensitivity_s": {"0": 94.0, "60": 154.0, "300": 394.0}},
            "not_applicable": {},
            "ledger": [
                ev(
                    "response to the request",
                    1,
                    (1.0, 2.0),
                    {"eds_cube": 0.4, "afm_trace": 0.6},
                    1.35,
                    "candidates with p ≥ 0.5",
                    "probable",
                )
            ],
        },
    }
    # replay is only for brass; in other samples, the real stage declares the reason
    if sample == "brass":
        ctx.results["replay"] = {
            "exemptions": list(EXEMPTIONS),
            "not_applicable": {},
            "ledger": [
                ev(
                    "the recommended plan reaches the targets before the full raster, and with lower Brier",
                    "wins",
                    (0.1, 0.2),
                    {},
                    1.0,
                    "fraction of seeds in which the plan wins",
                    "probable",
                ),
                ev(
                    "the BSD order adds information",
                    "no winner",
                    (-0.1, 0.1),
                    {},
                    1.0,
                    "paired difference of the Brier score",
                    "undecidable",
                ),
            ],
        }
    else:
        no_replay_stage(ctx)
    return ctx


# What each sample allows, in synthetic form: the wire has no BSD and only the polymer has a mechanical channel;
# the replay only on brass already comes from synthetic_ctx. The values are round markers, without number or
# draft state; the tests do not compare them with anything fixed, only check the texts in relation to the JSON.


def _change_brass(ctx) -> None:
    """Brass is the synthetic_ctx itself."""


def _change_polymer(ctx) -> None:
    """Polymer has a mechanical channel: stiffness and adhesion."""
    ctx.scene.findings = []
    ctx.results["state"] |= {"mechanics": ["stiffness", "adhesion"], "not_applicable": {}}


def _change_wire(ctx) -> None:
    """Wire has no mechanical channel and no BSD; geometry from AFM and EDS."""
    ctx.results["state"]["not_applicable"] = {"mechanics": "the wire configuration has no mechanical channel"}
    ctx.results["geometry"] = {
        "not_applicable": {"geometry from BSD": "the wire has no BSD"},
        "ledger": [
            Evidence(
                "AFM relief follows the EDS class",
                12.5,
                (7.5, 17.5),
                {"afm_trace": 0.6, "eds_cube": 0.4},
                0.5,
                "Δh between classes, blocks drawn in the average transform",
                "probable",
            )
        ],
    }


CHANGES = {"brass": _change_brass, "polymer": _change_polymer, "wire": _change_wire}


def three_samples(output: Path) -> dict[str, dict]:
    """The three synthetic report.json in output/<sample>/, with figures and texts; returns the reread ones."""
    rels = {}
    for sample, change in CHANGES.items():
        ctx = synthetic_ctx(sample, output)
        change(ctx)
        report_stage(ctx)
        rels[sample] = json.loads((output / sample / "report.json").read_text(encoding="utf-8"))
    return rels


# Number in text: optional sign, digits and optional decimal point, the format of format_number (without thousands
# separator).
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


class _TextExtractor(HTMLParser):
    """The text nodes of a page, outside <style>."""

    def __init__(self, html: str):
        super().__init__(convert_charrefs=True)
        self.parts, self._style = [], False
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        self._style = self._style or tag == "style"

    def handle_endtag(self, tag):
        self._style = self._style and tag != "style"

    def handle_data(self, data):
        if not self._style:
            self.parts.append(data)


def visible_text(html: str) -> str:
    """Return the visible text of an HTML page, joined by newlines."""
    return "\n".join(_TextExtractor(html).parts)


def numbers_in_json(rels: dict[str, dict]) -> set[str]:
    """The numbers that the three report.json files write, in text form: each numeric value via num, the numbers
    written inside strings and keys, and the total entries of each ledger."""
    findings = set()

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                findings.update(NUMBER.findall(k))
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str):
            findings.update(NUMBER.findall(x))
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            findings.add(num(x))

    for r in rels.values():
        walk(r)
        findings.add(num(len(r["ledger"])))
    return findings


def numbers_not_in_json(text: str, rels: dict[str, dict]) -> set[str]:
    """Return the numbers in text that are not in the JSON files."""
    return set(NUMBER.findall(text)) - numbers_in_json(rels)
