"""Workflow: a list of stages passes the context from one stage to the next."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from find_it_measure_it.config import SampleConfig, load_config
from find_it_measure_it.contrast import contrast_stage
from find_it_measure_it.sample_state import sample_state_stage
from find_it_measure_it.features import features_stage
from find_it_measure_it.geometry import geometry_stage
from find_it_measure_it.wire_geometry import wire_geometry_stage
from find_it_measure_it.ingestion import load
from find_it_measure_it.wire_materials import wire_materials_stage
from find_it_measure_it.brass_materials import brass_materials_stage
from find_it_measure_it.polymer_materials import polymer_materials_stage
from find_it_measure_it.core import Scene, SampleState
from find_it_measure_it.plan import plan_stage
from find_it_measure_it.registration import registration_stage
from find_it_measure_it.wire_registration import wire_registration_stage
from find_it_measure_it.polymer_registration import polymer_registration_stage
from find_it_measure_it.report import report_stage
from find_it_measure_it.relief import relief_stage, feature_relief_stage
from find_it_measure_it.replay import replay_stage, no_replay_stage


@dataclass
class Context:
    sample: str
    cfg: SampleConfig
    data: Path
    output: Path  # output root; each sample writes to output/<sample>/
    scene: Scene | None = None
    state: SampleState | None = None
    results: dict = field(default_factory=dict)
    request: str | None = None  # the request the plan answers; if none typed, the sample's example request

    def __post_init__(self) -> None:
        if self.request is None:
            self.request = self.cfg.example_request


def load_stage(ctx: Context) -> None:
    ctx.scene = load(ctx.sample, ctx.data)


def save_scene_stage(ctx: Context) -> None:
    """Writes output/<sample>/scene.json: shape, px_um, unit, NaN and origin of each channel, plus the findings."""
    channels = {
        name: {
            "shape": list(c.data.shape),
            "px_um": list(c.px_um),
            "unit": c.unit,
            "nan": int(np.isnan(c.data).sum()),
            "origin": c.origin,
        }
        for name, c in ctx.scene.channels.items()
    }
    folder = ctx.output / ctx.sample
    folder.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        {"sample": ctx.sample, "channels": channels, "findings": ctx.scene.findings}, ensure_ascii=False, indent=2
    )
    (folder / "scene.json").write_text(text, encoding="utf-8")


# One list per sample: a sample-specific stage goes only in that sample's list, without checking ctx.sample.
STAGES: dict[str, list[Callable[[Context], None]]] = {
    "brass": [
        load_stage,
        registration_stage,
        brass_materials_stage,
        features_stage,
        relief_stage,
        feature_relief_stage,
        geometry_stage,
        contrast_stage,
        sample_state_stage,
        plan_stage,
        replay_stage,
        save_scene_stage,
        report_stage,
    ],
    "polymer": [
        load_stage,
        polymer_registration_stage,
        polymer_materials_stage,
        features_stage,
        relief_stage,
        feature_relief_stage,
        geometry_stage,
        contrast_stage,
        sample_state_stage,
        plan_stage,
        no_replay_stage,
        save_scene_stage,
        report_stage,
    ],
    "wire": [
        load_stage,
        wire_registration_stage,
        wire_materials_stage,
        features_stage,
        relief_stage,
        feature_relief_stage,
        wire_geometry_stage,
        contrast_stage,
        sample_state_stage,
        plan_stage,
        no_replay_stage,
        save_scene_stage,
        report_stage,
    ],
}


def run(sample: str, data: Path, output: Path, request: str | None = None) -> Context:
    ctx = Context(sample, load_config(sample), data, output, request=request)
    for stage in STAGES[sample]:
        stage(ctx)
    return ctx
