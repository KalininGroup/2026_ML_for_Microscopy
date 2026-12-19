"""The JSON of a sample: stage results, the single ledger, the outputs the challenge statement asks for,
the criteria and the sections."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import jsonschema
import numpy as np

from find_it_measure_it.core import format_number

# Only for the annotation: the workflow imports the report, and importing it at runtime would create a cycle.
if TYPE_CHECKING:
    from find_it_measure_it.pipeline import Context

SCHEMA = Path(__file__).with_name("schema.json")
VERSION = 1
# Above this an array is summarized as a map and goes to the figures; the largest published parameter is the
# 6x6 covariance of the registration.
MAX_ELEMENTS = 64

# Key of ctx.results -> report section. A key outside this is an error.
SECTION = {
    "registration": "registration",
    "materials": "materials",
    "state": "materials",
    "contrast": "contrast",
    "geometry": "geometry",
    "features": "features",
    "relief": "features",
    "feature_relief": "features",
    "plan": "plan",
    "replay": "plan",
}
# Objects in memory for the following stages, with masks; their summary already goes in the indicated key.
IN_MEMORY = {"feature_objects": "features"}
TITLES = {
    "summary": "Summary and next step",
    "registration": "Registration and contradictions with the metadata",
    "materials": "Materials and sample state",
    "contrast": "Contrast",
    "geometry": "Geometry: BSD and AFM",
    "features": "Features and relief",
    "plan": "Response to request, plan and efficiency",
    "capabilities": "Sample capabilities",
    "uncertainty": "Uncertainty table",
}
STATES = ("established", "probable", "undecidable", "hypothesis")


@dataclass(frozen=True)
class Output:
    name: str
    origin: str  # where the challenge statement asks
    stage: str | None  # key of ctx.results; None: the output is the whole ledger
    field_name: str
    # The key of not_applicable that justifies the missing field; None: the field is required.
    reason: str | None = None


OUTPUTS = (
    Output(
        "detected and segmented features",
        'README, "Expected output"; PDF, "Measurement Workflow", step 1',
        "features",
        "features",
    ),
    Output(
        "depth and RMS of features, with interval",
        "PDF, task 3: estimate feature properties",
        "feature_relief",
        "features",
        "relief",
    ),
    Output("features ranked for the request", 'README, "Expected output"; PDF, task 3', "plan", "response"),
    Output("composition and relief contrast", "PDF, task 1", "contrast", "bands"),
    Output(
        "geometry from BSD compared to AFM",
        'README, "Expected output"; PDF, task 2',
        "geometry",
        "bands",
        "geometry from BSD",
    ),
    Output("material classes", 'PDF, "Measurement Workflow", step 2; "Evaluation"', "materials", "classes"),
    Output("mechanical response", 'PDF, "Measurement Workflow", step 5', "state", "mechanics", "mechanics"),
    Output("where to measure next", 'README, "Expected output"; PDF, task 3', "plan", "plan"),
    Output("channels that support each conclusion", 'README, "Expected output"; PDF, task 4', None, "contributions"),
    Output("uncertainty of each conclusion", 'README, "Expected output"; PDF, "Evaluation"', None, "interval"),
)
# The five criteria from the PDF ("Evaluation") and the sections where each is read.
CRITERIA = (
    ("feature detection and segmentation", ("features",)),
    ("EDS-supported material classification", ("materials",)),
    ("agreement between BSD-predicted geometry and AFM", ("geometry",)),
    ("quality of multimodal reasoning", ("registration", "uncertainty")),
    ("measurement plan efficiency and uncertainty report", ("plan", "uncertainty")),
)


def to_json(v, path: str):
    """One rule per type. NaN becomes null; infinity is an error, with the path."""
    if is_dataclass(v) and not isinstance(v, type):
        return {f.name: to_json(getattr(v, f.name), f"{path}.{f.name}") for f in fields(v)}
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v):
            raise TypeError(f"{path}: key that is not text")
        return {k: to_json(x, f"{path}.{k}") for k, x in v.items()}
    if isinstance(v, np.ndarray):
        if v.size > MAX_ELEMENTS:
            return {"shape": list(v.shape), "kind": str(v.dtype)}
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [to_json(x, f"{path}[{i}]") for i, x in enumerate(v)]
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        if math.isinf(v):
            raise ValueError(f"{path}: {v}")
        return None if math.isnan(v) else float(v)
    if v is None or isinstance(v, str):
        return v
    raise TypeError(f"{path}: {type(v).__name__} without conversion rule")


def scale_decade(scale_um: float) -> str:
    """The decade of the scale, as text: '0.01 to 0.1 µm'."""
    k = math.floor(math.log10(scale_um))
    return f"{format_number(10.0**k, max(0, -k))} to {format_number(10.0 ** (k + 1), max(0, -k - 1))} µm"


def capabilities(ledger: list[dict]) -> dict:
    """States per channel (from contributions) and per scale decade; counts conclusions without a published channel."""
    by_channel, by_scale = {}, {}
    for e in ledger:
        for c in e["contributions"]:
            by_channel.setdefault(c, dict.fromkeys(STATES, 0))[e["state"]] += 1
        by_scale.setdefault(scale_decade(e["scale_um"]), dict.fromkeys(STATES, 0))[e["state"]] += 1
    return {
        "by_channel": by_channel,
        "by_scale": by_scale,
        "without_contribution": sum(1 for e in ledger if not e["contributions"]),
    }


def _output(s: Output, res: dict, ledger: list[dict]) -> dict:
    base = {"name": s.name, "origin": s.origin}
    if s.stage is None:
        n = sum(1 for e in ledger if e[s.field_name])
        return base | {"state": "value", "ref": f"ledger.{s.field_name}", "caveats": {}, "fraction": n / len(ledger)}
    stage = res[s.stage]
    if stage.get(s.field_name) is not None:
        return base | {"state": "value", "ref": f"results.{s.stage}.{s.field_name}", "caveats": stage["not_applicable"]}
    if s.reason not in stage["not_applicable"]:
        raise ValueError(f"results[{s.stage!r}]: missing {s.field_name!r} and missing not_applicable[{s.reason!r}]")
    return base | {"state": "not applicable", "reasons": {s.reason: stage["not_applicable"][s.reason]}}


def build(ctx: Context) -> dict:
    """The report dictionary: only JSON types, no time and no absolute path; the figures are added later.

    Every key in `SECTION` must be in `ctx.results`: a missing stage is `KeyError` with its name, and never
    a missing section or a 'not applicable' output.
    """
    unknown = set(ctx.results) - SECTION.keys() - IN_MEMORY.keys()
    if unknown:
        raise KeyError(f"stages without a report section: {sorted(unknown)}")
    res, ledger = {}, []
    for key in SECTION:
        if key not in ctx.results:
            raise KeyError(f"missing stage results[{key!r}]")
        stage = to_json(ctx.results[key], f"results.{key}")
        missing = {"ledger", "not_applicable"} - stage.keys()
        if missing:
            raise KeyError(f"results[{key!r}] without {sorted(missing)}")
        ids = []
        for i, ev in enumerate(stage["ledger"]):
            ids.append(f"{key}.{i}")
            ledger.append({"id": ids[-1], "stage": key} | ev)
        stage["ledger"] = ids
        res[key] = stage
    if not ledger:
        raise ValueError("empty ledger: the report has no conclusion to show")
    sections = [{"name": "summary", "title": TITLES["summary"], "stages": [], "conclusions": []}]
    for name in dict.fromkeys(SECTION.values()):
        stages = [k for k, s in SECTION.items() if s == name]
        sections.append(
            {
                "name": name,
                "title": TITLES[name],
                "stages": stages,
                "conclusions": [i for k in stages for i in res[k]["ledger"]],
            }
        )
    sections += [
        {"name": n, "title": TITLES[n], "stages": [], "conclusions": []} for n in ("capabilities", "uncertainty")
    ]
    outputs = [_output(s, res, ledger) for s in OUTPUTS]  # before the summary: a missing plan.plan is its ValueError
    plan = res["plan"]["plan"]
    return {
        "version": VERSION,
        "sample": ctx.sample,
        "request": ctx.request,
        "findings": to_json(ctx.scene.findings, "findings"),
        "results": res,
        "ledger": ledger,
        "outputs": outputs,
        "criteria": [{"name": n, "sections": list(ss)} for n, ss in CRITERIA],
        "sections": sections,
        "summary": {
            "by_state": {e: sum(1 for x in ledger if x["state"] == e) for e in STATES},
            "next_step": plan[0] if plan else None,
        },
        "capabilities": capabilities(ledger),
        "figures": [],
    }


def text(rel: dict) -> str:
    """The canonical text: sorted keys, float by repr, NaN forbidden."""
    return json.dumps(rel, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"


def validate(rel: dict) -> None:
    """Validate the report against the JSON schema."""
    jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8"))).validate(rel)


def save(rel: dict, path: Path) -> dict:
    """Writes, rereads from disk and validates what was reread; returns the reread."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text(rel), encoding="utf-8")
    reloaded = json.loads(path.read_text(encoding="utf-8"))
    validate(reloaded)
    return reloaded
