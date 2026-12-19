"""Tip-height judgement: is this HR-AFM image too far, ideal or too close?

This mirrors Auto-HR-AFM (Arias, Zhang, Zahl, Hollen, J. Phys. Chem. A 2023), where a Detectron2
model segments image regions as far / ideal / close and the script moves the tip until the image
is ideal. We provide:
  1. a fast, label-free baseline score (`sharpness`) to rank images in a height stack, and
  2. a Claude vision judge (`judge_with_claude`) that returns far/ideal/close + a suggested z step,
     which is the decision an agent-driven microscope needs.
Test set: data/raw/HRAFM-exp-images/PTCDA/*_Z0..Z14.png (one molecule, 15 tip heights).
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .analysis import preprocess


def sharpness(img: np.ndarray) -> dict:
    """Label-free image-quality scores. Bonds visible = lots of fine, high-frequency detail."""
    x = preprocess(img, sigma=0.5)
    lap = ndi.laplace(x)
    f = np.abs(np.fft.fftshift(np.fft.fft2(x - x.mean())))
    h, w = f.shape
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot(yy - h / 2, xx - w / 2) / (min(h, w) / 2)
    hf = f[(r > 0.15) & (r < 0.6)].sum() / max(f[r > 0.01].sum(), 1e-9)
    return {"laplace_var": float(lap.var()), "hf_ratio": float(hf), "contrast": float(x.std())}


def z_index(path: Path) -> int | None:
    m = re.search(r"_Z(\d+)", path.stem)
    return int(m.group(1)) if m else None


JUDGE_PROMPT = """This is one constant-height HR-AFM frequency-shift image of a single molecule (CO tip).
Judge the tip-molecule distance: "far" (blurry, no bonds), "ideal" (sharp bonds, correct ring shapes)
or "close" (distorted, sharp artefact lines, Pauli-repulsion dominated). Suggest how to move the tip
in picometres (negative = approach, positive = retract). Always answer by calling the report_tip_height tool."""


_NO_FORCED_TOOL: set[str] = set()  # models that reject tool_choice "tool"/"any"

JUDGE_TOOL = {
    "name": "report_tip_height",
    "description": "Report the tip-molecule distance judgement for this HR-AFM image.",
    "input_schema": {
        "type": "object",
        "properties": {
            "distance": {"type": "string", "enum": ["far", "ideal", "close"]},
            "z_step_pm": {"type": "integer", "description": "negative = approach, positive = retract"},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "reason": {"type": "string", "description": "max 20 words"},
        },
        "required": ["distance", "z_step_pm", "confidence", "reason"],
    },
}


def judge_with_claude(img: np.ndarray, model: str | None = None, guard=None, item: str = "",
                      examples: list | None = None) -> dict:
    """Forced tool call -> always a complete, schema-valid answer (no truncated JSON)."""
    from anthropic import Anthropic
    from .agent import _image_block
    from .models import pick, log_usage
    from .cost_guard import Guard, Tracker, BudgetStop
    model = model or pick("fast")
    guard = guard or Guard(Anthropic())
    tr = Tracker(item=item or "tip-judge")
    try:
        content = []
        if examples:  # few-shot: labelled reference crops first (a stable, cacheable prefix)
            content.append({"type": "text", "text": "Labelled examples from the same microscope:"})
            for ex_img, ex_lab in examples:
                content += [{"type": "text", "text": f"Example, label = {ex_lab}:"}, _image_block(ex_img)]
            content[-1] = {**content[-1], "cache_control": {"type": "ephemeral"}}
            content.append({"type": "text", "text": "Now judge this new image:"})
        content += [_image_block(img), {"type": "text", "text": JUDGE_PROMPT}]
        kw = dict(model=model, max_tokens=300, tools=[JUDGE_TOOL],
                  messages=[{"role": "user", "content": content}])
        if model in _NO_FORCED_TOOL:
            resp = guard.create(tr, tool_choice={"type": "auto"}, **kw)
        else:
            try:
                resp = guard.create(tr, tool_choice={"type": "tool", "name": "report_tip_height"}, **kw)
            except BudgetStop:
                raise
            except Exception as e:  # some models refuse a forced tool call -> fall back to auto
                if "tool_choice" not in str(e):
                    raise
                _NO_FORCED_TOOL.add(model)
                resp = guard.create(tr, tool_choice={"type": "auto"}, **kw)
    except BudgetStop as e:
        return {"stop_reason": e.reason, "detail": str(e), "cost_usd": tr.spend_usd}
    log_usage(resp, "fast", "tip-height judge")
    out = next((dict(b.input) for b in resp.content if b.type == "tool_use"), None)
    if out is None:  # auto mode may answer in text: try to read the JSON from it
        text = "".join(getattr(b, "text", "") for b in resp.content)
        try:
            out = json.loads(text[text.find("{"): text.rfind("}") + 1])
        except Exception:
            out = None
    if out is None:
        text = "".join(getattr(b, "text", "") for b in resp.content)
        out = {"raw": text[:300], "stop_reason": f"no_tool_call ({resp.stop_reason})"}
    out["cost_usd"] = round(tr.spend_usd, 6)
    return out
