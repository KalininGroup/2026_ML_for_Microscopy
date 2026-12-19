"""Tile triage: a fast labour model labels each tile; unclear ones go to the vision judge.

Every model call goes through Router and is tagged with the board and tile label, so
the ledger (and the overlay) shows which served model looked at each tile.
"""

from __future__ import annotations

import base64
import io
import json
import re

import numpy as np
from PIL import Image

TRIAGE_PROMPT = (
    "This is one 112x112 tile from a TEM survey. Is the image sharp (in focus) or "
    "blurry (out of focus)? Reply ONLY with JSON: "
    '{"label": "sharp" | "blurry" | "unclear", "confidence": 0.0-1.0}'
)
JUDGE_PROMPT = (
    "Look carefully at the fine detail before answering. "
    + TRIAGE_PROMPT
)


def png_data_uri(img: np.ndarray, size: int = 112) -> str:
    a = np.asarray(img, dtype=float)
    a = (255.0 * (a - a.min()) / (np.ptp(a) + 1e-9)).astype(np.uint8)
    im = Image.fromarray(a).resize((size, size))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _messages(img: np.ndarray, prompt: str) -> list[dict]:
    return [{"role": "user", "content": [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": png_data_uri(img)}},
    ]}]


def parse_label(text: str) -> tuple[str, float]:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if m:
        try:
            d = json.loads(m.group(0))
            return str(d.get("label", "unclear")).strip().lower(), float(d.get("confidence", 0.0))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return "unclear", 0.0


def triage_tiles(router, tiles: list[np.ndarray], *, board: str = "survey",
                 confidence_floor: float = 0.7) -> list[dict]:
    """Label every tile. Tiles labelled unclear or below the confidence floor are escalated."""
    results = []
    for i, img in enumerate(tiles):
        r = router.call("triage", _messages(img, TRIAGE_PROMPT), board=board, label=f"triage:tile{i}")
        label, conf = parse_label(r.text)
        escalated = label not in ("sharp", "blurry") or conf < confidence_floor
        served, role = r.served_model, "triage"
        if escalated:
            r2 = router.call("vision_judge", _messages(img, JUDGE_PROMPT), board=board,
                             label=f"judge:tile{i}")
            label2, conf2 = parse_label(r2.text)
            if label2 in ("sharp", "blurry"):
                label, conf = label2, conf2
            served, role = r2.served_model, "vision_judge"
        results.append({
            "tile": i, "label": label, "confidence": round(conf, 3),
            "role": role, "served_model": served, "escalated": escalated,
        })
    return results


def counts_by_model(results: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in results:
        out[r["served_model"]] = out.get(r["served_model"], 0) + 1
    return out
