"""Per-field image facts and error-map images for the analyst (C2, harness v3 Task 8).

    facts = field_facts(load_val_images([p["id"] for p in per_image]), per_image)
    content = analyst_content(run_dir, b0_run_dir(summary_path, results_dir), facts)
    HumanMessage(content=content)    # one text block, then up to 2*k PNG image blocks

`per_image` is the list `mh3.metrics.score_set` writes: {"id", "iou_martensite",
"frac_pred", "frac_gt"}, fractions as martensite share of the valid pixels (0..1).
Images are read only for the ids given (the validation ids of a run), never the test split.

Image blocks use LangChain's base64 data-block shape
{"type": "image", "source_type": "base64", "mime_type": "image/png", "data": ...};
langchain-core 1.9 `is_data_content_block` accepts it and langchain-anthropic 1.9
`_format_data_content_block` turns it into an Anthropic base64 image source.
"""

import base64
import io
import json
import math
import os

import numpy as np
from PIL import Image

MAX_SIDE_PX = 1568            # longest side the API takes without resizing it itself
MAX_BYTES = 1_500_000         # keep each PNG well below the API's per-image size limit

# What the colours mean, copied from mh3.metrics.error_map (the code that draws error_maps_val/).
COLOUR_KEY = ("Each error map shows the field's SEM image in gray. Red pixels are true martensite that was "
              "not predicted as martensite (missed martensite). Blue pixels are true ferrite that was "
              "predicted as martensite (false martensite). Yellow pixels are ignored in scoring. Pixels "
              "in plain gray are predicted correctly.")


def _num(x, digits):
    """Round a number; None for None, NaN or anything that is not a finite number."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return round(x, digits) if math.isfinite(x) else None


def field_facts(images, per_image):
    """One dict per field, worst martensite IoU first (fields without an IoU last).

    images: {id: HxW gray uint8 array}; a field without an image gets gray_mean/gray_std None.
    per_image: score_set's per-field list (keys id, iou_martensite, frac_gt, frac_pred).
    NaN values become None, so the result is valid JSON.
    """
    facts = []
    for p in per_image or []:
        sid = str(p["id"])
        img = images.get(sid)
        if img is not None:
            img = np.asarray(img, dtype=np.float64)
        facts.append({
            "id": sid,
            "iou_martensite": _num(p.get("iou_martensite"), 4),
            "true_frac": _num(p.get("frac_gt", p.get("true_frac")), 4),
            "pred_frac": _num(p.get("frac_pred", p.get("pred_frac")), 4),
            "gray_mean": _num(img.mean(), 1) if img is not None and img.size else None,
            "gray_std": _num(img.std(), 1) if img is not None and img.size else None,
        })
    # stable sort: fields with equal IoU keep the order of per_image (score_set sorts by id)
    return sorted(facts, key=lambda f: (f["iou_martensite"] is None, f["iou_martensite"] or 0.0))


def load_val_images(ids, data_root=None):
    """{id: gray image} through mh3.data.load_pair for exactly these ids (the run's validation ids).

    data_root: the folder that holds processed/ (default: $MH3_DATA, as load_pair reads it).
    An id that cannot be loaded is left out; this never raises for a single field.
    """
    from mh3.data import load_pair
    previous = os.environ.get("MH3_DATA")
    if data_root is not None:
        os.environ["MH3_DATA"] = os.path.abspath(data_root)  # load_pair reads the data root from here
    try:
        out = {}
        for sid in ids:
            try:
                out[str(sid)] = load_pair(str(sid))[0]
            except Exception:  # missing or broken file: the field just has no gray values
                continue
        return out
    finally:
        if data_root is not None:
            if previous is None:
                os.environ.pop("MH3_DATA", None)
            else:
                os.environ["MH3_DATA"] = previous


def b0_run_dir(summary_path, results_dir):
    """Run dir of the first B0 run in the platform's b0_summary.json, or None if it is not there."""
    try:
        with open(summary_path) as fh:
            run_ids = json.load(fh).get("run_ids") or []
    except (OSError, ValueError, AttributeError):
        return None
    if not run_ids:
        return None
    path = os.path.join(results_dir, "runs", str(run_ids[0]))
    return path if os.path.isdir(path) else None


def _png_b64(path):
    """(base64 PNG, note or None). Shrinks maps over MAX_SIDE_PX or MAX_BYTES. None if unreadable."""
    try:
        with open(path, "rb") as fh:
            raw = fh.read()
        with Image.open(io.BytesIO(raw)) as im:
            im.load()
            w, h = im.size
            if max(w, h) <= MAX_SIDE_PX and len(raw) <= MAX_BYTES and im.format == "PNG":
                return base64.standard_b64encode(raw).decode("ascii"), None
            im = im.convert("RGB")
            scale = min(1.0, MAX_SIDE_PX / max(w, h))
            while True:
                size = (max(1, round(w * scale)), max(1, round(h * scale)))
                buf = io.BytesIO()
                im.resize(size, Image.Resampling.LANCZOS).save(buf, format="PNG", optimize=True)
                if buf.tell() <= MAX_BYTES or min(size) <= 64:
                    break
                scale *= 0.8
    except Exception:
        return None
    note = f"shrunk from {w}x{h} to {size[0]}x{size[1]} pixels to fit the request size"
    return base64.standard_b64encode(buf.getvalue()).decode("ascii"), note


def _cell(x):
    return "none" if x is None else str(x)


def analyst_content(run_dir, b0_run_dir, facts, k=3):
    """LangChain content blocks for the analyst: one text block, then the error maps of the k worst
    fields (this run, then B0 when present). The text names which image is which and every missing map."""
    images, order, missing, notes = [], [], [], []
    for f in facts[:k]:
        sid = f["id"]
        sources = [("this run", run_dir)] + ([("B0", b0_run_dir)] if b0_run_dir else [])
        for who, base in sources:
            got = _png_b64(os.path.join(base, "error_maps_val", f"{sid}.png")) if base else None
            if got is None:
                missing.append(f"field {sid} ({who})")
                continue
            data, note = got
            images.append({"type": "image", "source_type": "base64", "mime_type": "image/png", "data": data})
            order.append(f"{len(images)} = field {sid}, {who}")
            if note:
                notes.append(f"The map of field {sid} ({who}) was {note}.")

    lines = ["Per-field facts of this run, worst martensite IoU first.",
             "true_frac and pred_frac are the martensite share of the field's scored pixels (0 to 1).",
             "gray_mean and gray_std are the mean and standard deviation of the field's gray SEM image (0 to 255).",
             "none means the value is not available. A field with iou_martensite none has no martensite "
             "in its ground truth."]
    if facts:
        lines.append("field  iou_martensite  true_frac  pred_frac  gray_mean  gray_std")
        lines += ["  ".join(_cell(f[c]) for c in ("id", "iou_martensite", "true_frac", "pred_frac",
                                                   "gray_mean", "gray_std")) for f in facts]
    else:
        lines.append("This run has no per-field scores.")
    lines.append("")
    if images:
        lines.append(COLOUR_KEY)
        lines.append("Images in order: " + "; ".join(order) + ".")
    else:
        lines.append("No images follow. Use the facts table only.")
    if b0_run_dir is None:
        lines.append("B0 error maps are not available on this platform.")
    if missing:
        lines.append("There are error maps missing for: " + "; ".join(missing) + ".")
    lines += notes
    return [{"type": "text", "text": "\n".join(lines)}] + images
