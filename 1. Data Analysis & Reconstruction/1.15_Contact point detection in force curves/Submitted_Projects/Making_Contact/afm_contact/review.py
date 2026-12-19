# Author: William W. Hyatt II

"""Build the offline viewer for checking and correcting contact points."""

import hashlib
import json
from pathlib import Path

from .report_data import _record


def _json(value):
    """Format the data as JSON so curve IDs can be safely included in the HTML."""
    text = json.dumps(value, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    return text.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")


def _render(stream, payload, pages, filename):
    """Put the viewer, editing tools and scan details into one HTML file."""
    identity = hashlib.sha256((_json(pages) if pages else payload).encode("ascii")).hexdigest()
    config = _json(dict(id=identity, pages=pages, filename=filename))
    page = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    editor = Path(__file__).with_name("editor.js").read_text(encoding="utf-8")
    scope = "This report includes all curves and measured samples. Keep the report and exports private."
    if pages:
        scope = "Keep this report and the matching .afmdata file together. The CSV includes all blocks."
    before, after = page.replace("__EDITOR__", editor).replace("__SCOPE__", scope).split("__CURVES__")
    stream.write(before + payload + after.replace("__SCAN__", config))


def write_report(stream, frame):
    """Show the flagged curves first, starting with the largest gap between models."""
    if not len(frame):
        raise ValueError("A review needs at least one curve")
    records = sorted(map(_record, frame), key=lambda r: (not r["review"], -r["gap_samples"]))
    if len({r["trace_id"] for r in records}) != len(records):
        raise ValueError("Each report trace_id must be unique")
    if len({r["review_policy"] for r in records}) != 1:
        raise ValueError("A report must use one review policy")
    if any(list(r["prediction"]) != list(records[0]["prediction"]) for r in records):
        raise ValueError("Expected consistent prediction columns throughout the report")
    _render(stream, _json(records), [], "")


def write_paged_report(stream, pages, filename):
    """Link the viewer to the file containing the measurements for a large scan."""
    if not pages:
        raise ValueError("Missing review data")
    _render(stream, "[]", pages, filename)
