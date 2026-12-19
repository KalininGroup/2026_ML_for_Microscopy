"""HTML, proof and script: pure functions from the JSON read back from disk, using jinja2 templates."""

import math
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape

from find_it_measure_it.core import format_number

TEMPLATES = Path(__file__).with_name("templates")
FILES = {"report.html": "report.html.j2", "proof.md": "proof.md.j2", "script.md": "script.md.j2"}


def num(v) -> str:
    """Number for the text: integer without decimal places, the rest with three significant
    digits, via format_number."""
    if isinstance(v, str):
        return v
    if v is None:
        return "no data"
    if isinstance(v, int) or v == 0:
        return format_number(v, 0)
    return format_number(v, max(0, 2 - math.floor(math.log10(abs(v)))))


# Escaping only applies to HTML: in the proof and script, "<" and "&" are plain text.
ENVIRONMENT = Environment(
    loader=FileSystemLoader(TEMPLATES),
    undefined=StrictUndefined,
    trim_blocks=True,
    lstrip_blocks=True,
    keep_trailing_newline=True,
    autoescape=select_autoescape(enabled_extensions=("html.j2",), default=False),
)
ENVIRONMENT.filters["num"] = num


def render(rel: dict) -> dict[str, str]:
    ev = {e["id"]: e for e in rel["ledger"]}
    return {name: ENVIRONMENT.get_template(model).render(r=rel, ev=ev) for name, model in FILES.items()}


def save(rel: dict, folder: Path) -> None:
    for name, text in render(rel).items():
        (folder / name).write_text(text, encoding="utf-8")
