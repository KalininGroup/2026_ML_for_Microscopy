"""Report for a sample: validated JSON, figures, HTML, proof, and script in output/<sample>/; and the documents of the
set of the three samples in output/."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from find_it_measure_it.report import comparison, figures, json_output, pages, proof, script, texts

if TYPE_CHECKING:  # annotation only: the pipeline imports this stage, and running the import would create a cycle
    from find_it_measure_it.pipeline import Context


def report_stage(ctx: Context) -> None:
    """Build and write the JSON, generate the figures, and write the texts from the re-read JSON, in
    output/<sample>/."""
    folder = ctx.output / ctx.sample
    rel = json_output.build(ctx)
    rel["figures"] = figures.generate(ctx, rel, folder / "figures")
    texts.save(json_output.save(rel, folder / "report.json"), folder)


# The set documents, in order: each step reads the three report.json or the re-read comparison.json and returns
# [{"file", "title"}], relative to output. Filled step by step, as in pipeline.STAGES.
DELIVERY_STEPS: list[Callable[[Path], list[dict]]] = [comparison.save, proof.save, script.save]


def deliver(output: Path) -> list[dict]:
    """The set documents, in the order of DELIVERY_STEPS, and finally the index, which checks links, anchors, and
    figures of every page."""
    docs = [d for step in DELIVERY_STEPS for d in step(output)]
    return docs + pages.save(output, docs)
