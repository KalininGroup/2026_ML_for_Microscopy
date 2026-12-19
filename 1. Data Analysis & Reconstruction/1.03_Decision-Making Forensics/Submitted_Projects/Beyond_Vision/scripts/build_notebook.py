"""Build and execute the two report notebooks without Jupyter.

    python scripts/build_notebook.py --aggregate   # notebooks/final_report_aggregate.ipynb (no raw data, no per-step file)
    python scripts/build_notebook.py               # notebooks/final_report.ipynb (needs data/ and the per-step file)

Both notebooks are front ends of scripts/make_final_report.py: they check that the committed result
files belong together and print the final tables. Neither reads a label through the loader, fits
anything or scores anything.

- The aggregate notebook is the one a reader of a distributed copy can run. It uses the summary
  result, the freeze records and the DEV summaries only, rebuilds the three figures that are
  functions of those files, and shows the committed copy of the accuracy figure. Its outputs embed
  no AFM imagery and no step-level choices.
- The full notebook also rebuilds the figures that need reports/locked_eval_per_step.json (the
  held-out labels, not distributed) and data/ (the organisers' files, not distributed).

This script writes a notebook file and runs its cells in order in one namespace, storing printed
text, Markdown and images as cell outputs, so the committed notebook shows what the code produced.
To re-execute one in Jupyter: `pip install -r requirements-notebook.txt` (Jupyter is not in
requirements.txt) and use the project environment as kernel.
"""
import argparse
import base64
import contextlib
import io as stdio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = {False: ROOT / "notebooks/final_report.ipynb", True: ROOT / "notebooks/final_report_aggregate.ipynb"}

TITLE = """# Decision-Making Forensics — final report notebook{suffix}

Team Beyond Vision · ML for Microscopy Hackathon 3, challenge 1.3 · 15–17 December 2026

An LLM agent picked 1 of 20 AFM image patches, 100 times per trace. This notebook reproduces the final tables and
figures of the project from the committed result files.

**What it does and does not do**

- It fits nothing, selects nothing and scores nothing. The models are the ones frozen in
  `configs/final_eval_frozen.json` before any held-out label was read; the held-out evaluation ran once
  (`reports/locked_eval.json`) and is not rerun here.
{inputs}
- **DEV** = steps 0–69 of each trace (model fitting and selection; nested cross-validation). **LOCKED** = steps 70–99
  (30 held-out decisions per trace). The two are never mixed in one number.
- Wording: a trace "behaves as if" it prefers something. The models describe choices; they do not identify the
  agent's prompt, internal reasoning or a unique underlying objective.

Run from the project environment (`README.md`, "Reproducing")."""

INPUTS = {
    False: """- It reads no label through the data loader. Held-out choices come from `reports/locked_eval_per_step.json`, written by
  that single run (it holds the held-out labels and is not distributed). Candidate patches and the image come from
  `data/` (the organisers' files, not distributed). Without those two inputs use `final_report_aggregate.ipynb`.""",
    True: """- **Aggregate version.** It needs neither the raw data nor the step-by-step file of held-out choices: it uses the
  summary result, the two freeze records and the development summaries. It rebuilds every table and the three figures
  that depend on those files only, and shows the committed copy of the accuracy figure. The preference maps and the
  chosen-against-predicted figure need the step-by-step file and the organisers' data; they are rebuilt by the full
  notebook (`final_report.ipynb`), which only someone holding both inputs can run.""",
}

SETUP = """import json, sys
from pathlib import Path
from IPython.display import Image, Markdown, display

from dmf import io
ROOT = io.project_root()
sys.path.insert(0, str(ROOT / "scripts"))
import make_final_report as report

src = report.sources(aggregate={aggregate})   # asserts that the result belongs to the freeze record{extra}
tables = {{s.split("\\n", 1)[0].strip(): "## " + s for s in report.markdown(src).split("\\n## ")[1:]}}
show = lambda name: display(Image(filename=str(ROOT / "reports/figures" / name)))"""

INTEGRITY_MD = {
    False: """## 0. Integrity of what is being reported

The freeze records are verified against the current code, configuration, protocol and raw data; the result, the
reviewed preview, the attempt marker, the access log and the step-by-step file are checked against one another.""",
    True: """## 0. Integrity of what is being reported

Every check that the files present allow: the seals of the freeze records, the hashes of the frozen code,
configuration and protocol, and the links between record, reviewed preview, result, attempt marker and access log.
The raw-data hashes are compared only when `data/` is present, and the step-by-step file only in the full notebook.""",
}

MAPS_MD = {
    False: None,
    True: """## 4 and 5. Preference maps; chosen against predicted

These two figures are built from the step-by-step file of held-out choices and from the organisers' image and patches,
so this notebook does not rebuild or embed them. If `reports/figures/final_preference_maps.png` and
`reports/figures/final_chosen_vs_predicted.png` are distributed with this copy, they are the versions produced by the
full notebook from the same single evaluation.

Summary that does not need them: under each trace's explanation model, the median utility percentile (among all
56,169 windows of the image) at the 30 candidates it chose on held-out steps was 79 % (`gpt0`), 80 % (`gpt1`) and
90 % (`gpt2`) — a descriptive statistic computed by the full notebook, not a test.""",
}


def cell_sources(aggregate: bool) -> list[tuple[str, str]]:
    draw = (lambda fn, name: f'show("{name}")   # committed copy; rebuilding needs the step-by-step file') if aggregate \
        else (lambda fn, name: f'report.{fn}(src); show("{name}")')
    out = [
("md", TITLE.format(suffix=" (aggregate version)" if aggregate else "", inputs=INPUTS[aggregate])),
("code", SETUP.format(aggregate=aggregate, extra="" if aggregate else " and the per-step file to the result")),
("md", INTEGRITY_MD[aggregate]),
("code", """for check, outcome in report.integrity(src):
    print(f"ok  {check}: {outcome}")"""),
("md", """## 1. Can the choices be predicted? Held-out accuracy

Primary endpoint, fixed in advance: top-1 hits of each GPT trace's prediction model on its 30 held-out decisions,
tested against chance (5 %) with an exact one-sided binomial test. The p-values below are unadjusted; each is compared
with the Bonferroni threshold 0.05 / 3 ≈ 0.0167."""),
("code", """display(Markdown(tables["1. Prediction on held-out decisions — GPT traces"]))"""),
("code", draw("fig_accuracy", "final_accuracy_locked.png")),
("md", """**Reading.** All three traces are predicted above chance on decisions the models never saw: 6, 7 and 14 hits of 30
(20 %, 23 %, 47 %) against an expected 1.5 (unadjusted one-sided p = 0.0033, 0.00057, 4 × 10⁻¹¹; threshold 0.0167). The
null hypothesis is independent uniform choice among the 20 candidates. The held-out accuracies are lower than the
cross-validated development figures and the Wilson intervals are nominal and wide (30 decisions). On this small sample
the models look over-confident: their probabilities imply 33 %, 34 % and 55 % top-1. That is an observation on 30
decisions per trace, not a general statement about calibration.

The organisers' example reward (largest mean intensity) scores 0, 4 and 9 of 30. For `gpt2`, 14 against 9 is a
descriptive difference: no test of the model against this baseline was specified in advance, and "above chance" is
not "above the baseline". A single-feature rule picked on the development data does not hold up (1, 2 and 4 of 30)."""),
("md", """## 2. What does each trace behave as if it values? Reward functions

One explanation model per trace: a conditional logit on 11 patch-content features in four families. Utility of a patch
is a weighted sum of standardised features; the choice probability is the softmax of utility over the 20 candidates."""),
("code", "report.fig_reward_functions(src); show(\"final_reward_functions.png\")"),
("code", """display(Markdown(tables["5. Reward functions — explanation models (fitted on DEV, evaluated above)"]))"""),
("md", """**Reading, at the level the evidence supports.**

- `gpt0` behaves as if it prefers patches that score high on a positive-curvature proxy (`ridge_dark`): dark valleys
  between brighter bands, band edges. The proxy is an image statistic, not a detector of dark lines or domain walls.
  Conditional on the other features the trace also leans towards lower mean intensity.
- `gpt1` behaves as if it prefers smoother patches that are bright relative to their own intensity range, and avoids
  curvature, gradients and bright extremes. This is an association at the level of feature families and direction; no
  single feature is identified.
- `gpt2` behaves as if it prefers fine-scale edge structure together with a lower spread of intensities — **both
  measured on the patch rescaled to its own intensity range**. That is spread relative to the patch's own range, not
  necessarily low absolute contrast in the AFM image. The evidence is for the edges family as a whole, not for one
  feature.

Coefficients come from the development data. They are predictive descriptions of choices: features within a family
are correlated, other feature sets might predict as well, and nothing here identifies a unique objective or a physical
or causal mechanism. The next section tests, on held-out decisions, the statements that were fixed in advance."""),
("md", """## 3. Do the findings hold on held-out decisions? Four statements fixed in advance"""),
("code", """display(Markdown(tables["2. Confirmatory contrasts (one family of four; direction fixed from DEV; read from 98.75 % intervals)"]))"""),
("code", "report.fig_contrasts(src); show(\"final_contrasts_locked.png\")"),
("md", """**Reading.** All four pre-specified directional comparisons met their held-out confirmation criterion (the
Bonferroni-adjusted 98.75 % bootstrap interval lies on the predicted side of zero): `gpt0` and `gpt1`, which answered
identical candidate sets, are better predicted by separate coefficients than by shared ones; the curvature feature
carries predictive information for `gpt0` beyond the other ten features; the edges family does so for `gpt2`; and the
`gpt0` model ranks `gpt2`'s choices below chance. The curvature ablation had low simulated power (33 % in the one
scenario simulated before the evaluation); it met the criterion, which is one outcome and does not change that
estimate. The intervals are approximate, conditional on the fitted models, and treat the 30 steps as exchangeable.
Meeting the criterion means incremental predictive information on these 30 decisions — it supports the predictive
contribution of a feature or family, not a causal or physical mechanism and not the agent's true objective."""),
    ]
    if aggregate:
        out.append(("md", MAPS_MD[True]))
    else:
        out += [
("md", """## 4. Where on the image? Preference maps with the held-out choices"""),
("code", """report.fig_maps(src); show("final_preference_maps.png")"""),
("md", """## 5. Chosen against predicted, case by case

The first twelve held-out decisions of each trace, in order — no selection of cases."""),
("code", """report.fig_chosen_vs_predicted(src); show("final_chosen_vs_predicted.png")"""),
        ]
    out += [
("md", """## 6. Do the traces share a preference pattern? Transfer between traces"""),
("code", """display(Markdown(tables["4. Whose model ranks whose choices — mean rank − 0.5 on held-out decisions"]))"""),
("code", "report.fig_transfer(src); show(\"final_transfer_locked.png\")"),
("md", """**Reading.** Only the three own-model point estimates are above chance (+0.31, +0.29, +0.36); the six foreign-model
estimates are at or below chance (−0.29 to −0.03), and a foreign model's top-1 hits are 0–2 of 30. This table is
descriptive. Only one of its six foreign cells — `gpt2`'s choices under the `gpt0` model — was a statement fixed in
advance (section 3); two of the foreign nominal intervals include zero (`gpt1` model on `gpt0`, `gpt2` model on
`gpt1`). On the development decisions the picture was not uniform either: the `gpt1` raw-feature model ranked `gpt2`'s
choices slightly above chance (+0.08), its rescaled and combined models below.

What this supports: the runs show different revealed preference patterns, and one fitted reward function does not
describe them all. What it does not support: that the runs share no preference component, or anything about why they
differ — prompts, displays and settings are unknown — and a negative value is not evidence of an opposite goal."""),
("md", """## 7. Everything else that was scored"""),
("code", """for key in ("3. Descriptive contrasts (nominal 95 % intervals; no reading attached)",
            "6. Simulated traces (descriptive; same pipeline, no dedicated feature work for `simulated3`–`6`)",
            "7. DEV against LOCKED, side by side (different quantities; never pooled)"):
    display(Markdown(tables[key]))"""),
("md", """## 8. Limits

- One AFM image, densely re-sampled: 94–95 % of held-out candidates lie within 5 px of a candidate used for fitting.
  The test is on unseen candidate sets of the same image, not on new image content.
- 70 decisions for development and 30 held out per trace. Intervals are wide.
- What the agent was shown (montage, scaling, colour map), its prompt and whether it saw its history are unknown.
- The features, the representation menu and the comparators were chosen with the development data in view. Features
  are correlated within families; coefficients are predictive descriptions of behaviour, not an identified true
  reward, and no causal or physical claim is made. No noise ceiling is estimated; the recovery benchmark with planted
  objectives (`docs/RECOVERY_BENCHMARK.md`) shows what the method can and cannot identify at this sample size and is
  not evidence about GPT.
- Bootstrap intervals are approximate, conditional on the fitted models, and treat steps as exchangeable. The two
  test families (three accuracy tests; four contrasts) are separate; there is no joint 5 % guarantee across them.
- The models look over-confident on the 30 held-out decisions per trace.
- The single-feature rules chosen on the development data fail on held-out decisions (1, 2, 4 of 30).
- `gpt2`: 14 of 30 for the model against 9 of 30 for the organisers' mean-intensity reward; that difference was not
  tested.
- Label protection was a logical safeguard, not isolation; the early schema-level exposures are listed in
  `docs/DATA_AUDIT.md` §0. `gpt1`'s raw model scored more top-1 hits (10 of 30) than its pre-specified prediction model
  (7 of 30), with a lower log score; the pre-specified model is the one reported, and the roles were not changed after
  the results.

Full record: `docs/EXPERIMENT_LOG.md` (every quoted number), `docs/DECISION_LOG.md`, `docs/FINAL_EVAL_PROTOCOL.md`,
`docs/REVIEW_LOG.md`."""),
    ]
    return out


class _Collector:
    """Receives what the cells display when the notebook is executed by this script."""

    def __init__(self):
        self.outputs = []

    def display(self, obj):
        self.outputs.append(obj)


IMPORT_LINE = "from IPython.display import Image, Markdown, display\n"


class Image:
    def __init__(self, filename):
        self.data = Path(filename).read_bytes()


class Markdown:
    def __init__(self, text):
        self.text = text


def _lines(text: str) -> list[str]:
    return text.splitlines(keepends=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--aggregate", action="store_true", help="build the aggregate notebook (no raw data, no per-step file)")
    aggregate = parser.parse_args().aggregate
    collector = _Collector()
    # IPython is not a dependency of the project: when this script runs the cells, the three display names are
    # provided here and the notebook's own import line is skipped. In Jupyter the import line does the same job.
    namespace, cells, count = {"__name__": "__main__", "Image": Image, "Markdown": Markdown, "display": collector.display}, [], 0
    for kind, source in cell_sources(aggregate):
        if kind == "md":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": _lines(source)})
            continue
        count += 1
        collector.outputs, buffer = [], stdio.StringIO()
        with contextlib.redirect_stdout(buffer):
            exec(compile(source.replace(IMPORT_LINE, ""), f"<cell {count}>", "exec"), namespace)
        outputs = []
        if buffer.getvalue():
            outputs.append({"output_type": "stream", "name": "stdout", "text": _lines(buffer.getvalue())})
        for obj in collector.outputs:
            data = {"image/png": base64.b64encode(obj.data).decode(), "text/plain": ["<figure>"]} if isinstance(obj, Image) \
                else {"text/markdown": _lines(obj.text), "text/plain": _lines(obj.text)}
            outputs.append({"output_type": "display_data", "metadata": {}, "data": data})
        cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "outputs": outputs, "source": _lines(source)})
    notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                             "language_info": {"name": "python", "version": sys.version.split()[0]}}}
    for i, cell in enumerate(notebook["cells"]):
        cell["id"] = f"cell-{i:02d}"
    out = OUT[aggregate]
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False))
    print(f"wrote {out.relative_to(ROOT)}: {len(cells)} cells, {count} executed")


if __name__ == "__main__":
    main()
