"""Final video script: one scene per evaluation criterion, one per section with conclusions and no criterion,
and the closing with the transfer between samples; each scene with a figure and numbers from comparison.json."""

import json
from pathlib import Path

from find_it_measure_it.report import comparison
from find_it_measure_it.report.texts import ENVIRONMENT

TITLE = "Presentation outline"
# The closing narrates the capabilities over the uncertainty table figures: conclusions by state.
CLOSING = ("Transfer between samples: channels and scales", ["uncertainty"])


def scenes(c: dict) -> list[dict]:
    (
        """The scenes, each with the conclusions, the reasons, and the figures of its sections; """
        """a scene without a figure is a ValueError."""
    )
    sections = {s["name"]: s for s in c["sections"]}
    groups = [(cr["name"], cr["sections"]) for cr in c["criteria"]]
    groups += [
        (s["title"], [s["name"]])
        for s in c["sections"]
        if not s["criteria"] and any(x["conclusions"] or x["not_applicable"] for x in s["samples"].values())
    ]
    out = []
    for title, names in groups + [CLOSING]:
        samples = {
            a: {
                k: [v for n in names for v in sections[n]["samples"].get(a, {}).get(k, [])]
                for k in ("conclusions", "not_applicable", "figures")
            }
            for a in c["samples"]
        }
        figures = [f for a in c["samples"] for f in samples[a]["figures"]]
        if not figures:
            raise ValueError(f'the scene "{title}" has no figure')
        out.append({"title": title, "samples": samples, "figures": figures, "closing": title == CLOSING[0]})
    return out


def save(output: Path) -> list[dict]:
    (
        """Writes output/script.md from the reread comparison.json; """
        """the challenge statement's outputs come from the three report.json files."""
    )
    c = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
    outputs = {a: r["outputs"] for a, r in comparison.read(output).items()}
    text = ENVIRONMENT.get_template("final_script.md.j2").render(c=c, title=TITLE, scenes=scenes(c), outputs=outputs)
    (output / "script.md").write_text(text, encoding="utf-8")
    return [{"file": "script.md", "title": TITLE}]
