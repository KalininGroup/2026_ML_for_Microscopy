"""Write the numbers of a run to results/RESULTS.md and results/numbers.json."""
import json


def write(out, n):
    """n: dict of plain numbers collected by the notebook."""
    (out / "numbers.json").write_text(json.dumps(n, indent=1, default=float), encoding="utf-8")
    lines = ["# Results of this run", "", "Made by `AFM_Trust_Score.ipynb`. Every number below was computed, none was typed.", ""]
    for section, values in n.items():
        lines += [f"## {section}", ""]
        for k, v in values.items():
            if isinstance(v, (list, tuple)):
                v = ", ".join(f"{x:.3g}" if isinstance(x, float) else str(x) for x in v)
            elif isinstance(v, float):
                v = f"{v:.3f}"
            lines.append(f"- {k}: {v}")
        lines.append("")
    text = "\n".join(lines)
    (out / "RESULTS.md").write_text(text, encoding="utf-8")
    return text
