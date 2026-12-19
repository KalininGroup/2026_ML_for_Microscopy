"""Write the run report (Markdown + JSON) into the run directory."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

from .agent import RunResult

_ICON = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP", "pending": "?"}


def write_report(result: RunResult, run_dir: str | Path, stem: str = "") -> Path:
    """Write report.md + run.json (or report_<stem>.md + run_<stem>.json) into run_dir."""
    run_dir = Path(run_dir)
    sfx = f"_{stem}" if stem else ""
    (run_dir / f"run{sfx}.json").write_text(json.dumps(asdict(result), indent=2, default=str))

    lines = [
        f"# TEM agent run: {result.protocol}",
        "",
        f"**Overall: {'PASSED' if result.passed else 'FAILED'}** · duration {result.duration_s:.0f} s · "
        f"LM calls {result.lm_calls} · CLI-reported cost ${result.cost_usd:.2f}",
        "",
        "## Verified step results",
        "",
        "| # | Step | Result | Actions | Verifier evidence |",
        "|---|------|--------|---------|-------------------|",
    ]
    for i, r in enumerate(result.steps, 1):
        ev = (r.verifier.get("evidence") or r.note or "").replace("|", "/").replace("\n", " ")
        lines.append(f"| {i} | {r.title} | {_ICON.get(r.status, r.status)} | {r.actions_used} | {ev[:220]} |")

    lines += ["", "## Agent's report", "", result.report_markdown.strip(), "", "## Step details", ""]
    for r in result.steps:
        lines += [f"### [{r.id}] {r.title}: {_ICON.get(r.status, r.status)}", ""]
        if r.readouts:
            lines.append("Readouts: " + ", ".join(f"**{k}** {v}" for k, v in r.readouts.items()))
            lines.append("")
        if r.verifier:
            lines += [f"- Verifier: {'verified' if r.verifier.get('verified') else 'NOT verified'}; "
                      f"evidence: {r.verifier.get('evidence', '')}",
                      *( [f"- Issue: {r.verifier['issue']}"] if r.verifier.get("issue") else [] ), ""]
        for q in r.asks:
            lines.append(f"- Asked the supervisor: {q.get('question')}"
                         + (f" (constraint: {q['constraint']})" if q.get("constraint") else "")
                         + f" -> **{'ALLOWED' if q.get('allowed') else 'DENIED'}**"
                         + (f": {q['answer']}" if q.get("answer") else ""))
        if r.asks:
            lines.append("")
        if r.log:
            lines.append("| n | action | result | observation |")
            lines.append("|---|--------|--------|-------------|")
            for x in r.log:
                a = x.action
                desc = a.get("kind", "")
                if "x" in a and "y" in a:
                    desc += f" ({a['x']},{a['y']})"
                if a.get("repeat", 1) > 1:
                    desc += f" x{a['repeat']}"
                if a.get("key"):
                    desc += f" {a['key']}"
                desc += f" {a.get('target', '')}"
                obs = x.observation.replace("|", "/").replace("\n", " ")[:160]
                lines.append(f"| {x.n} | {desc.strip()} | {x.result.replace('|', '/')[:90]} | {obs} |")
            lines.append("")
        if r.final_frame:
            lines += [f"![{r.id} final state]({r.final_frame})", ""]

    path = run_dir / f"report{sfx}.md"
    path.write_text("\n".join(lines))
    return path
