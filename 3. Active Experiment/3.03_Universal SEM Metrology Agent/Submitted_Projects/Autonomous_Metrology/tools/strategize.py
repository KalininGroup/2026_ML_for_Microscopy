"""Write one measurement strategy per challenge with a Fable orchestrator and Opus workers.

Phases (each saved to disk, so a rerun resumes where it stopped):
  1. plan    - Fable reads the rules, briefs and lessons; writes a shared playbook and one brief per challenge.
  2. draft   - one Opus worker per challenge drafts a strategy from the playbook + its brief.
  3. review  - Fable reviews all 16 drafts together: overview + per-challenge revision notes.
  4. revise  - Opus workers revise the drafts that got notes.

Run (no project deps needed):
  uv run --no-project --with anthropic python tools/strategize.py --env ../path/.env --context lessons/*.md
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

ORCHESTRATOR = "claude-fable-5-2"
WORKER = "claude-opus-5-5"
BETAS = ["server-side-fallback-2026-07-01"]
# $ per 1M tokens: input, output, cache read. Cache write = 1.25 x input.
PRICES = {ORCHESTRATOR: (8.0, 40.0, 0.20), WORKER: (4.0, 20.0, 0.20)}

ROOT = Path(__file__).resolve().parents[1]
CORE_DOCS = ["CLAUDE.md", "docs/COMPETITION.md", "docs/CHALLENGES.md", "docs/challenges.json"]

ROLE = """You are on a team writing the strategy for an autonomous agent that drives a virtual SEM in the
Universal SEM Metrology competition. Each of the 16 challenges is one measurement, scored once, with no restart:
a wrong answer scores 0, the same as no answer, and the score decays with wall time. Every brief also says
"Use one metrology algorithm across all 16 tasks", so per-challenge strategies should be specialisations of one
shared pipeline, not 16 unrelated programs.

The team is starting the code over. The previous attempt's logs are included as lessons: use what they proved
(measured numbers, failure modes, instrument behaviour), and say so when you rely on them. Do not assume any of
its code exists. Prefer methods that can be checked offline before the single live attempt.

Be concrete: instrument settings with numbers, image-processing steps a programmer can implement directly,
pixel counts across the feature, time and write budgets, and explicit gates that decide when the agent is
confident enough to submit. Mark anything you are guessing as a guess."""

WORKER_FORMAT = """Write the strategy as Markdown with exactly these sections:

# <challenge id>: <one-line summary of the quantity>
## 1. What is measured
Exact definition (which edges, which feature, top/bottom/mid-height, units), the expected range and where that
estimate comes from, and the tolerance in metres.
## 2. Instrument plan
Numbered steps for align -> locate -> measure with settings (mag/HFW, pixel size, dwell, frame averaging,
tilt, scan rotation). Time and write budget per step; total must fit in the challenge budget with margin.
## 3. Measurement algorithm
Step by step from raw frames to one number in SI units: edge model, sub-pixel method, how many features or
periods are averaged, calibration and geometry corrections (tilt, scan rotation, pixel size).
## 4. Error budget
Each error source with an estimated size, compared against the tolerance.
## 5. Submit gates and fallbacks
The checks that must pass before submitting, and what to do when each fails (retry, change FOV, or submit the
best estimate anyway, since no answer also scores 0).
## 6. Offline validation
How to test this before the live attempt, and the pass criterion.
## 7. Open questions
What still needs a sandbox experiment to settle.

No preamble before the heading."""

_lock = threading.Lock()
_usage: dict[str, dict[str, int]] = {}


def load_env(path: Path) -> dict[str, str]:
    env = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip().strip("'\"")
    return env


def docs_block(paths: list[Path], label: str) -> str:
    parts = [f'<document source="{p.name}" kind="{label}">\n{p.read_text()}\n</document>' for p in paths]
    return "\n\n".join(parts)


def record(model: str, usage) -> None:
    with _lock:
        u = _usage.setdefault(model, {"in": 0, "out": 0, "cache_read": 0, "cache_write": 0})
        u["in"] += usage.input_tokens or 0
        u["out"] += usage.output_tokens or 0
        u["cache_read"] += usage.cache_read_input_tokens or 0
        u["cache_write"] += usage.cache_creation_input_tokens or 0


def cost_report() -> str:
    lines, total = [], 0.0
    for model, u in _usage.items():
        pin, pout, pcache = PRICES.get(model, PRICES[ORCHESTRATOR])
        c = (u["in"] * pin + u["out"] * pout + u["cache_read"] * pcache + u["cache_write"] * pin * 1.25) / 1e6
        total += c
        lines.append(f"  {model}: {u} -> ${c:.2f}")
    return "\n".join(lines + [f"  total: ${total:.2f}"])


def call(client: anthropic.Anthropic, model: str, system: list[dict], prompt: str, effort: str,
         schema: dict | None = None) -> str:
    output_config: dict = {"effort": effort}
    if schema:
        output_config["format"] = {"type": "json_schema", "schema": schema}
    with client.beta.messages.stream(
        model=model,
        max_tokens=128000,
        betas=BETAS,
        fallbacks="default",
        system=system,
        output_config=output_config,
        messages=[{"role": "user", "content": prompt}],
    ) as stream:
        msg = stream.get_final_message()
    record(msg.model, msg.usage)
    if msg.stop_reason == "refusal":
        raise RuntimeError(f"{model} refused: {msg.stop_details}")
    text = "".join(b.text for b in msg.content if b.type == "text").strip()
    if msg.stop_reason == "max_tokens":
        Path(f"/tmp/strategize_truncated_{model}.txt").write_text(text)
        raise RuntimeError(f"{model} hit max_tokens ({msg.usage.output_tokens} out); partial text saved")
    return text


PLAN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["playbook_md", "briefs"],
    "properties": {
        "playbook_md": {"type": "string"},
        "briefs": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "brief_md"],
                "properties": {"id": {"type": "string"}, "brief_md": {"type": "string"}},
            },
        },
    },
}

REVIEW_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["overview_md", "revisions"],
    "properties": {
        "overview_md": {"type": "string"},
        "revisions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "notes_md"],
                "properties": {"id": {"type": "string"}, "notes_md": {"type": "string"}},
            },
        },
    },
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", type=Path, required=True, help=".env holding ANTHROPIC_API_KEY")
    ap.add_argument("--context", type=Path, nargs="*", default=[], help="lessons-learned docs")
    ap.add_argument("--out", type=Path, default=ROOT / "strategy")
    ap.add_argument("--only", nargs="*", help="limit drafting/revising to these challenge ids")
    ap.add_argument("--stop-after", choices=["plan", "draft", "review", "revise"], default="revise")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    try:
        return run(args)
    finally:
        print(cost_report(), flush=True)


def run(args) -> int:

    env = load_env(args.env)
    if not env.get("ANTHROPIC_API_KEY"):
        sys.exit(f"ANTHROPIC_API_KEY missing from {args.env}")
    headers = {"anthropic-workspace-id": env["ANTHROPIC_WORKSPACE_ID"]} if env.get("ANTHROPIC_WORKSPACE_ID") else None
    client = anthropic.Anthropic(api_key=env["ANTHROPIC_API_KEY"], default_headers=headers, max_retries=5)

    challenges = json.loads((ROOT / "docs/challenges.json").read_text())["challenges"]
    by_id = {c["id"]: c for c in challenges}
    ids = args.only or list(by_id)
    raw = args.out / "_raw"
    (args.out / "challenges").mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)

    # One frozen system prompt shared by every call, cached per model.
    system = [{
        "type": "text",
        "text": ROLE + "\n\n" + docs_block([ROOT / p for p in CORE_DOCS], "rules")
        + "\n\n" + docs_block(args.context, "lessons from the previous attempt"),
        "cache_control": {"type": "ephemeral", "ttl": "1h"},
    }]

    # 1. plan
    plan_path = raw / "plan.json"
    if not plan_path.exists():
        print(f"[plan] {ORCHESTRATOR} writing playbook + 16 briefs ...", flush=True)
        text = call(client, ORCHESTRATOR, system, effort="high", schema=PLAN_SCHEMA, prompt=(
            "You are the orchestrator. Sixteen Opus workers will each write the strategy for one challenge; "
            "they see the same documents you do, plus what you write now.\n\n"
            "1. playbook_md: the shared pipeline every challenge specialises (the 'one metrology algorithm'): "
            "alignment recipe, how to find the target, the common edge/period measurement core, calibration, "
            "confidence gates, and time management across the 600 s budget. Decide the hard choices here so "
            "the workers stay consistent. Include what the lessons proved and what they showed does not work.\n"
            "2. briefs: one per challenge id, in the order of challenges.json. Each brief tells its worker what is "
            "specific and hard about that challenge, the traps seen in the lessons, and which decisions "
            "it must make. Do not write the strategy itself."))
        plan_path.write_text(text)
    plan = json.loads(plan_path.read_text())
    (args.out / "PLAYBOOK.md").write_text(plan["playbook_md"].strip() + "\n")
    briefs = {b["id"]: b["brief_md"] for b in plan["briefs"]}
    missing = set(by_id) - set(briefs)
    if missing:
        print(f"[plan] warning: no brief for {sorted(missing)}", flush=True)
    if args.stop_after == "plan":
        return 0

    def worker_prompt(cid: str) -> str:
        return (f"<playbook>\n{plan['playbook_md']}\n</playbook>\n\n"
                f"<orchestrator_brief id=\"{cid}\">\n{briefs.get(cid, '(none)')}\n</orchestrator_brief>\n\n"
                f"<challenge>\n{json.dumps(by_id[cid], indent=1)}\n</challenge>\n\n"
                f"Write the strategy for {cid}. Follow the playbook unless you can show it fails for this "
                f"challenge; if so, say why in section 3.\n\n{WORKER_FORMAT}")

    def run_pool(fn, items):
        items = list(items)
        if not items:
            return
        fn(items[0])  # first call alone, so the rest read the cached system prompt
        with ThreadPoolExecutor(args.workers) as pool:
            for _ in pool.map(fn, items[1:]):
                pass

    # 2. draft
    def draft(cid: str) -> None:
        path = raw / f"draft_{cid}.md"
        if path.exists():
            return
        print(f"[draft] {cid}", flush=True)
        path.write_text(call(client, WORKER, system, worker_prompt(cid), effort="high") + "\n")
        print(f"[draft] {cid} done", flush=True)

    run_pool(draft, ids)
    for cid in ids:
        (args.out / "challenges" / f"{cid}.md").write_text((raw / f"draft_{cid}.md").read_text())
    if args.stop_after == "draft":
        return 0

    # 3. review (needs all 16 drafts)
    review_path = raw / "review.json"
    if not review_path.exists():
        drafts = [cid for cid in by_id if (raw / f"draft_{cid}.md").exists()]
        if len(drafts) < len(by_id):
            sys.exit(f"[review] only {len(drafts)}/16 drafts exist; run without --only first")
        print(f"[review] {ORCHESTRATOR} reviewing 16 drafts ...", flush=True)
        bundle = "\n\n".join(f'<draft id="{cid}">\n{(raw / f"draft_{cid}.md").read_text()}\n</draft>' for cid in drafts)
        text = call(client, ORCHESTRATOR, system, effort="high", schema=REVIEW_SCHEMA, prompt=(
            f"<playbook>\n{plan['playbook_md']}\n</playbook>\n\n{bundle}\n\n"
            "Review the 16 drafts as the orchestrator. Check each against the rules, the lessons and the "
            "playbook: wrong definitions of the quantity, physics or geometry errors, budgets that do not fit, "
            "missing submit gates, and inconsistencies between challenges that should share code.\n"
            "1. overview_md: the team's strategy overview: the shared pipeline in brief, a table of all 16 "
            "challenges (quantity, method, main risk, expected pass chance), the build order ranked by expected "
            "points per hour of work, and the sandbox experiments to run first.\n"
            "2. revisions: one entry per challenge id. notes_md lists concrete required fixes; leave it empty "
            "when the draft needs none."))
        review_path.write_text(text)
    review = json.loads(review_path.read_text())
    (args.out / "README.md").write_text(review["overview_md"].strip() + "\n")
    notes = {r["id"]: r["notes_md"].strip() for r in review["revisions"]}
    if args.stop_after == "review":
        return 0

    # 4. revise
    def revise(cid: str) -> None:
        path = raw / f"final_{cid}.md"
        if path.exists():
            return
        if not notes.get(cid):
            path.write_text((raw / f"draft_{cid}.md").read_text())
            return
        print(f"[revise] {cid}", flush=True)
        prompt = (worker_prompt(cid) + f"\n\n<your_draft>\n{(raw / f'draft_{cid}.md').read_text()}\n</your_draft>\n\n"
                  f"<orchestrator_review>\n{notes[cid]}\n</orchestrator_review>\n\n"
                  "Rewrite the full strategy with every review point addressed. If you disagree with a point, keep "
                  "your version and justify it in section 7. Same format as before.")
        path.write_text(call(client, WORKER, system, prompt, effort="high") + "\n")
        print(f"[revise] {cid} done", flush=True)

    run_pool(revise, [c for c in ids if notes.get(c)])
    for cid in ids:
        revise(cid)  # copies through the ones without notes
        (args.out / "challenges" / f"{cid}.md").write_text((raw / f"final_{cid}.md").read_text())

    (raw / "cost.txt").write_text(cost_report() + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
