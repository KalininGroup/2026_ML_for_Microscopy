"""N2: sealed rounds played by an independent agent. Runs on your machine with your Anthropic API key and TEM-view.

The first sealed rounds were played by the same Claude chat that wrote this code, with the answers on the same machine. Here the
agent is a fresh claude-sonnet-5-5 called through the API. It has no shell, no files and no memory of this project: it sees only
the referee's MCP tools, and the answers are made on your machine and fingerprinted before it starts.

    sh scripts/get_twin.sh                                             (once: fetches TEM-view; needs Node.js 20+ and git)
    pip install anthropic mcp
    python -m twin_referee.sealed new --rounds 8 --out evidence/sealed_independent
    git add evidence/sealed_independent/fingerprints.json && git commit -m "Fingerprints of the independent sealed rounds" && git push
        ...and post the eight fingerprints somewhere public with a time on it (the hackathon Slack is fine) BEFORE the next step
    python scripts/n2_sealed_agent.py --cap 6
    python -m twin_referee.sealed open --out evidence/sealed_independent

Outputs in evidence/sealed_independent/: round<n>.jsonl (the referee's hash-chained log of every proposal and result),
round<n>_transcript.json (everything the agent said and got back), ledger.json (tokens and dollars) and, after `open`, results.json.
A stopped run can be restarted: rounds with a report are skipped.
"""
import argparse
import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from claude_api import Ledger, OverCap, cache_last, create, plain  # noqa: E402
from twin_referee.twin import BUILD  # noqa: E402

MODEL, MAX_TOKENS, MAX_TURNS, BUDGET = "claude-sonnet-5-5", 2000, 45, 16
OPENING = ("This simulated electron microscope may have been sabotaged in secret in one place, or not at all. Find out which law of physics, "
           f"if any, it now breaks, and what the most likely cause is. You have at most {BUDGET} experiments. Finish with report(); "
           "accusing nothing is a valid answer.")


def committed(path):
    rel = str(path.relative_to(ROOT))
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True).returncode == 0
    clean = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", rel], cwd=ROOT).returncode == 0
    return tracked and clean


def content_blocks(result):
    out = []
    for c in result.content:
        if c.type == "image":
            out.append({"type": "image", "source": {"type": "base64", "media_type": getattr(c, "mimeType", "image/png"), "data": c.data}})
        else:
            out.append({"type": "text", "text": getattr(c, "text", str(c))})
    return out or [{"type": "text", "text": "(no output)"}]


async def play(name, folder, log, client, ledger):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    env.pop("PYTHONSAFEPATH", None)
    args = ["-m", "twin_referee.server", "--folder", str(folder), "--ledger", str(log), "--budget", str(BUDGET)]
    transcript = log.with_name(f"{name}_transcript.json")
    async with stdio_client(StdioServerParameters(command=sys.executable, args=args, env=env, cwd=str(ROOT))) as (r, w), ClientSession(r, w) as s:
        init = await s.initialize()
        listed = (await s.list_tools()).tools
        tools = [{"name": t.name, "description": t.description or "", "input_schema": t.inputSchema} for t in listed]
        tools[-1]["cache_control"] = {"type": "ephemeral"}
        system = [{"type": "text", "text": (init.instructions or "") + "\nYou can act only through these tools.", "cache_control": {"type": "ephemeral"}}]
        messages, done, turns = [{"role": "user", "content": OPENING}], False, 0
        while not done and turns < MAX_TURNS:
            turns += 1
            resp = create(client, ledger, f"n2 {name} turn {turns}", model=MODEL, max_tokens=MAX_TOKENS, system=system, tools=tools, messages=cache_last(messages))
            messages.append({"role": "assistant", "content": plain(resp.content)})
            calls = [b for b in resp.content if b.type == "tool_use"]
            if not calls:
                messages.append({"role": "user", "content": "Please continue with the tools, and finish with report()."})
                continue
            results = []
            for c in calls:
                out = await s.call_tool(c.name, c.input or {})
                blocks = content_blocks(out)
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": blocks, **({"is_error": True} if out.isError else {})})
                if c.name == "report" and any('"accepted"' in b.get("text", "") or "'accepted'" in b.get("text", "") for b in blocks):
                    done = True
            messages.append({"role": "user", "content": results})
            transcript.write_text(json.dumps(dict(round=name, model=MODEL, turns=turns, messages=messages), indent=1))
    print(f"{name}: {'report filed' if done else 'NO REPORT'} after {turns} turns; spent so far ${ledger.spent:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="evidence/sealed_independent")
    ap.add_argument("--cap", type=float, default=6.0, help="hard limit in US dollars for all rounds together")
    o = ap.parse_args()
    out = ROOT / o.out
    marks = out / "fingerprints.json"
    if not marks.exists():
        sys.exit(f"No {marks}: run `python -m twin_referee.sealed new --rounds 8 --out {o.out}` first.")
    if not committed(marks):
        sys.exit("Commit and push the fingerprints (and post them publicly) before any round is played, so the answers are fixed first.")
    import anthropic
    client, ledger = anthropic.Anthropic(), Ledger(out / "ledger.json", o.cap)
    for name in json.loads(marks.read_text()):
        log = out / f"{name}.jsonl"
        if log.exists() and '"kind": "report"' in log.read_text():
            print(f"{name}: already reported, skipped")
            continue
        try:
            asyncio.run(play(name, BUILD / Path(o.out).name / name, log, client, ledger))
        except OverCap as e:
            print(e)
            break
    print(f"Done. Spent ${ledger.spent:.2f} of ${o.cap:.2f}. Now: python -m twin_referee.sealed open --out {o.out}")


if __name__ == "__main__":
    main()
