"""Talk to the referee's MCP server from the command line, over the real protocol. Several calls can share one session.

    python scripts/agent_call.py --ledger my.jsonl '["laws"]' '["propose", {"law_id": "heating", "settings": {...}, "reason": "..."}]' '["run", {"proposal": 1}]'

An AI agent normally connects to the server directly (see README); this script is for agents that only have a shell, and for testing.
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def talk(o):
    args = ["-m", "twin_referee.server", "--ledger", o.ledger]
    args += ["--folder", o.folder] if o.folder else ["--twin", o.twin]
    args += ["--budget", str(o.budget)] if o.budget else []
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]))
    env.pop("PYTHONSAFEPATH", None)
    async with stdio_client(StdioServerParameters(command=sys.executable, args=args, env=env)) as (r, w), ClientSession(r, w) as s:
        await s.initialize()
        for text in o.calls:
            name, *rest = json.loads(text)
            out = await s.call_tool(name, rest[0] if rest else {})
            for c in out.content:
                if c.type == "image":
                    import base64
                    Path(o.picture).write_bytes(base64.b64decode(c.data))
                    print(f"[{name}] picture saved to {o.picture}")
                else:
                    print(f"[{name}] {c.text}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--twin", default="original")
    ap.add_argument("--folder")
    ap.add_argument("--budget", type=int)
    ap.add_argument("--picture", default="look.png")
    ap.add_argument("calls", nargs="+")
    asyncio.run(talk(ap.parse_args()))
