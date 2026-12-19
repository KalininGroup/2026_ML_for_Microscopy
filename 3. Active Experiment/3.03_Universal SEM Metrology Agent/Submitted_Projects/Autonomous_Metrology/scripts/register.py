"""Register YOUR OWN operator key and save it to .env.

Rules: one key per person. Never share keys, never commit .env.

First teammate (creates the team, needs the organisers' invite code):
    uv run python scripts/register.py --team TEAM --operator NAME --invite INVITE_CODE
Everyone else (joins with the team code the first person got):
    uv run python scripts/register.py --team TEAM --operator NAME --team-code TEAM_CODE

Names: letters, digits, - and _, max 32 chars.
"""

import argparse
import re
from pathlib import Path

from semtwin import Client

from microscopy.instrument.client import DEFAULT_URL

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--team", required=True)
ap.add_argument("--operator", required=True, help="your own name, unique in the team")
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--invite", help="organisers' invite code (creates the team)")
g.add_argument("--team-code", help="code from the teammate who created the team")
ap.add_argument("--kind", default="agent", choices=["agent", "human"])
ap.add_argument("--url", default=DEFAULT_URL)
a = ap.parse_args()

env = Path(__file__).resolve().parent.parent / ".env"
text = env.read_text() if env.exists() else ""
if re.search(r"^SEMTWIN_KEY=\S", text, re.MULTILINE):
    raise SystemExit(f"{env} already has SEMTWIN_KEY. Remove it first if you really want a new key.")

key = Client.register(a.url, a.team, a.operator, invite=a.invite, kind=a.kind, team_code=a.team_code)

lines = [ln for ln in text.splitlines() if not ln.startswith(("SEMTWIN_URL=", "SEMTWIN_KEY="))]
lines += [f"SEMTWIN_URL={a.url}", f"SEMTWIN_KEY={key}"]
env.write_text("\n".join(lines) + "\n")
print(f"Saved your key to {env} (shown only once by the server; this file is your copy).")
if key.team_code:
    print(f"\nTEAM CODE: {key.team_code}\nSend this to teammates so they can join (it is shown only once).")
