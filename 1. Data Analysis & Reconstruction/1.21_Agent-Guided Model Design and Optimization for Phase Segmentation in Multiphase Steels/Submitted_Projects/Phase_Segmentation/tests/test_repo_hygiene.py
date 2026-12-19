"""The committed or staged Colab notebook must hold no outputs, no worker token and no tunnel address."""

import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = "notebooks/mh3_colab.ipynb"

# A token name, then "=" or ":", then something shaped like a real token: 16 or more URL-safe
# characters (secrets.token_urlsafe(16) gives 22), optionally after a quote, also in JSON-escaped
# text. So the notebook's own print('MH3_REMOTE_TOKEN=' + TOKEN) and placeholders such as
# <secret>, $TOKEN or YOUR_TOKEN stay clean. The plan says MH3_WORKER_TOKEN; the code uses
# MH3_REMOTE_TOKEN (src/mh3/remote.py), so both names are checked.
TOKEN_VALUE = re.compile(r"""MH3_(?:WORKER|REMOTE)_TOKEN['"\]\\]*\s*[=:]\s*\\?['"]?[A-Za-z0-9_-]{16,}""")
# A leaked tunnel address always has a subdomain; a prose mention of the service does not.
TUNNEL_URL = re.compile(r"[a-z0-9-]+\.trycloudflare\.com")


def notebook_problems(text: str) -> list[str]:
    problems = []
    for i, cell in enumerate(json.loads(text)["cells"]):
        if cell["cell_type"] != "code":
            continue
        if cell.get("outputs"):
            problems.append(f"cell {i} has outputs")
        if cell.get("execution_count") is not None:
            problems.append(f"cell {i} has an execution count")
    for m in TOKEN_VALUE.finditer(text):
        problems.append(f"token value at character {m.start()}")  # never echo the value
    if TUNNEL_URL.search(text):
        problems.append("trycloudflare.com address")
    return problems


def test_notebook_has_no_outputs():
    # HEAD is the committed version; ":path" is the staged one, so pytest between git add and
    # git commit catches a dirty notebook before it enters history.
    for source in (f"HEAD:{NOTEBOOK}", f":{NOTEBOOK}"):
        text = subprocess.run(["git", "show", source], cwd=REPO, capture_output=True,
                              encoding="utf-8", check=True).stdout
        assert notebook_problems(text) == [], source


FAKE = "fake" + "0" * 18  # token-shaped, 22 characters, built at runtime
NAME = "MH3_REMOTE_TOKEN"
CAUGHT = [f"{NAME}={FAKE}", f"{NAME} = {FAKE}", f'{NAME}="{FAKE}"', f"export {NAME}='{FAKE}'",
          f"os.environ['{NAME}'] = '{FAKE}'", f'os.environ["{NAME}"] = "{FAKE}"',
          f"MH3_WORKER_TOKEN={FAKE}"]
CLEAN = [f"`{NAME}=`", f"{NAME}=...", f"print('{NAME}=%s' % TOKEN)", f"{NAME}=YOUR_TOKEN",
         f"print('{NAME}=' + TOKEN)", f"{NAME}=<secret>", f"{NAME}=$TOKEN",
         "the tunnel uses trycloudflare.com"]


def markdown(src: str) -> str:
    return json.dumps({"cells": [{"cell_type": "markdown", "source": src}]})


def test_guard_catches_a_dirty_notebook():
    cell = {"cell_type": "code", "execution_count": 3, "metadata": {}, "outputs": [
        {"name": "stdout", "output_type": "stream",
         "text": [f"MH3_WORKER_TOKEN={FAKE}\n", "https://a-b.trycloudflare.com\n"]}],
        "source": "print(1)"}
    problems = notebook_problems(json.dumps({"cells": [cell]}))
    assert len(problems) == 4, problems
    for i, src in enumerate(CAUGHT):
        assert notebook_problems(markdown(src)), f"CAUGHT[{i}] not flagged"
    for src in CLEAN:
        assert notebook_problems(markdown(src)) == [], src
