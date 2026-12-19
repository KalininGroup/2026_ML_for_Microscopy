"""Offline test: without the typed confirmation nothing that counts is sent. A fake transport stands for the server."""
import subprocess
import sys

import guard
import httpx

hit = []
guard._send = lambda self, r, **k: hit.append((r.method, r.url.path)) or httpx.Response(200, json={}, request=r)
c = httpx.Client(base_url="http://127.0.0.1:9")


def sent(u):
    try:
        c.request("POST", "/v1/challenges/" + u)
        return True
    except guard.Scored:
        return False


def rig_sent(u):
    try:
        guard.check("POST", "/v1/challenges/" + u)
        return True
    except guard.Scored:
        return False


for u, ok in (("hunt-pad-crack/start", 0), ("um-asic-pad/start", 0), ("um-asic-pad/restart", 0), ("try-hunt-pad-crack/start", 1), ("try-hunt-pad-crack/restart", 1)):
    assert sent(u) == rig_sent(u) == bool(ok), u
guard.ALLOWED.add("um-asic-pad")
assert sent("um-asic-pad/start") and not sent("um-asic-pad/restart") and not sent("um-asic-m1-width/start")
src = open("scored_run.py").read()
assert src.count("ALLOWED.add") == 1 and src.index('input(f"Type') < src.index("ALLOWED.add")
p = subprocess.run([sys.executable, "scored_run.py", "um-asic-pad", "--use-my"], capture_output=True, text=True)
assert p.returncode == 2                                # the option must be written in full
print("all guard tests passed")
