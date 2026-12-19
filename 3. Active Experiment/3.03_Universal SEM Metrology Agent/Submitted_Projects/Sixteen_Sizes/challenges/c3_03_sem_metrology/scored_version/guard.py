"""Nothing that counts can be started unless scored_run.py has allowed this one task after the person typed its name."""
import re

import httpx

ALLOWED = set()


class Scored(PermissionError):
    pass


def check(method, url):
    m = re.search(r"/v1/challenges/([^/?]+)/(start|restart)", str(url))
    if m and method.upper() != "GET" and not m[1].startswith("try-hunt-") and not (m[2] == "start" and m[1] in ALLOWED):
        raise Scored(f"refused before sending: {m[1]}/{m[2]} counts, and nobody confirmed it")


_send = httpx.Client.send


def send(self, request, **k):
    check(request.method, request.url)
    return _send(self, request, **k)


httpx.Client.send = send
