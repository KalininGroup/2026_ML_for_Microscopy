"""Log the server's public capacity figures (GET /v1/status) every 30 s to runs/status.jsonl.

Used to see whether stalled calls (a single call held 15 to 65 s, counted by the server's clock) go with a busy
server, and so whether a scoring run should wait for a quiet one.   python scripts/status_log.py [hours]
"""
import json, sys, time
import httpx

URL = "https://virtual-sem-hackathon.bracara-photonics.com/v1/status"
end = time.time() + 3600 * float(sys.argv[1] if len(sys.argv) > 1 else 10)
with httpx.Client(trust_env=False, timeout=20) as c:
    while time.time() < end:
        t0 = time.time()
        try:
            r = c.get(URL)
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "lat": round(time.time() - t0, 3), **(r.json().get("capacity") or {})}
        except Exception as e:
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "error": type(e).__name__}
        with open("runs/status.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        time.sleep(max(0.0, 30 - (time.time() - t0)))
