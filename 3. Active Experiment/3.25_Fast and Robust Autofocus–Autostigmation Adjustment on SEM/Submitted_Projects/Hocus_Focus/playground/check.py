"""Check a running playground: every endpoint, then each method from 3 fixed starts on 3 volumes.

    python serve.py --no-browser      (in one terminal)
    python check.py [http://127.0.0.1:8765]
"""
import json
import sys
import urllib.error
import urllib.request

BASE = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8765").rstrip("/")
VOLS = {"vol_10": [(0, 1, 5), (6, 6, 0), (0, 3, 3)], "vol_16": [(1, 2, 6), (8, 7, 1), (0, 4, 4)], "vol_38": [(1, 2, 6), (8, 7, 1), (0, 4, 4)]}


def get(path):
    try:
        with urllib.request.urlopen(BASE + path, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


DFD = "vol=vol_28&x=4&y=4"
for path, want in (("/", 200), ("/ui/style.css", 200), *((f"/ui/{p}/", 200) for p in ("baseline", "cube", "dfd-explained", "results")), ("/ui/none/", 404), ("/api/methods", 200), ("/api/results", 200),
                   ("/sim/vol_10/-2/8/0.png", 200), ("/sim/vol_10/-3/8/0.png", 400), (f"/api/dfd/pair?{DFD}&z1=4&z2=6", 200), (f"/api/dfd/column?{DFD}", 200), (f"/api/dfd/spectrum?{DFD}&z=6&rz=4&rx=4&ry=4", 200), (f"/api/dfd/trace?{DFD}&z=1", 200),
                   (f"/api/dfd/pair?{DFD}&z1=4&z2=99", 400), ("/api/volumes", 200), ("/api/grid?vol=vol_10", 200), ("/img/vol_10/0/0/0.png", 200),
                   ("/img/vol_10/0/0/9.png", 400), ("/api/grid?vol=none", 400), ("/api/run?vol=vol_10&z=0&x=0&y=0&method=none", 400), ("/none", 404)):
    code, body = get(path)
    assert code == want, (path, code, body[:200])
assert get("/img/vol_10/0/0/0.png")[1][:4] == b"\x89PNG"
print("endpoints ok\n\n| vol | start | method | final offset (Z, Sx, Sy) | images | seconds | held out / note |\n|---|---|---|---|---|---|---|")
methods = {**json.loads(get("/api/volumes")[1])["methods"], **json.loads(get("/api/methods")[1])["methods"]}
for vol, starts in VOLS.items():
    g = json.loads(get(f"/api/grid?vol={vol}")[1])
    for s in starts:
        assert abs(s[0] - g["label"][0]) >= 3
        for m, spec in methods.items():
            code, body = get(f"/api/run?vol={vol}&z={s[0]}&x={s[1]}&y={s[2]}&method={m}")
            if code == 500 and b"needs PyTorch" in body:
                print(f"| {vol} | {s} | {m} | skipped: PyTorch is not installed (optional) | | | |")
                continue
            assert code == 200, body
            r = json.loads(body)
            st = r["steps"]
            assert tuple(st[0]["at"]) == s and [q["n"] for q in st] == list(range(1, r["images"] + 1))
            assert r["outcome"] != "stopped" or st[-1]["at"] == r["final"]
            assert r["cap"] is None or r["images"] <= r["cap"]
            assert r["exact"] == (r["outcome"] == "stopped" and r["final"] == g["label"]) and r["seconds"] < 10
            assert all(get(q["img"])[0] == 200 for q in st)
            assert all(get(f"/sim/{vol}/{'/'.join(map(str, q['at']))}.png")[0] == 200 for q in st if q["inside"])
            print(f"| {vol} | {s} | {m} | {tuple(r['offset'])} {'exact' if r['exact'] else r['outcome'] if r['outcome'] != 'stopped' else 'miss'} | {r['images']} | {r['seconds']} | {r['badge']['text'][:40]} |")
