"""scripts/fetch_weights.py against a local HTTP server with small fake files: download of one fold, skip
when in place, resume after a broken connection (in the same run and in the next run), a server that
ignores ranges, a wrong .part file, a GitHub-style redirect, a missing release or file (404, with the
GitHub API answer), a wrong file in the release, and a different file already at a target."""

import hashlib
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import fetch_weights as F  # noqa: E402

TAG = "v9-test"
REPO = "someone/somerepo"


def blob(n: int, seed: int) -> bytes:
    out, x = bytearray(), seed
    while len(out) < n:
        x = (1103515245 * x + 12345) % 2**31
        out += x.to_bytes(4, "little")
    return bytes(out[:n])


FILES = {  # name -> bytes; sizes cross the 1 MiB read size
    "outer_A_seed0.pt": blob(1_500_000, 1),
    "outer_A_seed1.pt": blob(300_000, 2),
    "outer_B_seed0.pt": blob(2_300_000, 3),
}


class Handler(BaseHTTPRequestHandler):
    """/<repo>/releases/download/<tag>/<name> redirects to /assets/<name> (as GitHub does); /assets/<name>
    serves FILES with byte ranges unless server.ignore_range; server.cut_after cuts the next body
    after that many bytes; /repos/<repo>/releases/tags/<tag> answers like the GitHub API."""

    def log_message(self, *args):
        pass

    def do_GET(self):
        srv = self.server
        srv.log.append((self.path, self.headers.get("Range")))
        prefix = f"/{REPO}/releases/download/{TAG}/"
        if self.path.startswith(prefix) and srv.redirect:
            self.send_response(302)
            self.send_header("Location", "/assets/" + self.path[len(prefix):])
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.path == f"/repos/{REPO}/releases/tags/{TAG}":
            if srv.release_assets is None:
                return self._plain(404, b'{"message": "Not Found"}')
            return self._plain(200, json.dumps({"assets": [{"name": n} for n in srv.release_assets]}).encode())
        name = self.path.rsplit("/", 1)[-1]
        if not (self.path.startswith("/assets/") or self.path.startswith(prefix)) or name not in srv.files:
            return self._plain(404, b"Not Found")
        data = srv.files[name]
        start, status = 0, 200
        rng = self.headers.get("Range")
        if rng and not srv.ignore_range:
            start = int(rng.removeprefix("bytes=").split("-")[0])
            if start >= len(data):
                return self._plain(416, b"")
            status = 206
        body = data[start:]
        self.send_response(status)
        self.send_header("Content-Length", str(len(body)))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        self.end_headers()
        if srv.cut_after is not None:
            cut, srv.cut_after = srv.cut_after, None
            self.wfile.write(body[:cut])
            self.wfile.flush()
            self.close_connection = True
            return
        self.wfile.write(body)
        srv.served += len(body)

    def _plain(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    srv.files, srv.log, srv.served = dict(FILES), [], 0
    srv.redirect, srv.ignore_range, srv.cut_after, srv.release_assets = True, False, None, None
    srv.url = f"http://127.0.0.1:{srv.server_address[1]}"
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


@pytest.fixture
def setup(tmp_path, server, monkeypatch):
    monkeypatch.setattr(F, "RETRY_PAUSE_S", 0)
    monkeypatch.setattr(F, "GITHUB", server.url)
    monkeypatch.setattr(F, "GITHUB_API", server.url)
    files = [{"name": n, "fold": n.rsplit("_seed", 1)[0], "seed": int(n[-4]), "size": len(b),
              "sha256": hashlib.sha256(b).hexdigest(), "target": f"runs/{n.rsplit('_seed', 1)[0]}/seed{n[-4]}/final.pt"}
             for n, b in FILES.items()]
    manifest = tmp_path / "weights_manifest.json"
    manifest.write_text(json.dumps({"repository": REPO, "tag": TAG, "files": files}), encoding="utf-8")
    runs = tmp_path / "runs"
    lines = []

    def fetch(*args):
        lines.clear()
        code = F.run(["--manifest", str(manifest), "--runs", str(runs), *args],
                     say=lambda text="", end="\n": lines.append(text))
        return code, " ".join(lines)

    def target(name):
        fold, seed = name.rsplit("_seed", 1)
        return runs / fold / f"seed{seed[0]}" / "final.pt"

    return fetch, target, server


def gets(server):
    return [p for p, _ in server.log if "/assets/" in p or "/releases/download/" in p]


def test_one_fold_then_skip(setup):
    fetch, target, srv = setup
    code, out = fetch("--fold", "outer_A")
    assert code == 0, out
    for name in ("outer_A_seed0.pt", "outer_A_seed1.pt"):
        assert target(name).read_bytes() == FILES[name]
        assert not target(name).with_name("final.pt.part").exists()
    assert not target("outer_B_seed0.pt").exists()
    srv.log.clear()
    code, out = fetch("--fold", "outer_A")
    assert code == 0 and "in place, SHA-256 checked" in out
    assert gets(srv) == []  # nothing downloaded again


def test_check_downloads_nothing(setup):
    fetch, target, srv = setup
    code, out = fetch("--check")
    assert code == 1 and "3 of 3 models not in place" in out
    assert gets(srv) == [] and not target("outer_A_seed0.pt").exists()
    assert fetch()[0] == 0
    assert fetch("--check")[0] == 0


def test_broken_connection_resumed_in_the_same_run(setup):
    fetch, target, srv = setup
    srv.cut_after = 400_000
    code, out = fetch("--fold", "outer_B")
    assert code == 0, out
    assert target("outer_B_seed0.pt").read_bytes() == FILES["outer_B_seed0.pt"]
    assert any(r == "bytes=400000-" for _, r in srv.log), srv.log
    assert "resuming at" in out


def test_part_file_resumed_in_the_next_run(setup):
    fetch, target, srv = setup
    t = target("outer_A_seed0.pt")
    t.parent.mkdir(parents=True)
    t.with_name("final.pt.part").write_bytes(FILES["outer_A_seed0.pt"][:1_000_000])
    code, out = fetch("--fold", "outer_A")
    assert code == 0, out
    assert t.read_bytes() == FILES["outer_A_seed0.pt"]
    assert ("/assets/outer_A_seed0.pt", "bytes=1000000-") in srv.log
    assert srv.served == 500_000 + len(FILES["outer_A_seed1.pt"])  # only the rest was sent


def test_server_without_ranges_starts_again(setup):
    fetch, target, srv = setup
    srv.ignore_range = True
    t = target("outer_A_seed0.pt")
    t.parent.mkdir(parents=True)
    t.with_name("final.pt.part").write_bytes(FILES["outer_A_seed0.pt"][:700_000])
    code, out = fetch("--fold", "outer_A")
    assert code == 0, out
    assert t.read_bytes() == FILES["outer_A_seed0.pt"]
    assert "does not resume" in out


def test_wrong_part_file_deleted_and_fetched_again(setup):
    fetch, target, srv = setup
    t = target("outer_A_seed0.pt")
    t.parent.mkdir(parents=True)
    t.with_name("final.pt.part").write_bytes(b"x" * 600_000)
    code, out = fetch("--fold", "outer_A")
    assert code == 0, out
    assert t.read_bytes() == FILES["outer_A_seed0.pt"]
    assert "did not check out" in out


def test_part_longer_than_the_file_is_dropped(setup):
    fetch, target, srv = setup
    t = target("outer_A_seed1.pt")
    t.parent.mkdir(parents=True)
    t.with_name("final.pt.part").write_bytes(b"y" * (len(FILES["outer_A_seed1.pt"]) + 10))
    assert fetch("--fold", "outer_A")[0] == 0
    assert t.read_bytes() == FILES["outer_A_seed1.pt"]


def test_no_redirect_works_too(setup):
    fetch, target, srv = setup
    srv.redirect = False
    assert fetch("--fold", "outer_A")[0] == 0


def test_release_not_published(setup, tmp_path):
    fetch, target, srv = setup
    srv.files = {}
    srv.release_assets = None  # the API has no release with this tag
    code, out = fetch()
    assert code == 1
    assert f"no release with the tag {TAG}" in out and "Nothing was changed" in out
    assert not (tmp_path / "runs").exists() or not any((tmp_path / "runs").rglob("*.pt*"))


def test_file_missing_from_the_release(setup):
    fetch, target, srv = setup
    del srv.files["outer_A_seed1.pt"]
    srv.release_assets = ["outer_A_seed0.pt", "outer_B_seed0.pt"]
    code, out = fetch("--fold", "outer_A")
    assert code == 1
    assert "has no file named outer_A_seed1.pt" in out and "1 model(s) fetched before it are in place" in out
    assert target("outer_A_seed0.pt").read_bytes() == FILES["outer_A_seed0.pt"]


def test_custom_base_url_404(setup):
    fetch, target, srv = setup
    code, out = fetch("--base-url", srv.url + "/nowhere", "--fold", "outer_A")
    assert code == 1 and "was not found (HTTP 404)" in out and "Nothing was changed" in out


def test_file_of_another_size_is_refused_at_once(setup):
    fetch, target, srv = setup
    srv.files["outer_A_seed1.pt"] = FILES["outer_A_seed1.pt"] + b"extra"
    code, out = fetch("--fold", "outer_A")
    assert code == 1 and "offers 300005 bytes" in out
    assert sum(p.endswith("outer_A_seed1.pt") for p in gets(srv)) == 2  # the redirect and one GET: no retry
    t = target("outer_A_seed1.pt")
    assert not t.exists() and not t.with_name("final.pt.part").exists()


def test_wrong_file_in_release_is_not_put_in_place(setup):
    fetch, target, srv = setup
    data = bytearray(FILES["outer_A_seed1.pt"])
    data[1234] ^= 0xFF
    srv.files["outer_A_seed1.pt"] = bytes(data)
    code, out = fetch("--fold", "outer_A")
    assert code == 1 and "another SHA-256" in out
    t = target("outer_A_seed1.pt")
    assert not t.exists() and not t.with_name("final.pt.part").exists()


def test_different_file_at_target_left_alone_unless_forced(setup):
    fetch, target, srv = setup
    t = target("outer_A_seed1.pt")
    t.parent.mkdir(parents=True)
    t.write_bytes(b"my own training")
    code, out = fetch("--fold", "outer_A")
    assert code == 1 and "left alone" in out
    assert t.read_bytes() == b"my own training"
    assert target("outer_A_seed0.pt").read_bytes() == FILES["outer_A_seed0.pt"]
    code, out = fetch("--fold", "outer_A", "--force")
    assert code == 0, out
    assert t.read_bytes() == FILES["outer_A_seed1.pt"]


def test_unknown_fold(setup):
    fetch, target, srv = setup
    with pytest.raises(SystemExit, match="not in the manifest"):
        fetch("--fold", "outer_C")


def test_repository_manifest_matches_its_release_names():
    doc = json.loads((ROOT / "weights_manifest.json").read_text(encoding="utf-8"))
    names = [e["name"] for e in doc["files"]]
    assert len(names) == 9 == len(set(names))
    for e in doc["files"]:
        assert e["name"] == f"{e['fold']}_seed{e['seed']}.pt"
        assert e["target"] == f"runs/{e['fold']}/seed{e['seed']}/final.pt"
        assert len(e["sha256"]) == 64 and e["size"] > 0
