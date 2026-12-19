"""The local server: who may call it, how bad requests are answered, and one measurement over HTTP."""

import http.client
import json
import os
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import pytest

from cdp_browser import free_port
from conftest import WORKBENCH
from workbench import analysis
from workbench import server as server_module
from workbench.server import CLIENT_HEADER, MAX_FRAMES, Server, running

EXAMPLE = WORKBENCH / "examples" / "FluCam CCD -518 +329.tif"
GAAS = dict(name="GaAs", cell=[5.6533] * 3 + [90] * 3, translations=[[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]],
            atoms=[dict(element=e, occupancy=1, frac=[(a + s) % 1 for a in t]) for t in ((0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)) for e, s in (("Ga", 0), ("As", 0.25))])
PLACE = dict(uvw=[1, 1, 0], pole=[291.934, 192.463], rotation=8.281, scale=1, kV=300)


@pytest.fixture(scope="module")
def server():
    s = Server(0)
    yield s
    s.stop()


def call(server, method, path, body=None, headers=None, host=None, origin="page", client=True):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=180)
    sent = {"Host": host or f"127.0.0.1:{server.port}"}
    if origin:
        sent["Origin"] = f"http://127.0.0.1:{server.port}" if origin == "page" else origin
    if client:
        sent[CLIENT_HEADER] = server_module.LOADED if client is True else client  # the page sends the digest it was loaded with
    connection.request(method, path, body=body, headers={**sent, **(headers or {})})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response, data


def send(server, path, data, **kw):
    response, body = call(server, "POST", path, json.dumps(data), {"Content-Type": "application/json"}, **kw)
    return response.status, json.loads(body)


def upload(server, data: bytes, name: str, query="", endpoint="/api/analyse"):
    response, body = call(server, "POST", endpoint + query, data, {"X-File-Name": urllib.parse.quote(name)})
    return response.status, json.loads(body)


@pytest.fixture(scope="module")
def measured(server):
    status, result = upload(server, EXAMPLE.read_bytes(), EXAMPLE.name, "?beta_sign=1&alpha=-5.18&beta=3.29")
    assert status == 200
    return result


def test_page_files_and_headers(server):
    response, body = call(server, "GET", "/", origin=None, client=False)
    assert response.status == 200 and b"Kikuchi Workbench" in body
    policy = response.getheader("Content-Security-Policy")
    assert "default-src 'none'" in policy and "unsafe" not in policy and response.getheader("X-Content-Type-Options") == "nosniff"
    for path in ("/style.css", "/js/app.js", "/examples/GaAs_supplied.cif", "/examples/" + urllib.parse.quote(EXAMPLE.name)):
        assert call(server, "GET", path, origin=None, client=False)[0].status == 200, path
    for path in ("/../workbench/server.py", "/..%2fworkbench%2fserver.py", "/workbench/server.py", "/models/net0.npz", "/README.md", "/nothing"):
        response, body = call(server, "GET", path, origin=None, client=False)
        assert response.status == 404 and json.loads(body)["error"], path
    assert running(server.port)


@pytest.mark.parametrize("kw", [dict(host="evil.example"), dict(host="127.0.0.1.evil.example:80"), dict(origin=None), dict(origin="http://evil.example"), dict(origin="null"), dict(client=False)])
def test_foreign_callers_are_turned_away(server, kw):
    for endpoint in ("preview", "analyse", "crosscheck", "geometry", "theory", "compare", "axes"):
        status, answer = send(server, f"/api/{endpoint}", {}, **kw)
        assert status == 403 and answer["error"]
    if "host" in kw:
        assert call(server, "GET", "/", host=kw["host"], origin=None, client=False)[0].status == 403


@pytest.mark.parametrize("client", ["1", "0123456789abcdef"])
def test_a_page_of_another_version_is_told_to_reload(server, client):
    """A tab left open while the program was replaced still holds the old page: "1" is what every older page sent."""
    for endpoint in ("preview", "analyse", "crosscheck", "geometry", "theory", "compare", "axes"):
        status, answer = send(server, f"/api/{endpoint}", {}, client=client)
        assert status == 409 and "Reload the page" in answer["error"]


def test_measurement_and_comparison_over_http(server, measured):
    assert measured["status"] == "accepted" and measured["report"]["d_alpha"] == pytest.approx(2.487, abs=0.003)
    assert measured["report"]["target_alpha"] == pytest.approx(-5.18 + measured["report"]["d_alpha"])
    stage = dict(beta_sign=-1, alpha=-5.18, beta=-3.29)  # the same physical tilt, with beta counted the other way
    status, flipped = send(server, "/api/geometry", dict(centre=[measured["beam"]["x"], measured["beam"]["y"]], pole=[measured["pole"]["x"], measured["pole"]["y"]],
                                                         pattern_rotation=measured["pattern_rotation"], **stage))
    assert status == 200 and flipped["d_beta"] == pytest.approx(-measured["report"]["d_beta"])
    pole = [measured["pole"]["x"], measured["pole"]["y"]]
    status, result = send(server, "/api/compare", dict(frame=measured["frame"], crystal=GAAS, place={**PLACE, "pole": pole, "rotation": measured["pattern_rotation"]}, **stage))
    assert status == 200 and result["verdict"]["result"] == "match"
    assert result["correction"]["d_alpha"] == pytest.approx(flipped["d_alpha"], abs=1e-9) and result["correction"]["d_beta"] == pytest.approx(flipped["d_beta"], abs=1e-9)
    found = next(z for z in result["zone_axes"] if z["found"])
    assert found["target_beta"] == pytest.approx(-3.29 + flipped["d_beta"], abs=1e-3)
    assert all(p.startswith("data:image/png;base64,") for p in result["pictures"].values())
    report = measured["report"]
    assert result["correction"]["tilt_deg"] == pytest.approx(report["tilt_deg"], abs=1e-9) and report["tilt_deg_if_scale_6pct"] == pytest.approx(1.06 * report["tilt_deg"], rel=2e-3)
    # What the page asks for first: the position fitted with the structure that was sent (an empty list of other parameters).
    status, own = send(server, "/api/compare", dict(frame=measured["frame"], crystal=GAAS, place={**PLACE, "pole": pole, "rotation": measured["pattern_rotation"]}, fit=[], **stage))
    assert status == 200 and own["verdict"]["result"] == "match" and own["moved_px"] < 0.5
    assert own["correction"]["d_alpha"] == pytest.approx(flipped["d_alpha"], abs=0.02) and own["correction"]["d_beta"] == pytest.approx(flipped["d_beta"], abs=0.02)


def test_theory_without_a_measurement(server):
    status, answer = send(server, "/api/theory", dict(crystal=GAAS, place=PLACE, centre=[255.5, 255.5]))
    assert status == 200 and answer["picture"].startswith("data:image/png") and len(answer["widths"]) >= 12


BAD = [
    ("crystal", None, "No crystal structure"), ("crystal", {**GAAS, "cell": 5}, "list of 6"), ("crystal", {**GAAS, "cell": [5, 5, 5, 90, 90]}, "list of 6"),
    ("crystal", {**GAAS, "cell": [5, 5, 500, 90, 90, 90]}, "between"), ("crystal", {**GAAS, "cell": [5, 5, 5, 20, 20, 160]}, "valid cell"),
    ("crystal", {**GAAS, "atoms": []}, "atoms"), ("crystal", {**GAAS, "atoms": [dict(element="Xx", frac=[0, 0, 0], occupancy=1)]}, "valid element"),
    ("crystal", {**GAAS, "atoms": [dict(element="Ga", frac=[0, 0, "a"], occupancy=1)]}, "number"), ("crystal", {**GAAS, "atoms": [dict(element="Ga", frac=[0, 0, 0], occupancy=2)]}, "Occupancy"),
    ("crystal", {**GAAS, "translations": "x"}, "centring"), ("place", {**PLACE, "uvw": [0, 0, 0]}, "zone axis"), ("place", {**PLACE, "uvw": [1.5, 0, 0]}, "zone axis"),
    ("place", {**PLACE, "scale": 3}, "Scale"), ("place", {**PLACE, "kV": float("nan")}, "Voltage"), ("place", {**PLACE, "pole": [1]}, "list of 2"), ("place", None, "placement"),
    ("fit", ["e1"], "Only the rotation"), ("fit", "rotation", "Only the rotation"), ("beta_sign", 3, "beta_sign"), ("alpha", 1, "both"), ("frame", "unknown", "no longer in memory"),
]


@pytest.mark.parametrize("key, value, message", BAD, ids=[f"{k}-{i}" for i, (k, _, _) in enumerate(BAD)])
def test_bad_requests_get_a_reason(server, measured, key, value, message):
    status, answer = send(server, "/api/compare", {**dict(frame=measured["frame"], crystal=GAAS, place=PLACE), key: value})
    assert status == 400 and message in answer["error"], answer


@pytest.mark.parametrize("endpoint", ["crosscheck", "geometry", "theory", "compare", "axes"])
@pytest.mark.parametrize("body", ["not json", "[]", "{}", '"x"', ""])
def test_malformed_bodies_are_bad_requests(server, endpoint, body):
    response, data = call(server, "POST", f"/api/{endpoint}", body, {"Content-Type": "application/json"})
    assert response.status == 400 and json.loads(data)["error"], data


def test_bad_uploads_and_hidden_internal_errors(server, monkeypatch):
    assert upload(server, b"hello", "notes.txt") == (400, {"error": "Unsupported file type. Use a FluCam .emi file (best), its .tif export, or a .png/.jpg of the frame."})
    assert upload(server, EXAMPLE.read_bytes(), EXAMPLE.name, "?alpha=x&beta=1")[0] == 400

    def broken(*args):
        raise RuntimeError("secret detail")
    monkeypatch.setattr(analysis, "detect", broken)
    status, answer = upload(server, EXAMPLE.read_bytes(), EXAMPLE.name)
    assert status == 500 and answer["error"].startswith("The analysis failed") and "secret" not in str(answer)


def test_preview_shows_the_picture_only(server):
    status, answer = upload(server, EXAMPLE.read_bytes(), EXAMPLE.name, endpoint="/api/preview")
    assert status == 200 and set(answer) == {"file", "input", "preview"}


def test_only_the_last_frames_are_kept(server, measured, monkeypatch):
    monkeypatch.setattr(analysis, "analyse", lambda *args: dict(status="refused"))  # quick
    for _ in range(MAX_FRAMES):
        assert upload(server, EXAMPLE.read_bytes(), EXAMPLE.name)[0] == 200
    assert len(server.state["frames"]) == MAX_FRAMES
    status, answer = send(server, "/api/crosscheck", dict(frame=measured["frame"]))
    assert status == 400 and "no longer in memory" in answer["error"]


def test_start_as_a_program():
    """python -m workbench, as the .bat file does it; a second start finds the first one instead of opening another."""
    port = free_port()
    command = [sys.executable, "-B", "-m", "workbench", "--port", str(port)]
    first = subprocess.Popen(command, cwd=WORKBENCH, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(100):
            if running(port):
                break
            time.sleep(0.2)
        second = subprocess.run(command, cwd=WORKBENCH, capture_output=True, text=True, timeout=60)
        assert second.returncode == 0 and f"already running: http://127.0.0.1:{port}/" in second.stdout
    finally:
        first.terminate()
        output = first.communicate(timeout=20)[0]
    assert f"Kikuchi Workbench: http://127.0.0.1:{port}/" in output and "Traceback" not in output


def test_a_copy_with_other_program_files_is_not_reopened(server, monkeypatch, capsys):
    """A copy that was started before the files changed would show the new page with numbers from the old code."""
    opened = []
    monkeypatch.setattr(server_module.webbrowser, "open", opened.append)
    assert running(server.port)["files"] == server_module.fingerprint() == server_module.LOADED
    server_module.main(["--port", str(server.port), "--open"])  # the same files: its page is opened again
    assert opened == [server.url] and "already running" in capsys.readouterr().out
    monkeypatch.setattr(server_module, "fingerprint", lambda: "changed since then")
    with pytest.raises(SystemExit) as stopped:
        server_module.main(["--port", str(server.port), "--open"])
    said = capsys.readouterr().out
    assert stopped.value.code == 1 and opened == [server.url] and "program files differ" in said and "Close its window" in said and server.url in said


def stand_in_browser(folder: Path):
    """A program that takes the place of the browser and writes down the address it is given: environment(file) for a start."""
    script = folder / "browser.py"
    script.write_text("import pathlib, sys\npathlib.Path(sys.argv[1]).write_text(sys.argv[2])\n")
    return lambda seen: {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "BROWSER": f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}" "{seen.as_posix()}" %s'}


def test_open_hands_the_address_to_the_browser(tmp_path):
    """--open, as the .bat file passes it. A stand-in takes the place of the browser, so no window opens here.
    A second start opens the page of the first one."""
    port, environment = free_port(), stand_in_browser(tmp_path)
    command = [sys.executable, "-B", "-m", "workbench", "--port", str(port), "--open"]

    first = subprocess.Popen(command, cwd=WORKBENCH, env=environment(tmp_path / "first.txt"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(150):
            if (tmp_path / "first.txt").exists() and (tmp_path / "first.txt").read_text() and running(port):
                break
            time.sleep(0.2)
        assert (tmp_path / "first.txt").read_text() == f"http://127.0.0.1:{port}/"
        second = subprocess.run(command, cwd=WORKBENCH, env=environment(tmp_path / "second.txt"), capture_output=True, text=True, timeout=60)
        assert second.returncode == 0 and (tmp_path / "second.txt").read_text() == f"http://127.0.0.1:{port}/"
    finally:
        first.terminate()
        first.communicate(timeout=20)


@pytest.mark.skipif(sys.platform != "win32", reason="the .bat file is for Windows")
def test_the_bat_file_starts_the_program(tmp_path):
    """Start Kikuchi Workbench.bat as a double-click runs it, from another folder: it finds a Python with the packages,
    starts the server and hands the page to the browser (a stand-in here)."""
    port, seen = free_port(), tmp_path / "seen.txt"
    bat = subprocess.Popen(["cmd", "/c", str(WORKBENCH / "Start Kikuchi Workbench.bat"), "--port", str(port)], cwd=tmp_path, env=stand_in_browser(tmp_path)(seen),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(300):
            if bat.poll() is not None or (seen.exists() and seen.read_text() and running(port)):
                break
            time.sleep(0.2)
        started = bat.poll() is None and seen.exists() and seen.read_text() == f"http://127.0.0.1:{port}/" and (running(port) or {}).get("unchanged")
    finally:
        subprocess.run(["taskkill", "/PID", str(bat.pid), "/T", "/F"], capture_output=True)  # this cmd and the program that it started, nothing else
        output = bat.communicate(timeout=20)[0]
    if "No Python with the needed packages was found" in output:
        pytest.skip("the .bat file found no Python with the packages on this PC")
    assert started and f"Kikuchi Workbench: http://127.0.0.1:{port}/" in output and "Traceback" not in output, output
    assert not running(port)
