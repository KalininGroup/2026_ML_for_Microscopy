import base64
import csv
import json
import re
import threading
import unittest
from urllib.request import build_opener, ProxyHandler
from urllib.error import HTTPError
from run import ThreadingHTTPServer, Viewer, ROOT


class Delivery(unittest.TestCase):
    def test_viewer_data(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        data = json.loads(re.search(r'id="data">(.*?)</script>', html)[1])
        self.assertEqual(
            data["profile"], json.loads((ROOT / "mystery-A.profile.json").read_text())
        )
        self.assertEqual(
            data["diagnostics"],
            json.loads((ROOT / "validation/diagnostics.json").read_text()),
        )
        self.assertEqual(len(data["frames"]), 7)
        for frame in data["frames"]:
            for key in ("observed", "fitted", "residual"):
                self.assertEqual(
                    len(base64.b64decode(frame[key], validate=True)), frame["size"] ** 2
                )
            self.assertTrue(0.9 < frame["rms"] < 1.1)

    def test_equivalent_pairs(self):
        data = json.loads((ROOT / "validation/diagnostics.json").read_text())
        profile = json.loads((ROOT / "mystery-A.profile.json").read_text())

        def scale(p):
            return (
                p["Cc"]
                * (
                    (p["dE"] / (2.355 * 200000)) ** 2
                    + profile["dVV"] ** 2
                    + 4 * profile["dII"] ** 2
                )
                ** 0.5
            )

        for pair in data["curve"]:
            self.assertAlmostEqual(scale(pair), scale(profile), places=14)
        self.assertEqual(data["endpoint_max_delta"], [0.0, 0.0])

    def test_local_server(self):
        urlopen = build_opener(ProxyHandler({})).open
        with ThreadingHTTPServer(("127.0.0.1", 0), Viewer) as server:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/"
                with urlopen(url, timeout=5) as response:
                    self.assertEqual(
                        response.read(), (ROOT / "index.html").read_bytes()
                    )
                with self.assertRaises(HTTPError) as error:
                    urlopen(url + "run.py", timeout=5)
                self.assertEqual(error.exception.code, 404)
            finally:
                server.shutdown()
                thread.join()

    def test_validation(self):
        for name, n, expected in [("paired", 32, 85.58), ("holdout", 16, 85.32)]:
            with (ROOT / f"validation/{name}.csv").open() as stream:
                rows = [r for r in csv.DictReader(stream) if r["method"] == "joint"]
            self.assertEqual(len(rows), n)
            self.assertEqual(len({r["case"] for r in rows}), n)
            self.assertEqual(
                round(sum(float(r["total"]) for r in rows) / n, 2), expected
            )

    def test_gold(self):
        html = (ROOT / "index.html").read_text(encoding="utf-8")
        data = json.loads(re.search(r'id="data">(.*?)</script>', html)[1])["gold"]
        folder = ROOT / "track-b/result"
        for name in ["patterns", "radial", "uniformity"]:
            self.assertEqual(
                base64.b64decode(data[name]), (folder / (name + ".png")).read_bytes()
            )
        self.assertEqual(
            data["profile"], json.loads((folder / "gold.profile.json").read_text())
        )
        self.assertAlmostEqual(data["medians"][-1], 0.25961431)
        self.assertAlmostEqual(data["camera"], 218.941154446)


class RingInspection(unittest.TestCase):
    def test_interactive_data_matches_study(self):
        from src.viewer import inspection
        info = inspection(ROOT / "track-b/result")
        data = json.loads(re.search(r'id="data">(.*?)</script>', (ROOT / "index.html").read_text())[1])
        for key in info:
            self.assertEqual(info[key], data["gold"][key])
        rings = info["rings"]
        self.assertEqual([r["label"] for r in rings], ["111", "200", "220", "311", "222"])
        self.assertEqual(rings[2]["error"], 0)
        self.assertAlmostEqual(max(abs(r["error"]) for r in rings), 0.903343616)
        self.assertEqual([round(x, 3) for x in rings[2]["variation"]], [0.029, 1.711])

    def test_sector_mismatch_is_rejected(self):
        from src.viewer import inspection
        from tempfile import TemporaryDirectory
        import shutil
        with TemporaryDirectory() as tmp:
            from pathlib import Path
            folder = Path(tmp)
            for name in ("calibration.json", "inspection.npz", "angular.csv"):
                shutil.copyfile(ROOT / "track-b/result" / name, folder / name)
            path = folder / "angular.csv"
            rows = path.read_text().splitlines()
            path.write_text("\n".join("data,220,36,2,0.0" if r.startswith("data,220,36,2,") else r
                                      for r in rows))
            with self.assertRaisesRegex(ValueError, "Sector intensities"):
                inspection(folder)
