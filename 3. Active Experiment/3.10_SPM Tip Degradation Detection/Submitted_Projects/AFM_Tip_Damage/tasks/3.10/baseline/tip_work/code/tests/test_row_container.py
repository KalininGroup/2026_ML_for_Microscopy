"""T-009b regression tests. --break-peek and --break-tamper must exit nonzero."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
from evaluation import harness, pack, peer, row_container as rc, score

QUIET = (0., (1., 0., 0., 0., 0.))
WORKER = shlex.join([sys.executable, str(HERE.parents[1] / "evaluation/peer.py"),
                     "--detector", "evaluation.reference_detectors:PeekingDetector"])


def call(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        score.main([str(arg) for arg in args])
    return buf.getvalue()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.trace = np.arange(28, dtype=np.float32).reshape(4, 7)
        self.retrace = -self.trace
        self.keyfile = self.root / "organizer.key"
        pack.main(["keygen", str(self.keyfile)])
        self.key = rc.read_key(self.keyfile)
        self.source = self.root / "scan.npz"
        self.manifest = self.root / "source.json"
        self.original = {"scan_id": "scan_val_unit", "file": self.source.name, "split": "val",
                         "degradation_class": 0, "onset_line": -1, "seed": 123,
                         "pixel_size_nm": 1., "tip_params": {"private": True}}

    def build(self, name, master=None, angle=0):
        np.savez(self.source, height_trace=self.trace, height_retrace=self.retrace, true_surface=self.trace)
        self.original.update(sha256=digest(self.source), scan_angle_deg=angle)
        self.manifest.write_text(json.dumps([self.original]))
        folder = self.root / name
        rc.pack_split(self.manifest, folder, master)
        entry, = json.loads((folder / "manifest.json").read_text())
        return entry, folder / entry["file"]

    def test_keygen_private_and_exclusive(self):
        self.assertEqual(len(self.key), 32)
        self.assertEqual(self.keyfile.stat().st_mode & 0o077, 0)
        with self.assertRaises(FileExistsError):
            rc.create_key(self.keyfile)
        self.assertEqual(self.key, rc.read_key(self.keyfile))

    def test_metadata_and_generic_loaders(self):
        e, path = self.build("test", self.key)
        self.assertFalse(set(e) & {"seed", "tip_params", "degradation_class", "onset_line", "split"})
        self.assertNotIn(self.trace.tobytes(), path.read_bytes())
        with self.assertRaises(ValueError):
            np.load(path, allow_pickle=False)
        from PIL import Image, UnidentifiedImageError
        with self.assertRaises(UnidentifiedImageError):
            Image.open(path)

    def test_gate_and_exact_delivery(self):
        for mode, master in (("practice", None), ("hidden", self.key)):
            e, path = self.build(mode, master)
            with rc.open_rows(path, e, master) as rows:
                with self.assertRaises(harness.ProtocolError):
                    rows.submit(0, QUIET)
                for i in range(len(self.trace)):
                    y, t, r = rows.next_line()
                    self.assertEqual(y, i)
                    np.testing.assert_array_equal((t, r), (self.trace[i], self.retrace[i]))
                    self.assertFalse(t.flags.writeable or r.flags.writeable)
                    for bad in ((i + 1, QUIET), (i, (np.nan, QUIET[1])), (i, (0., [1., 1.]))):
                        with self.assertRaises(harness.ProtocolError):
                            rows.submit(*bad)
                    with self.assertRaises(harness.ProtocolError):
                        rows.next_line()
                    rows.submit(i, QUIET)
                    with self.assertRaises(harness.ProtocolError):
                        rows.submit(i, QUIET)
                with self.assertRaises(StopIteration):
                    rows.next_line()

    def test_perpendicular_twin_frame_uses_same_gate(self):
        for parent in HERE.parents:
            if (parent / "code/simulator/twin.py").is_file():
                sys.path.append(str(parent / "code"))
                break
        from simulator import tips, twin
        frame = twin.rescan_perpendicular(self.trace, tips.TipState(), 1., seed=42)
        self.trace, self.retrace = frame["height_trace"], frame["height_retrace"]
        e, path = self.build("rescan", self.key, angle=90)
        with rc.open_rows(path, e, self.key) as rows:
            self.assertEqual(rows.info["scan_angle_deg"], 90)
            self.assertEqual(rows.shape, (7, 4))
            for i in range(7):
                y, t, r = rows.next_line()
                np.testing.assert_array_equal((t, r), (self.trace[i], self.retrace[i]))
                with self.assertRaises(harness.ProtocolError):
                    rows.next_line()
                rows.submit(y, QUIET)

    def test_authentication_binds_mode_key_id_and_angle(self):
        e, path = self.build("hidden", self.key)
        for key, entry in ((None, e), (bytes(32), e), (self.key, dict(e, scan_id="other")),
                           (self.key, dict(e, scan_angle_deg=90))):
            with self.assertRaises(rc.ContainerError), rc.open_rows(path, entry, key) as rows:
                rows.next_line()
        header = path.read_bytes()
        e2, path2 = self.build("fresh-encryption", self.key)
        self.assertNotEqual(header, path2.read_bytes())
        self.assertNotEqual(e["sha256"], e2["sha256"])

    def test_tampering_and_splicing_fail_before_damaged_row(self):
        e, path = self.build("hidden", self.key)
        original = path.read_bytes()
        start = rc.HEADER.size
        width = 8 * self.trace.shape[1] + 16
        first, second = original[start:start + width], original[start + width:start + 2 * width]
        for replacement in (second[:-1] + bytes([second[-1] ^ 1]), first):
            data = original[:start + width] + replacement + original[start + 2 * width:]
            path.write_bytes(data)
            with rc.open_rows(path, dict(e, sha256=digest(path)), self.key) as rows:
                rows.next_line()
                rows.submit(0, QUIET)
                with self.assertRaisesRegex(rc.ContainerError, "row 1"):
                    rows.next_line()
        for data in (original[:-1], original + b"x", original[:8]):
            path.write_bytes(data)
            with self.assertRaises(rc.ContainerError), rc.open_rows(path, e, self.key):
                pass

    def test_bad_input_never_publishes_a_split(self):
        self.build("valid")
        for overrides in ({"sha256": "bad"}, {"split": "test"}):
            self.manifest.write_text(json.dumps([dict(self.original, **overrides)]))
            with self.assertRaises(ValueError):
                rc.pack_split(self.manifest, self.root / "bad")
            self.assertFalse((self.root / "bad").exists())
        with self.assertRaises(ValueError):
            rc.pack_split(self.manifest, self.root / "valid")

    def test_public_and_keyed_peer_match_raw_predictions_and_defaults(self):
        for name, key in (("hidden", self.key), ("practice", None)):
            entry, path = self.build(name, key)
            pred = self.root / (name + "-pred")
            metadata = path.parent / "manifest.json"
            args = (["--key-file", self.keyfile, "--peer", WORKER] if key
                    else ["--detector", "evaluation.reference_detectors:PeekingDetector"])
            call(["run", "--scans", path.parent, "--manifest", metadata, "--out", pred, *args])
            with np.load(pred / (entry["scan_id"] + ".npz")) as archive:
                from evaluation.reference_detectors import PeekingDetector
                result = harness.run_scan(PeekingDetector, self.trace, self.retrace, {})
                np.testing.assert_array_equal(archive["p_deg"], result["p_deg"])
                np.testing.assert_array_equal(archive["class_probs"], result["class_probs"])
                np.testing.assert_array_equal(archive["surface"], (self.trace + self.retrace) * .5)
                np.testing.assert_array_equal(archive["tip_radius_per_line"], np.full(4, 2.))
                self.assertEqual(json.loads(str(archive["run_record"]))["committed_rows"], 4)

    def test_hidden_cli_rejects_inprocess_submission_and_tamper_publishes_no_prediction(self):
        entry, path = self.build("hidden", self.key)
        target = self.root / "pred"
        args = ["run", "--scans", path.parent, "--manifest", path.parent / "manifest.json",
                "--out", target, "--key-file", self.keyfile]
        with self.assertRaisesRegex(ValueError, "--peer"):
            call([*args, "--detector", "missing:Unused"])
        data = path.read_bytes()
        path.write_bytes(data[:-1] + bytes([data[-1] ^ 2]))
        with self.assertRaises(rc.ContainerError):
            call([*args, "--peer", WORKER])
        self.assertFalse((target / (entry["scan_id"] + ".npz")).exists())
        self.assertFalse((target / "run.json").exists())

    def test_peer_transfers_postscan_reconstructions(self):
        from types import SimpleNamespace
        from evaluation.baseline import BaselineDetector

        info = {"n_lines": 4, "n_columns": 7, "pixel_size_nm": 1.}
        data = (json.dumps(info) + "\n").encode() + np.stack(
            (self.trace, self.retrace), axis=1).astype("<f4").tobytes()
        replies = io.BytesIO()
        peer.serve_detector(BaselineDetector, io.BytesIO(data), replies)
        replies.seek(0)
        endpoint = peer.PipeDetector(SimpleNamespace(stdout=replies, stdin=io.BytesIO()), info)
        expected = harness.run_scan(BaselineDetector, self.trace, self.retrace, info)
        for y, rows in enumerate(zip(self.trace, self.retrace)):
            probability, probs = endpoint.step(y, *rows)
            np.testing.assert_array_equal(probs, expected["class_probs"][y])
            self.assertEqual(probability, expected["p_deg"][y])
        actual = endpoint.finalize()
        self.assertEqual(set(actual), {"tip_radius_per_line", "surface"})
        for field in actual:
            np.testing.assert_array_equal(actual[field], expected["outputs"][field])

    def test_manifest_digest_checked_before_last_row(self):
        entry, path = self.build("practice")
        with rc.open_rows(path, dict(entry, sha256="0" * 64)) as rows:
            for i in range(len(self.trace) - 1):
                rows.next_line()
                rows.submit(i, QUIET)
            with self.assertRaisesRegex(rc.ContainerError, "SHA-256"):
                rows.next_line()

    def test_peer_rejects_wrong_row_and_short_message(self):
        from types import SimpleNamespace
        for reply in (peer.PREDICTION.pack(1, 0., *QUIET[1]), b""):
            process = SimpleNamespace(stdin=io.BytesIO(), stdout=io.BytesIO(reply))
            detector = peer.PipeDetector(process, {"n_lines": 4, "n_columns": 7})
            with self.assertRaises(harness.ProtocolError):
                detector.step(0, self.trace[0], self.retrace[0])

    def test_calibrate_pools_scans_and_rejects_double_counting(self):
        args = ["calibrate"]
        for split, peaks in (("train", [.1] * 29 + [.9]), ("val", [.2] * 9 + [.8])):
            folder = self.root / split
            folder.mkdir()
            labels = []
            for i, peak in enumerate(peaks):
                scan = f"{split}{i}"
                labels.append(dict(scan_id=scan, degradation_class=0, onset_line=-1))
                np.savez(folder / (scan + ".npz"), p_deg=[0., peak])
            labels.append(dict(scan_id=split + "unused", degradation_class=2, onset_line=2))
            manifest = folder / "labels.json"
            manifest.write_text(json.dumps(labels))
            args.extend(["--pred", folder, "--labels", manifest])
        result = json.loads(call(args))
        self.assertEqual(result["n_clean_by_manifest"], [30, 10])
        self.assertEqual(result["n_clean_scans"], 40)
        self.assertEqual(result["false_alarm_rate_clean"], .05)
        self.assertEqual(result["tau"], np.nextafter(.2, np.inf))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            call(args + args[-4:])
        with self.assertRaisesRegex(ValueError, "pair each"):
            call(args + args[-2:])


if __name__ == "__main__":
    # Mutate only the test fixture. Each control runs a normal acceptance test.
    if "--break-peek" in sys.argv:
        original_next = rc.GatedRows.next_line

        def ungated(self):
            if self._pending_key is not None:
                self.submit(self._y, QUIET)
            return original_next(self)

        with patch.object(rc.GatedRows, "next_line", ungated):
            unittest.main(argv=[sys.argv[0], "RowTests.test_gate_and_exact_delivery"])
    elif "--break-tamper" in sys.argv:
        original_build = RowTests.build

        def damage(self, *args):
            entry, path = original_build(self, *args)
            data = bytearray(path.read_bytes())
            data[rc.HEADER.size] ^= 1
            path.write_bytes(data)
            return dict(entry, sha256=digest(path)), path

        with patch.object(RowTests, "build", damage):
            unittest.main(argv=[sys.argv[0], "RowTests.test_gate_and_exact_delivery"])
    else:
        unittest.main()
