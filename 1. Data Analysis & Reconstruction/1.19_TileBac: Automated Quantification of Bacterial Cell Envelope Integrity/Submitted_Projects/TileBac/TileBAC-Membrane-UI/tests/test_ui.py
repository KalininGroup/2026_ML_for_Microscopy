import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from streamlit.runtime.uploaded_file_manager import UploadedFile, UploadedFileRec
from streamlit.proto.Common_pb2 import FileURLs
from download_model import DEMO


class TestUI(unittest.TestCase):
    def run_upload(self, data):
        upload = UploadedFile(UploadedFileRec("1", "test.jpg", "image/jpeg", data), FileURLs())
        with patch("streamlit.file_uploader", return_value=upload):
            app = AppTest.from_file("app.py", default_timeout=90).run()
        self.assertFalse(app.exception)
        return app

    def test_bad_image(self):
        self.assertTrue(self.run_upload(b"invalid").error)

    def test_upload(self):
        app = self.run_upload(DEMO.read_bytes())
        self.assertFalse(app.error)
        self.assertEqual(len(app.get("download_button")), 2)
        self.assertTrue(app.warning)

    def test_demo_coverage_and_zoom(self):
        import json
        app = AppTest.from_file("app.py", default_timeout=90).run()
        report = json.loads(app.json[0].value)
        coverage = report["coverage"]
        self.assertEqual(coverage["detected_im_components"], coverage["analyzed"] + coverage["excluded"])
        gaps = [e for e in report["events"] if e["accepted"]]
        self.assertGreater(len(gaps), 1)
        self.assertFalse(app.selectbox)
        self.assertEqual(len(app.get("imgs")), 1 + len(gaps))
        self.assertEqual(app.radio[0].options, ["Overlay", "Grayscale input"])
        app.radio[0].set_value("Grayscale input").run()
        self.assertEqual(len(app.get("imgs")), 1 + len(gaps))
        self.assertFalse(app.exception)
        app.number_input[0].set_value(4.5).run()
        self.assertFalse(app.exception)
        self.assertEqual(json.loads(app.json[0].value)["nm_per_px"], 4.5)
