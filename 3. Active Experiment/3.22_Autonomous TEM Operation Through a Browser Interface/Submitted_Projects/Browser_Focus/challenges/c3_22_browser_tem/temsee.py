"""Eyes and hands for the browser TEM simulator: screenshots, OCR, mouse and keyboard only.

Nothing here reads the page source, the DOM or a JavaScript object of the simulator.
"""
import re

import cv2
import numpy as np
from playwright.sync_api import sync_playwright
from rapidocr_onnxruntime import RapidOCR

URL = "https://cab-ucf.github.io/tem/"
W, H = 1600, 1000
# hardware WebGL; with the software renderer the simulator gives under 1 frame per second
GPU_ARGS = ["--use-angle=gl-egl", "--ignore-gpu-blocklist", "--enable-gpu"]
NUM = r"[-+−]?\d+(?:\.\d+)?"


def norm(text):
    """Upper case, letters and digits only: 'BEAM SHIFT' and 'BEAMSHIFT' become equal."""
    return re.sub(r"[^A-Z0-9]", "", text.upper())


class Sim:
    """One browser tab with the simulator. The agent sees `shot()` and acts with mouse and keys."""

    def __init__(self, headless=True, log=None, notch_px=100):
        self.notch_px = notch_px                               # size of one wheel event, in pixels
        self.frames = None                                     # a list here records (screenshot, message) pairs
        self._pw = sync_playwright().start()
        self._browser = self._pw.chromium.launch(channel="chromium", headless=headless, args=GPU_ARGS)
        self.page = self._browser.new_page(viewport={"width": W, "height": H})
        self.page.goto(URL, wait_until="networkidle")
        self.ocr_engine = RapidOCR(intra_op_num_threads=3)   # leaves processor time to the browser
        self.n_actions = 0
        self.log = log if log is not None else []
        self.wait(3.0)

    def close(self):
        self._browser.close()
        self._pw.stop()

    # ---- seeing
    def shot(self):
        png = self.page.screenshot()
        return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)

    def ocr(self, img=None, box=None, scale=1.0):
        """Text lines as (x0, y0, x1, y1, text) in screen pixels. `box` limits the search to a region."""
        if img is None:
            img = self.shot()
        x0, y0 = 0, 0
        if box is not None:
            x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
            img = img[y0:int(box[3]), x0:int(box[2])]
        if scale != 1.0:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        res, _ = self.ocr_engine(img)
        out = []
        for quad, text, _conf in res or []:
            q = np.array(quad) / scale
            out.append((q[:, 0].min() + x0, q[:, 1].min() + y0, q[:, 0].max() + x0, q[:, 1].max() + y0, text))
        return out

    def find_text(self, wanted, img=None, box=None, exact=True, scale=1.0):
        """Boxes whose text equals (or contains) `wanted`, ignoring case, spaces and punctuation."""
        w = norm(wanted)
        hits = []
        for x0, y0, x1, y1, text in self.ocr(img, box, scale):
            t = norm(text)
            if t == w or (not exact and w in t):
                hits.append((x0, y0, x1, y1, text))
        return hits

    # ---- acting
    def wait(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000))

    def move(self, x, y):
        self.page.mouse.move(float(x), float(y), steps=4)
        self.wait(0.25)

    def click(self, x, y):
        self.page.mouse.click(float(x), float(y))
        self.n_actions += 1
        self.wait(0.6)

    def wheel(self, notches, modifier=None):
        """Turn the mouse wheel by whole notches at the current mouse position (sign = direction)."""
        if modifier:
            self.page.keyboard.down(modifier)
        for _ in range(abs(int(notches))):
            self.page.mouse.wheel(0, -self.notch_px if notches > 0 else self.notch_px)
            self.wait(0.06)
        if modifier:
            self.page.keyboard.up(modifier)
        self.n_actions += 1
        self.wait(0.5)

    def key(self, name):
        self.page.keyboard.press(name)
        self.n_actions += 1
        self.wait(0.8)

    def say(self, msg):
        self.log.append(msg)
        print(msg, flush=True)
        if self.frames is not None:
            self.frames.append((self.shot(), msg))
