"""Vision-only browser environment for the TEM digital twin.

The agent never reads the DOM, the page's JS state or the simulation's
internals. Its only input is pixels (screenshots, optionally zoomed crops) and
its only output is human-like input events: mouse clicks, drags, wheel
scrolls over a point, and key presses — exactly what a person at the
console could do.

The one non-visual call is a page-load readiness check (`wait_for_load`),
which only waits for the "Loading the microscope…" splash to disappear before
the episode starts; it never observes or changes microscope state.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.sync_api import sync_playwright

DEFAULT_URL = "https://cab-ucf.github.io/tem/#03-au-hrtem"
# ~1.13 MP: small enough that Claude sees screenshots without server-side
# downscaling, so pixel coordinates in the image are viewport coordinates.
DEFAULT_VIEWPORT = (1344, 840)


def _font(size: int):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def add_rulers(img: Image.Image, x0: int = 0, y0: int = 0, scale: float = 1.0,
               minor: int = 25, major: int = 100) -> Image.Image:
    """Draw thin coordinate rulers on the top and left edges.

    Labels are in *viewport* pixels, so the model can read click targets
    straight off the image even from a zoomed crop (x0, y0 = crop origin,
    scale = zoom factor).
    """
    img = img.convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")
    f = _font(11)
    w, h = img.size
    d.rectangle([0, 0, w, 12], fill=(0, 0, 0, 90))
    d.rectangle([0, 0, 9, h], fill=(0, 0, 0, 90))
    vx_start = (x0 // minor + 1) * minor
    for vx in range(vx_start, int(x0 + w / scale) + 1, minor):
        px = int((vx - x0) * scale)
        is_major = vx % major == 0
        d.line([px, 0, px, 8 if is_major else 4], fill=(255, 255, 0, 255), width=1)
        if is_major or scale >= 3:
            d.text((px + 2, 0), str(vx), fill=(255, 255, 0, 220), font=f)
    vy_start = (y0 // minor + 1) * minor
    for vy in range(vy_start, int(y0 + h / scale) + 1, minor):
        py = int((vy - y0) * scale)
        is_major = vy % major == 0
        d.line([0, py, 8 if is_major else 4, py], fill=(0, 255, 255, 255), width=1)
        if is_major or scale >= 3:
            d.text((10, py - 6), str(vy), fill=(0, 255, 255, 200), font=f)
    return img


@dataclass
class Observation:
    image: Image.Image            # raw screenshot (viewport pixels)
    annotated: Image.Image        # screenshot with rulers, shown to the LM
    t: float                      # seconds since episode start
    path: Path | None = None      # where it was saved, if a run dir is set
    zoom: Image.Image | None = None
    zoom_box: tuple[int, int, int, int] | None = None
    zoom_path: Path | None = None


@dataclass
class ActionResult:
    ok: bool
    message: str
    extra: dict = field(default_factory=dict)


class TEMTwinEnv:
    """Headed Chromium driving the TEM twin through pixels and input events."""

    KEYS_ALLOWED_HINT = "Playwright key names, e.g. 'F7', 'F8', 'Escape', 'Enter', 'f', 'Shift+F'"

    def __init__(self, url: str = DEFAULT_URL, viewport: tuple[int, int] = DEFAULT_VIEWPORT,
                 headless: bool = False, run_dir: str | Path | None = None, settle_s: float = 0.8,
                 slow_mo_ms: int = 0):
        self.url = url
        self.viewport = viewport
        self.headless = headless
        self.settle_s = settle_s
        self.slow_mo_ms = slow_mo_ms
        self.run_dir = Path(run_dir) if run_dir else None
        if self.run_dir:
            (self.run_dir / "frames").mkdir(parents=True, exist_ok=True)
        self._pw = self._browser = self.page = None
        self._t0 = time.time()
        self._frame = 0
        self.last: Observation | None = None
        self.last_zoom_path: Path | None = None
        self.mouse_xy = (viewport[0] // 2, viewport[1] // 2)

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> Observation:
        self._pw = sync_playwright().start()
        args = []
        if self.headless:  # software GL is slow but works without a display
            args = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
        self._browser = self._pw.chromium.launch(headless=self.headless, args=args, slow_mo=self.slow_mo_ms)
        ctx = self._browser.new_context(viewport={"width": self.viewport[0], "height": self.viewport[1]},
                                        device_scale_factor=1)
        self.page = ctx.new_page()
        self.page.goto(self.url, wait_until="load", timeout=120_000)
        self.wait_for_load()
        self._t0 = time.time()
        return self.observe()

    def wait_for_load(self, timeout_s: float = 90):
        """Wait until the loading splash is gone (page-load only; no microscope state)."""
        try:
            self.page.wait_for_function("!document.getElementById('loading')", timeout=timeout_s * 1000)
        except Exception:
            pass  # fall back to a fixed delay; the agent can always choose to `wait`
        time.sleep(3.0)

    def close(self):
        try:
            if self._browser:
                self._browser.close()
        finally:
            if self._pw:
                self._pw.stop()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ perception
    def _grab(self) -> Image.Image:
        png = self.page.screenshot(type="png", timeout=60_000)
        return Image.open(io.BytesIO(png)).convert("RGB")

    def observe(self, tag: str = "") -> Observation:
        img = self._grab()
        obs = Observation(image=img, annotated=add_rulers(img), t=round(time.time() - self._t0, 1))
        if self.run_dir:
            self._frame += 1
            name = f"{self._frame:04d}{'_' + tag if tag else ''}.png"
            obs.path = self.run_dir / "frames" / name
            img.save(obs.path)
        self.last = obs
        return obs

    def zoom(self, x0: int, y0: int, x1: int, y1: int, max_side: int = 1300) -> tuple[Image.Image, float]:
        """Upscaled crop of the *latest* screenshot, with viewport-coordinate rulers."""
        if self.last is None:
            self.observe()
        W, H = self.viewport
        x0, x1 = sorted((max(0, int(x0)), min(W, int(x1))))
        y0, y1 = sorted((max(0, int(y0)), min(H, int(y1))))
        if x1 - x0 < 8 or y1 - y0 < 8:
            raise ValueError("zoom box too small")
        crop = self.last.image.crop((x0, y0, x1, y1))
        scale = min(max_side / crop.width, max_side / crop.height, 6.0)
        scale = max(scale, 1.0)
        crop = crop.resize((int(crop.width * scale), int(crop.height * scale)), Image.LANCZOS)
        out = add_rulers(crop, x0=x0, y0=y0, scale=scale, minor=5 if scale >= 3 else 10,
                         major=25 if scale >= 3 else 50)
        self.last.zoom, self.last.zoom_box = out, (x0, y0, x1, y1)
        self.last_zoom_path = None
        if self.run_dir:
            self.last_zoom_path = self.run_dir / "frames" / f"{self._frame:04d}_zoom_{x0}_{y0}_{x1}_{y1}.png"
            out.save(self.last_zoom_path)
            self.last.zoom_path = self.last_zoom_path
        return out, scale

    # ------------------------------------------------------------------ actuation
    def _check_xy(self, x, y):
        W, H = self.viewport
        if x is None or y is None:
            raise ValueError("x and y are required")
        x, y = int(round(x)), int(round(y))
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"({x},{y}) is outside the {W}x{H} viewport")
        return x, y

    def click(self, x, y, button: str = "left", repeat: int = 1, interval_s: float = 0.15) -> ActionResult:
        x, y = self._check_xy(x, y)
        repeat = max(1, min(int(repeat or 1), 50))
        self.page.mouse.move(x, y, steps=4)
        for _ in range(repeat):
            self.page.mouse.click(x, y, button=button)
            time.sleep(interval_s)
        self.mouse_xy = (x, y)
        return ActionResult(True, f"{button}-clicked ({x},{y}) x{repeat}")

    def double_click(self, x, y) -> ActionResult:
        x, y = self._check_xy(x, y)
        self.page.mouse.dblclick(x, y)
        self.mouse_xy = (x, y)
        return ActionResult(True, f"double-clicked ({x},{y})")

    def drag(self, x, y, x2, y2, steps: int = 20) -> ActionResult:
        x, y = self._check_xy(x, y)
        x2, y2 = self._check_xy(x2, y2)
        m = self.page.mouse
        m.move(x, y)
        m.down()
        m.move(x2, y2, steps=max(2, int(steps)))
        m.up()
        self.mouse_xy = (x2, y2)
        return ActionResult(True, f"dragged ({x},{y})->({x2},{y2})")

    def scroll(self, x, y, notches: int) -> ActionResult:
        """Hover (x,y) and turn the mouse wheel. notches>0 scrolls down / turns knob one way."""
        x, y = self._check_xy(x, y)
        notches = max(-40, min(int(notches), 40))
        self.page.mouse.move(x, y, steps=3)
        for _ in range(abs(notches)):
            self.page.mouse.wheel(0, 100 if notches > 0 else -100)
            time.sleep(0.06)
        self.mouse_xy = (x, y)
        return ActionResult(True, f"scrolled {notches:+d} notches at ({x},{y})")

    def move(self, x, y) -> ActionResult:
        x, y = self._check_xy(x, y)
        self.page.mouse.move(x, y, steps=4)
        self.mouse_xy = (x, y)
        return ActionResult(True, f"mouse moved to ({x},{y})")

    def key(self, key: str, repeat: int = 1) -> ActionResult:
        if not key:
            raise ValueError("key is required")
        repeat = max(1, min(int(repeat or 1), 50))
        for _ in range(repeat):
            self.page.keyboard.press(key)
            time.sleep(0.1)
        return ActionResult(True, f"pressed {key} x{repeat}")

    def type_text(self, text: str) -> ActionResult:
        self.page.keyboard.type(text, delay=30)
        return ActionResult(True, f"typed {text!r}")

    def wait(self, seconds: float) -> ActionResult:
        seconds = max(0.0, min(float(seconds), 30.0))
        time.sleep(seconds)
        return ActionResult(True, f"waited {seconds:.1f}s")

    def settle(self):
        time.sleep(self.settle_s)
