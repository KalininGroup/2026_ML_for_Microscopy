"""The official test, but the GUI pages drawn with the fonts of a Linux server (DejaVu instead of Segoe UI, Tahoma, Consolas...).
    python t_linuxbench.py my_agent.py --guis tem300 --seed 2026 --level 1
Same options as banco.py; only the fonts of the pages change, to see on Windows what the agent meets on Linux."""
import base64, runpy, sys
from pathlib import Path

import matplotlib                                           # only for its copy of the DejaVu fonts
from mlm3 import gui_agent as ga

TTF = Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf"
SANS = ["Segoe UI", "Tahoma", "Verdana", "Arial", "MS Sans Serif", "Helvetica Neue", "Helvetica", "Arial Narrow",
        "IBM Plex Sans Condensed", "IBM Plex Sans"]
MONO = ["IBM Plex Mono", "Menlo", "Consolas", "Courier New"]
url = lambda f: "url(data:font/ttf;base64,%s)" % base64.b64encode((TTF / f).read_bytes()).decode()
S, M = url("DejaVuSans.ttf"), url("DejaVuSansMono.ttf")
CSS = "\n".join(["@font-face{font-family:'%s';src:%s}" % (n, S) for n in SANS] +
                ["@font-face{font-family:'%s';src:%s}" % (n, M) for n in MONO])

_init = ga.Bench.__init__


def init(self, *a, **k):
    _init(self, *a, **k)
    self.frame().add_style_tag(content=CSS)
    self.page.wait_for_timeout(1500)


ga.Bench.__init__ = init
sys.argv = ["banco.py"] + sys.argv[1:]
runpy.run_path("banco.py", run_name="__main__")
