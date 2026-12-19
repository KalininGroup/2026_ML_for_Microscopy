"""KikuchiAlign: from one Kikuchi or CBED pattern to the stage tilt that puts the zone axis on the beam.

    python main.py [IMAGE]      open the window
    python main.py --check      start and close again (used by launch.bat)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from kikuchialign.app.window import Window


def make_app():
    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    p = QPalette()
    for role, c in ((QPalette.Window, "#1b1e24"), (QPalette.WindowText, "#d7dce4"), (QPalette.Base, "#14171c"), (QPalette.Text, "#d7dce4"), (QPalette.Button, "#2b313b"),
                    (QPalette.ButtonText, "#d7dce4"), (QPalette.Highlight, "#1f5c86")):
        p.setColor(role, QColor(c))
    app.setPalette(p)
    return app


if __name__ == "__main__":
    app = make_app()
    win = Window()
    win.show()
    if "--check" in sys.argv:
        app.processEvents()
        print("Application starts correctly.")
        sys.exit(0)
    if len(sys.argv) > 1 and Path(sys.argv[1]).is_file():
        win.load(sys.argv[1])
    sys.exit(app.exec())
