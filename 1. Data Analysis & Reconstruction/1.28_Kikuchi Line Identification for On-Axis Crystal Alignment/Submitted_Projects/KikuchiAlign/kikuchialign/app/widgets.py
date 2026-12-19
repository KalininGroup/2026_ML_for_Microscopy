"""Small building blocks of the window."""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QFrame, QGraphicsEllipseItem, QGraphicsItem, QGraphicsLineItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsSimpleTextItem,
                               QGraphicsView, QLabel, QLineEdit, QVBoxLayout, QWidget)

RED, BLUE, GREEN, YELLOW, GREY = "#ff3b48", "#3cbeff", "#46dc6e", "#ffd83c", "#8b95a5"

STYLE = """
* { font-family: 'Segoe UI', 'Noto Sans', sans-serif; font-size: 13px; color: #d7dce4; }
QMainWindow, QDialog, QWidget { background: #1b1e24; }
QPushButton { background: #2b313b; border: 1px solid #3b4350; border-radius: 4px; padding: 6px 11px; }
QPushButton:hover { background: #36404d; } QPushButton:disabled { color: #626b78; background: #22262d; border-color: #2c323b; }
QPushButton:checked { background: #1f5c86; border-color: #3b8fc4; }
QPushButton#primary { background: #1f6f9f; border-color: #3b8fc4; font-weight: 600; } QPushButton#primary:hover { background: #2a82b7; }
QPushButton#primary:disabled { background: #24323c; border-color: #2c3b46; }
QPushButton#suggest { background: #3d3420; border-color: #a5803a; text-align: left; }
QListWidget, QLineEdit, QPlainTextEdit, QTableWidget, QComboBox, QAbstractSpinBox { background: #14171c; border: 1px solid #313742; border-radius: 3px; padding: 3px; }
QLineEdit[missing="true"] { border: 1px solid #ffb454; } QLineEdit[bad="true"] { border: 1px solid #ff3b48; }
QLineEdit[readOnly="true"], QLineEdit[readOnly="true"][missing="true"] { border: 1px solid #2c323b; background: #1b1e24; }
QListWidget::item { padding: 3px; } QListWidget::item:selected, QTableWidget::item:selected { background: #1f5c86; }
QComboBox QAbstractItemView { background: #14171c; selection-background-color: #1f5c86; }
QTableWidget { gridline-color: #2a2f38; } QHeaderView::section { background: #22262e; border: 0; border-right: 1px solid #313742; padding: 5px; }
QTabWidget::pane { border: 0; } QTabBar::tab { background: #22262e; padding: 8px 20px; border: 1px solid #313742; border-bottom: 0; margin-right: 2px; }
QTabBar::tab:selected { background: #1f5c86; color: #ffffff; font-weight: 600; }
QFrame#card { background: #20252d; border: 1px solid #3b8fc4; border-radius: 6px; } QFrame#card2 { background: #20252d; border: 1px solid #4a5361; border-radius: 6px; }
QFrame#card QLabel, QFrame#card2 QLabel { background: transparent; }
QLabel#big { font-size: 23px; font-weight: 600; color: #ffffff; } QLabel#head { font-weight: 600; color: #ffffff; font-size: 14px; }
QLabel#muted { color: #9aa4b3; font-size: 12px; } QLabel#warn { color: #ffb454; }
QCheckBox::indicator { width: 14px; height: 14px; border: 1px solid #7b8595; border-radius: 3px; background: #14171c; }
QCheckBox::indicator:checked { background: #3b9bd6; border-color: #8fd0f5; }
QSplitter::handle { background: #12141a; }
QScrollArea { border: 0; }
QAbstractSpinBox { padding-right: 24px; min-height: 22px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 22px; background: #2b313b; border-left: 1px solid #3b4350; }
QAbstractSpinBox::up-button { subcontrol-position: top right; } QAbstractSpinBox::down-button { subcontrol-position: bottom right; border-top: 1px solid #3b4350; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: #3b9bd6; }
QAbstractSpinBox::up-arrow { image: url("ICONS/up.png"); width: 9px; height: 6px; } QAbstractSpinBox::down-arrow { image: url("ICONS/down.png"); width: 9px; height: 6px; }
QComboBox::drop-down { width: 24px; border: 0; } QComboBox::down-arrow { image: url("ICONS/down.png"); width: 9px; height: 6px; }
QScrollBar:vertical { background: #1b1e24; width: 11px; } QScrollBar::handle:vertical { background: #3b4350; border-radius: 4px; min-height: 24px; }
QScrollBar:horizontal { background: #1b1e24; height: 11px; } QScrollBar::handle:horizontal { background: #3b4350; border-radius: 4px; min-width: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; width: 0; } QScrollBar::add-page, QScrollBar::sub-page { background: none; }
""".replace("ICONS", (Path(__file__).parent / "icons").as_posix())


def crystal_box(cubic=False):
    """The crystals of the folder "crystals", GaAs chosen."""
    from . import engine as E
    b = QComboBox()
    for f in sorted(E.CRYSTALS.glob("*.cif")):
        try:
            if E.Crystal(f).is_cubic or not cubic:
                b.addItem(f.stem, str(f))
        except ValueError:                         # a damaged file must not stop the program
            pass
    b.setCurrentIndex(max(0, b.findText("GaAs")))
    return b


class Task(QObject):
    """Runs a function in a thread. The signals arrive in the window's own thread."""
    done = Signal(object)
    failed = Signal(str)
    step = Signal(object)

    def __init__(self, fn):
        super().__init__()
        self.fn, self.cancel = fn, threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        try:
            r = self.fn(self)
        except Exception as exc:
            traceback.print_exc()
            self._emit(self.failed, str(exc) or type(exc).__name__)
        else:
            self._emit(self.done, r)

    @staticmethod
    def _emit(signal, v):
        try:
            signal.emit(v)
        except RuntimeError:                       # the window was closed meanwhile
            pass


class Viewer(QGraphicsView):
    """Wheel zooms, drag pans, double-click fits. Scene units are original pixels, pixel centres at integer + 0.5."""
    clicked = Signal(float, float)
    dropped = Signal(str)

    def __init__(self):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.pix = QGraphicsPixmapItem()
        self.pix.setTransformationMode(Qt.SmoothTransformation)
        self.scene().addItem(self.pix)
        self.setRenderHint(QPainter.Antialiasing)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setBackgroundBrush(QColor(14, 16, 20))
        self.setFrameShape(QFrame.NoFrame)
        self.setMinimumSize(260, 260)
        self.shape_px, self.fitted, self.picking, self.marks, self.also = None, True, False, [], None

    def show_image(self, img, shape):
        a = np.ascontiguousarray(img)
        h, w = a.shape[:2]
        self.pix.setPixmap(QPixmap.fromImage(QImage(a.data, w, h, a.strides[0], QImage.Format_Grayscale8).copy()))
        t = self.pix.transform()
        t.reset()
        t.scale(shape[1] / w, shape[0] / h)
        self.pix.setTransform(t)
        if shape != self.shape_px:
            self.shape_px, m = shape, max(shape)
            self.setSceneRect(-m, -m, shape[1] + 2 * m, shape[0] + 2 * m)
            self.fit()

    def fit(self):
        if self.shape_px:
            h, w = self.shape_px
            r = QRectF(0, 0, w, h)
            if self.also is not None and not r.contains(*self.also):
                g = 0.06 * max(w, h)
                r = r.united(QRectF(self.also[0] - g, self.also[1] - g, 2 * g, 2 * g))
            self.fitInView(r, Qt.KeepAspectRatio)
            self.fitted = True

    def include(self, p):
        """The whole picture view also shows this point (a pole outside the picture)."""
        self.also = None if p is None else (float(p[0]), float(p[1]))
        if self.fitted:
            self.fit()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        if self.fitted:
            self.fit()

    def showEvent(self, e):
        super().showEvent(e)
        if self.fitted:
            self.fit()

    def wheelEvent(self, e):
        f = 1.2 ** (e.angleDelta().y() / 120)
        if 0.02 < self.transform().m11() * f < 60:
            self.scale(f, f)
            self.fitted = False

    def pick(self, on):
        self.picking = on
        self.setDragMode(QGraphicsView.NoDrag if on else QGraphicsView.ScrollHandDrag)
        self.viewport().setCursor(Qt.CrossCursor if on else Qt.OpenHandCursor)

    def mousePressEvent(self, e):
        if self.picking and e.button() == Qt.LeftButton:
            q = self.mapToScene(e.position().toPoint())
            self.clicked.emit(q.x() - 0.5, q.y() - 0.5)
            return
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if not self.picking:
            self.fit()

    # overlays; points are pixel coordinates, so 0.5 is added
    def clear_marks(self):
        for m in self.marks:
            self.scene().removeItem(m)
        self.marks = []

    def _add(self, item, pen=None):
        if pen is not None:
            item.setPen(pen)
        self.scene().addItem(item)
        self.marks.append(item)
        return item

    @staticmethod
    def _pen(colour, width, alpha=255, dash=False):
        c = QColor(colour)
        c.setAlpha(alpha)
        p = QPen(c, width)
        p.setCosmetic(True)
        if dash:
            p.setStyle(Qt.DashLine)
        return p

    def line(self, a, b, colour, width=1.5, alpha=255, dash=False):
        self._add(QGraphicsLineItem(a[0] + .5, a[1] + .5, b[0] + .5, b[1] + .5), self._pen(colour, width, alpha, dash))

    def mark(self, p, colour, diagonal=False, size=11):
        for w, c in ((5, "#000000"), (2.4, colour)):
            for s in (((-1, -1, 1, 1), (-1, 1, 1, -1)) if diagonal else ((-1, 0, 1, 0), (0, -1, 0, 1))):
                i = QGraphicsLineItem(*(size * v for v in s))
                i.setFlag(QGraphicsItem.ItemIgnoresTransformations)
                i.setPos(p[0] + .5, p[1] + .5)
                i.setZValue(5)
                self._add(i, QPen(QColor(c), w, Qt.SolidLine, Qt.RoundCap))

    def ring(self, p, colour, r=8):
        i = QGraphicsEllipseItem(-r, -r, 2 * r, 2 * r)
        i.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        i.setPos(p[0] + .5, p[1] + .5)
        self._add(i, QPen(QColor(colour), 1.6))

    def text(self, p, s, colour="#ffffff"):
        f = QFont()
        f.setPixelSize(12)
        for dx, dy, c in ((1, 1, "#000000"), (-1, -1, "#000000"), (1, -1, "#000000"), (-1, 1, "#000000"), (0, 0, colour)):
            i = QGraphicsSimpleTextItem(s)
            i.setFont(f)
            i.setBrush(QColor(c))
            i.setFlag(QGraphicsItem.ItemIgnoresTransformations)
            i.setPos(p[0] + .5, p[1] + .5)
            r = i.boundingRect()
            t = i.transform()
            t.translate(dx - r.width() / 2, dy - r.height() / 2)
            i.setTransform(t)
            i.setZValue(6)
            self._add(i)


class Number(QWidget):
    """A field that may stay empty, with a line below it that says where the value came from. Accepts a decimal comma.
    shown=True: it only shows the value, nobody can type."""
    edited = Signal()

    def __init__(self, label, unit, required=False, shown=False):
        super().__init__()
        self.required, self.label = required, label
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        lay.addWidget(QLabel(f"{label} ({unit})"))
        self.box = QLineEdit()
        self.box.setAccessibleName(label)
        if shown:
            self.box.setReadOnly(True)
            self.box.setFocusPolicy(Qt.NoFocus)
        self.box.editingFinished.connect(self._changed)
        self.wait = QTimer(self, singleShot=True, interval=500)         # no need to press Enter
        self.wait.timeout.connect(self._changed)
        self.box.textEdited.connect(lambda _: self.wait.start())
        lay.addWidget(self.box)
        self.src = QLabel(" ", objectName="muted")
        lay.addWidget(self.src)
        self._last = ""
        self._mark()

    def value(self):
        t = self.box.text().strip().replace(",", ".").replace("−", "-").rstrip("°")
        try:
            v = float(t)
            return v if np.isfinite(v) else None
        except ValueError:
            return None

    def set(self, v, source=" ", fmt="{:.3f}"):
        self.wait.stop()
        self.box.setText("" if v is None else fmt.format(v).rstrip("0").rstrip(".") if "." in fmt.format(v) else fmt.format(v))
        self.src.setText(source)
        self._last = self.box.text()
        self._mark()

    def _changed(self):
        self.wait.stop()
        if self.box.text() == self._last:
            return
        self._last = self.box.text()
        self.src.setText("typed" if self.box.text().strip() else " ")
        self._mark()
        self.edited.emit()

    def _mark(self):
        t = self.box.text().strip()
        self.box.setProperty("missing", self.required and not t)
        self.box.setProperty("bad", bool(t) and self.value() is None)
        self.box.style().unpolish(self.box)
        self.box.style().polish(self.box)


class ZoneMap(QWidget):
    """Stage map: alpha to the right, beta upwards, the holder limits as a box."""

    def __init__(self):
        super().__init__()
        self.setMinimumSize(300, 300)
        self.rows, self.now, self.lim, self.sel = [], None, (30, 30), None

    def set(self, rows, now, lim, sel=None):
        self.rows, self.now, self.lim, self.sel = rows, now, lim, sel
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(14, 16, 20))
        r = max(self.lim) * 1.6
        s = min(self.width() - 70, self.height() - 60) / (2 * r)
        cx, cy = self.width() / 2 + 14, self.height() / 2 - 10
        at = lambda a, b: QPointF(cx + a * s, cy - b * s)
        p.setPen(QPen(QColor("#2c333d"), 1))
        step = 10 if r <= 60 else 20
        n = int(r // step)
        f = QFont(); f.setPixelSize(11); p.setFont(f)
        for k in range(-n, n + 1):
            p.setPen(QPen(QColor("#2c333d"), 1))
            p.drawLine(at(k * step, -r), at(k * step, r))
            p.drawLine(at(-r, k * step), at(r, k * step))
            p.setPen(QColor(GREY))
            p.drawText(QRectF(at(k * step, -r).x() - 20, at(0, -r).y() + 2, 40, 14), Qt.AlignCenter, str(k * step))
            p.drawText(QRectF(at(-r, 0).x() - 34, at(0, k * step).y() - 7, 30, 14), Qt.AlignRight | Qt.AlignVCenter, str(k * step))
        p.drawText(QRectF(cx - 60, at(0, -r).y() + 17, 120, 15), Qt.AlignCenter, "alpha (°)")
        p.save(); p.translate(at(-r, 0).x() - 40, cy); p.rotate(-90); p.drawText(QRectF(-50, -8, 100, 15), Qt.AlignCenter, "beta (°)"); p.restore()
        p.setPen(QPen(QColor("#3b8fc4"), 1.5)); p.setBrush(QColor(31, 92, 134, 45))
        p.drawRect(QRectF(at(-self.lim[0], self.lim[1]), at(self.lim[0], -self.lim[1])))
        for i, z in enumerate(self.rows):
            if not np.isfinite(z["alpha"]) or max(abs(z["alpha"]), abs(z["beta"])) > r:
                continue
            q = at(z["alpha"], z["beta"])
            c = QColor(GREEN if z["ok"] else GREY)
            p.setPen(QPen(QColor("#ffffff") if i == self.sel else c, 2)); p.setBrush(c if z["ok"] else Qt.NoBrush)
            p.drawEllipse(q, 7 if i == self.sel else 5, 7 if i == self.sel else 5)
            p.setPen(QColor("#d7dce4"))
            if z["ok"] or i == self.sel:
                p.drawText(QPointF(q.x() + 9, q.y() - 6), "[" + " ".join(map(str, z["zone"])) + "]")
        if self.now:
            q = at(*self.now)
            p.setPen(QPen(QColor(BLUE), 2.5))
            p.drawLine(QPointF(q.x() - 8, q.y()), QPointF(q.x() + 8, q.y())); p.drawLine(QPointF(q.x(), q.y() - 8), QPointF(q.x(), q.y() + 8))
            p.drawText(QPointF(q.x() + 9, q.y() + 14), "now")
        p.end()
