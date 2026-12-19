"""The window. It proposes tilts and never moves a microscope."""
from __future__ import annotations

from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QHeaderView, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea, QSplitter, QTableWidget, QTableWidgetItem,
                               QTabWidget, QVBoxLayout, QWidget)

from kikuchialign.files.image_loader import EXTENSIONS, list_images
from kikuchialign.files.preprocessing import display_original

from . import engine as E
from .twin_tab import TwinTab
from .widgets import BLUE, GREEN, GREY, RED, STYLE, YELLOW, Number, Task, Viewer, ZoneMap, crystal_box

RESULTS = E.ROOT / "results"
FILTER = "Patterns (" + " ".join("*" + e for e in sorted(EXTENSIONS)) + ");;All files (*)"


def button(text, fn, name="", tip="", check=False):
    b = QPushButton(text, objectName=name, checkable=check)
    b.setToolTip(tip)
    b.clicked.connect(lambda on=False: fn(on) if check else fn())          # not *args: PySide would then leave out the state
    return b


def label(text="", name="", wrap=True):
    q = QLabel(text, objectName=name, wordWrap=wrap)
    q.setTextInteractionFlags(Qt.TextSelectableByMouse)
    return q


def clear(lay):
    while lay.count():
        w = lay.takeAt(0).widget()
        if w:
            w.hide()
            w.deleteLater()


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("KikuchiAlign")
        self.setStyleSheet(STYLE)
        self.setAcceptDrops(True)
        room = QGuiApplication.primaryScreen().availableGeometry()
        self.resize(min(1480, room.width() - 20), min(900, room.height() - 50))
        self.prefs = QSettings("KikuchiAlign", "KikuchiAlign")
        self.q = self.det = self.m = self.pick_pole = self.beam_hand = None
        self.enhanced, self.enhancing, self.tasks, self.turn, self.crystals = {}, set(), set(), 0, {}
        self.profiles = E.load_profiles()

        self.tabs = QTabWidget()
        self.tabs.addTab(self._align_tab(), "Align")
        self.zones = ZonesTab(self)
        self.tabs.addTab(self.zones, "Other zone axes")
        self.twin = TwinTab(self, button, label)
        self.tabs.addTab(self.twin, "Digital twin")
        self.tabs.currentChanged.connect(lambda _: self.zones.refresh())
        room = QWidget()
        lay = QVBoxLayout(room)
        lay.setContentsMargins(8, 8, 8, 4)
        lay.addWidget(self.tabs)
        self.setCentralWidget(room)
        self.statusBar().showMessage("Open a pattern, or drop one here.")
        self.refresh()
        last = self.prefs.value("dir")
        if last and Path(str(last)).is_dir():
            self.open_folder(Path(str(last)))

    # ---------------------------------------------------------------- layout
    def _left(self):
        box = QWidget()
        box.setMinimumWidth(300)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 8, 0)
        row = QHBoxLayout()
        row.addWidget(button("Open image", self.ask_image, "primary"))
        row.addWidget(button("Open folder", self.ask_folder))
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setMinimumHeight(90)
        self.list.currentItemChanged.connect(lambda c, _: c and self.load(c.data(Qt.UserRole)))
        lay.addWidget(self.list, 1)

        lay.addWidget(QLabel("Holder tilt when the pattern was taken", objectName="head"))
        self.f = {k: Number(k, "°", True, shown=True) for k in E.NAMES}             # only shown: they come from the file or its name
        g = QGridLayout()
        g.setVerticalSpacing(4)
        g.addWidget(self.f["alpha"], 0, 0, 1, 3); g.addWidget(self.f["beta"], 0, 3, 1, 3)
        lay.addLayout(g)
        self.hint = label("", "warn")
        self.suggest = button("", self.use_nearest, "suggest")
        lay.addWidget(self.hint)
        lay.addWidget(self.suggest)

        g = QGridLayout()                                          # only seen if the file does not say it
        self.f["kv"], self.f["scale"] = Number("Voltage", "kV", True), Number("Scale", "1/nm per px", True)
        g.addWidget(self.f["kv"], 0, 0); g.addWidget(self.f["scale"], 0, 1)
        lay.addLayout(g)
        for k, n in self.f.items():
            n.edited.connect(partial(self.edited, k))
            n.setVisible(k in E.NAMES)
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        self.crystal = crystal_box()
        self.own_crystal = self.crystal.currentText()
        self.crystal.currentIndexChanged.connect(self.crystal_changed)
        self.b_cif = button("Add CIF", self.ask_cif, tip="Adds your own crystal. The .cif file is copied into the folder crystals.")
        g.addWidget(QLabel("Crystal"), 1, 0); g.addWidget(self.crystal, 1, 1); g.addWidget(self.b_cif, 1, 2)
        lay.addLayout(g)
        return box

    def _align_tab(self):
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 8, 0, 0)
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._left())
        centre = QWidget()
        mid = QVBoxLayout(centre)
        mid.setContentsMargins(8, 0, 0, 0)
        row = QHBoxLayout()
        self.t_enh = button("Enhanced view", lambda _: self.draw_image(), check=True)
        self.t_bands = button("Bands", lambda _: self.draw_marks(), check=True)
        self.t_names = button("Band names", lambda _: self.draw_marks(), check=True)
        self.t_bands.setChecked(True)
        self.t_names.setChecked(True)
        self.b_beam = button("Set beam by hand", lambda on: self.start_pick("beam", on), check=True, tip="Then click the centre of the bright disk")
        self.b_pole = button("Set pole by hand", lambda on: self.start_pick("pole", on), check=True, tip="Then click where the bands cross")
        self.b_auto = button("Automatic", self.automatic, tip="Forget the points set by hand")
        for b in (self.t_enh, self.t_bands, self.t_names):
            row.addWidget(b)
        row.addStretch()
        for b in (self.b_beam, self.b_pole, self.b_auto):
            row.addWidget(b)
        mid.addLayout(row)
        self.view = Viewer()
        self.view.setAcceptDrops(False)
        self.view.clicked.connect(self.picked)
        mid.addWidget(self.view, 1)
        self.legend = QLabel(f'<span style="color:{BLUE}">＋ beam</span>&nbsp;&nbsp;&nbsp;<span style="color:{RED}">✕ zone-axis pole</span>&nbsp;&nbsp;&nbsp;'
                             f'<span style="color:{GREEN}">— bands used</span>&nbsp;&nbsp;&nbsp;<span style="color:{GREY}">— other bands</span>&nbsp;&nbsp;&nbsp;'
                             f'<span style="color:{YELLOW}">○ other crossings</span>')
        mid.addWidget(self.legend)
        split.addWidget(centre)
        split.setSizes([300, 900])
        split.setStretchFactor(1, 1)
        split.setChildrenCollapsible(False)
        lay.addWidget(split, 1)
        side = QWidget()
        side.setFixedWidth(375)
        sl = QVBoxLayout(side)
        sl.setContentsMargins(10, 0, 8, 0)
        area, inner = QScrollArea(widgetResizable=True), QWidget()
        self.out = QVBoxLayout(inner)
        self.out.setContentsMargins(0, 0, 4, 0)
        self.out.setAlignment(Qt.AlignTop)
        area.setWidget(inner)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sl.addWidget(area, 1)
        self.b_save = button("Save result", self.save, "primary", "Adds a line to results/log.csv and saves the marked picture")
        self.b_open = button("Open results folder", self.open_results)
        sl.addWidget(self.b_save)
        sl.addWidget(self.b_open)
        lay.addWidget(side)
        return w

    # ---------------------------------------------------------------- files
    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e):
        p = Path(e.mimeData().urls()[0].toLocalFile())
        self.open_folder(p) if p.is_dir() else self.add_cif(p) if p.suffix.lower() == ".cif" else self.load(p)

    def ask_image(self):
        f, _ = QFileDialog.getOpenFileName(self, "Open pattern", str(self.prefs.value("dir") or ""), FILTER)
        if f:
            self.prefs.setValue("dir", str(Path(f).parent))
            self.load(f)

    def ask_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Open folder", str(self.prefs.value("dir") or ""))
        if d:
            self.prefs.setValue("dir", d)
            self.open_folder(d)

    def ask_cif(self):
        f, _ = QFileDialog.getOpenFileName(self, "Add a crystal", str(self.prefs.value("cif_dir") or ""), "Crystal (*.cif)")
        if f:
            self.prefs.setValue("cif_dir", str(Path(f).parent))
            self.add_cif(f)

    def add_cif(self, f):
        """Reads the file in the background, then the crystal is in both lists and chosen."""
        name = Path(f).name
        self.b_cif.setEnabled(False)
        self.statusBar().showMessage(f"Reading {name} ...")

        def done(r):
            cr, remark = r
            self.b_cif.setEnabled(True)
            path = str(cr.path)
            self.crystals.setdefault(path, cr)
            for box in [self.crystal] + [self.twin.mat] * cr.is_cubic:
                if box.findData(path) < 0:
                    box.addItem(cr.name, path)
            self.crystal.setCurrentIndex(self.crystal.findData(path))
            self.statusBar().showMessage(f"{cr.name} added ({cr.sg.hm}). {remark}")

        def failed(text):
            self.b_cif.setEnabled(True)
            self.statusBar().showMessage("")
            QMessageBox.warning(self, "Cannot use this file", f"{name}\n\n{text}")
        self.run(lambda _: E.add_crystal(f), done, failed)

    def open_folder(self, d):
        self.list.blockSignals(True)
        self.list.clear()
        for f in list_images(d):
            n = f.name.lower()
            if "_enhanced" in n or (("haadf" in n or "scanning acquire" in n) and "flucam" not in n):
                continue                                     # earlier results and pictures of the specimen
            it = QListWidgetItem(str(f.relative_to(d)))
            it.setData(Qt.UserRole, str(f))
            it.setToolTip(str(f))
            self.list.addItem(it)
        self.list.setCurrentRow(-1)
        self.list.blockSignals(False)
        self.statusBar().showMessage(f"{self.list.count()} patterns in {d}")

    def load(self, path):
        try:
            q = E.load(path)
        except Exception as exc:
            QMessageBox.warning(self, "Cannot open file", str(exc))
            return
        self.q, self.det, self.m, self.pick_pole, self.beam_hand = q, None, None, None, None
        self.stop_pick()
        p = E.guess_profile(q, self.profiles)
        for k in E.NAMES:
            v = q.stage.get(k)
            self.f[k].set(v.value if v else None, v.source if v else " ")
        kv, sc = q.kv, q.per_px
        if kv is None and p:
            kv = E.Value(p["kv"], "assumed (FluCam)")
        if p and sc and sc.source != "from the file":
            sc = E.Value(p["per_px"], "from the camera")          # better than the 1 % of a scale bar
        self.f["kv"].set(kv.value if kv else None, kv.source if kv else " ", "{:.1f}")
        self.f["scale"].set(sc.value if sc else None, sc.source if sc else " ", "{:.5f}")
        self.f["kv"].setVisible(kv is None)
        self.f["scale"].setVisible(sc is None)
        made_of = str(q.pattern.metadata.get("kind", ""))          # a simulated image says which crystal it shows
        i = next((i for i in range(self.crystal.count()) if made_of == f"a {self.crystal.itemText(i)} simulation"), self.crystal.findText(self.own_crystal))
        self.crystal.blockSignals(True)
        self.crystal.setCurrentIndex(i)
        self.crystal.blockSignals(False)
        self.draw_image()
        self.statusBar().showMessage(str(q.path))
        self.start_detect()

    def use_nearest(self):
        for k, v in self.q.nearest["stage"].items():
            self.f[k].set(v, E.SCAN)
        self.measure()

    # ---------------------------------------------------------------- settings
    def profile(self):
        """The camera that fits width, scale and voltage of this image, or None."""
        q, k, kv = self.q, self.f["scale"].value(), self.f["kv"].value()
        if q is None or not k or not kv:
            return None
        if E.is_lacbed(q):
            return E.temview_profile(k, kv, q.pattern.shape)
        exact = q.per_px is not None and q.per_px.source == "from the file" and abs(k / q.per_px.value - 1) < 1e-4
        return next((p for p in self.profiles.values() if E.may_use(q, p) and q.pattern.shape[1] == p["shape"][1] and abs(kv - p["kv"]) < 1 and abs(k / p["per_px"] - 1) < (0.005 if exact else 0.03)), None)

    def get_crystal(self, f=None):
        f = f or self.crystal.currentData()
        if f and f not in self.crystals:
            self.crystals[f] = E.Crystal(f)
        return self.crystals.get(f)

    def crystal_changed(self, _):
        self.own_crystal = self.crystal.currentText()
        self.start_detect() if self.q is not None and E.is_lacbed(self.q) else self.measure()      # there the crystal helps to find the pole

    def limits(self):
        return E.limits_from(*self.zones.reach())

    def stage(self):
        return {k: self.f[k].value() for k in E.NAMES}

    def edited(self, k):
        self.start_detect() if k in ("kv", "scale") else self.measure()

    # ---------------------------------------------------------------- work
    def run(self, fn, done, failed=None, step=None):
        t = Task(fn)
        self.tasks.add(t)
        t.done.connect(lambda r: (self.tasks.discard(t), done(r)))
        t.failed.connect(lambda s: (self.tasks.discard(t), (failed or (lambda x: QMessageBox.warning(self, "This did not work", x)))(s)))
        if step:
            t.step.connect(step)
        t.thread.start()
        return t

    def start_detect(self):
        self.turn += 1
        self.det = self.m = None
        self.refresh()
        q, k, kv, p, n = self.q, self.f["scale"].value(), self.f["kv"].value(), self.profile(), self.turn
        if q is None or not k or not kv or q.pattern.is_diffraction is False or k <= 0 or not 1 <= kv <= 3000:
            self.draw_marks()
            return
        disk = p["disk_mrad"] / 1e3 / (E.wavelength_nm(kv) * k * q.bin) if p and p.get("disk_mrad") else None
        beam = None if self.beam_hand is None else q.from_image(self.beam_hand)
        self.statusBar().showMessage(f"Measuring {q.path.name} ...")

        def done(det):
            if n == self.turn:                                     # otherwise another image was opened meanwhile
                self.det = det
                self.statusBar().showMessage(str(q.path))
                self.measure()
                self.enhance()                                     # ready before the button is pressed

        def failed(text):
            if n == self.turn:
                self.statusBar().showMessage(f"{text} Set the beam by hand.")
                self.refresh(f"{text} Set the beam by hand.")
                self.draw_marks()
        crystal = self.get_crystal()

        def work(_):
            if crystal:
                crystal.band_planes(E.INV_D_MAX, E.MIN_F)              # kept in the crystal, so the window does not wait for it later
            return E.detect(q, disk, beam, crystal, k, kv)
        self.run(work, done, failed)

    def measure(self):
        if self.det is not None:
            pole = None if self.pick_pole is None else E.pole_at(self.det, self.q.from_image(self.pick_pole))
            try:
                self.m = E.measure(self.q, self.det, self.f["scale"].value(), self.f["kv"].value(), self.profile(), self.get_crystal(), self.stage(), self.limits(), pole)
            except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                self.m = None
                self.refresh(str(exc))
                return
        self.refresh()
        self.draw_marks()
        self.zones.refresh()

    # picking by hand
    def start_pick(self, what, on):
        (self.b_pole if what == "beam" else self.b_beam).setChecked(False)
        self.picking = what if on else None
        self.view.pick(on)

    def stop_pick(self):
        self.picking = None
        self.b_beam.setChecked(False); self.b_pole.setChecked(False)
        self.view.pick(False)

    def picked(self, x, y):
        what = self.picking
        self.stop_pick()
        if self.q is None:
            return
        if what == "beam":
            self.beam_hand = np.array([x, y])
            self.start_detect()
        else:
            self.pick_pole = np.array([x, y])
            self.measure()

    def automatic(self):
        self.pick_pole = None
        if self.beam_hand is not None or self.det is None:
            self.beam_hand = None
            self.start_detect()
        else:
            self.measure()

    # ---------------------------------------------------------------- drawing
    def draw_image(self):
        if self.q is None:
            return
        a = self.q.pattern.data
        if self.t_enh.isChecked():
            img = self.enhanced.get(self.q.path)
            if img is not None:
                self.view.show_image(img, a.shape)
                return
            self.enhance()
            self.statusBar().showMessage("Enhancing ... the picture changes when it is ready.")
        self.view.show_image(display_original(a), a.shape)

    def enhance(self):
        """In the background, once per image. The last 30 pictures are kept."""
        q = self.q
        if q.path in self.enhanced or q.path in self.enhancing:
            return
        self.enhancing.add(q.path)
        center = q.to_image(self.det.beam) if self.det is not None else None

        def work(_):
            from kikuchialign.files.enhancer import Look, Prepared, render
            look = Look()
            return render(Prepared(q.pattern.data, q.pattern.annotation_rows, look.background, look.smoothing, center), look)

        def done(img):
            self.enhancing.discard(q.path)
            self.enhanced[q.path] = img
            while len(self.enhanced) > 30:
                self.enhanced.pop(next(iter(self.enhanced)))
            if self.q is q and self.t_enh.isChecked():
                self.draw_image()
                self.statusBar().showMessage(str(q.path))

        def failed(text):
            self.enhancing.discard(q.path)
            if self.q is q and self.t_enh.isChecked():
                self.statusBar().showMessage(f"Cannot enhance this image: {text}")
        self.run(work, done, failed)

    def draw_marks(self):
        v = self.view
        v.clear_marks()
        if self.q is None or self.det is None:
            v.include(None)
            return
        im, det, m = self.q.to_image, self.det, self.m
        pole = m.pole if m else None
        v.include(None if pole is None else im(pole.xy + det.beam))
        h, w = self.q.img.shape
        used = {id(b) for b in pole.bands} if pole else set()
        if self.t_bands.isChecked() or self.t_names.isChecked():
            for b in det.bands:
                ends = _clip(b, det.beam, w, h)
                if ends is not None and self.t_bands.isChecked():
                    v.line(im(ends[0]), im(ends[1]), GREEN if id(b) in used else GREY, 1.6 if id(b) in used else 1, 190 if id(b) in used else 110)
        if pole is not None:
            if self.t_names.isChecked():
                c, spots = pole.xy + det.beam, [pole.xy + det.beam]
                for b, hkl in zip(pole.bands, m.hkl):
                    if hkl is None:
                        continue
                    u = np.array([-np.sin(b.theta), np.cos(b.theta)])
                    P = [c + g * r * u for r in range(int(0.27 * w), int(1.2 * w), 10) for g in (1, -1)]
                    P = [p for p in P if 24 < p[0] < w - 24 and 12 < p[1] < h - 12]
                    if P:
                        gap = lambda p: min(max(abs(p[0] - s[0]) / 2.4, abs(p[1] - s[1])) for s in spots)
                        p = next((p for p in P if gap(p) > 22 * w / 512), max(P, key=gap))
                        spots.append(p)
                        v.text(im(p), E.hkl_text(hkl))
            for o in det.poles:
                if np.hypot(*(o.xy - pole.xy)) > 6:
                    v.ring(im(o.xy + det.beam), YELLOW)
            v.line(im(det.beam), im(pole.xy + det.beam), "#ffffff", 1.4, 200, True)
            v.mark(im(pole.xy + det.beam), RED, True)
        v.mark(im(det.beam), BLUE)

    def refresh(self, problem=""):
        q, m = self.q, self.m
        st = self.stage()
        need = q is not None and (st["alpha"] is None or st["beta"] is None)
        near = q.nearest if q else None
        for k in E.NAMES:
            self.f[k].box.setPlaceholderText("" if q is None else "not in the file")
        self.suggest.setVisible(bool(near and need))
        if near:
            self.suggest.setText(f"Use alpha and beta of a scanning image\nsaved {E.gap_text(near['gap_s'])} (if the stage was still)")
            self.suggest.setToolTip(near["file"])
        self.hint.setText("No alpha and beta in this file or its name." if need and q.pattern.is_diffraction is not False else "")
        self.hint.setVisible(bool(self.hint.text()))
        clear(self.out)
        add = lambda t, n="": self.out.addWidget(label(t, n))
        ready = bool(m and m.pole is not None)
        self.b_save.setEnabled(ready)
        for b in (self.b_beam, self.b_pole, self.b_auto):
            b.setEnabled(self.q is not None)
        if q is None:
            add("How to use it", "head")
            add("1. Open a Kikuchi or CBED pattern.\n2. Check alpha and beta on the left. They are read from the file or its name.\n3. Read the tilt that brings the zone axis onto the beam.")
            add("The program only calculates. You move the stage yourself.", "muted")
            return
        for n in q.notes:
            add(n, "warn")
        if "simulation" in q.pattern.metadata.get("kind", ""):
            add("Simulated image (TEM-view, large-angle CBED), not a measurement." if E.is_lacbed(q) else "Simulated image, not a measurement.", "muted")
        if q.pattern.is_diffraction is False:
            add("Open a Kikuchi or CBED pattern instead.")
            return
        if not self.f["scale"].value() or not self.f["kv"].value():
            add("This file does not store the scale or the voltage. Type them on the left. The angles need both.", "warn")
            return
        if problem:
            add(problem, "warn")
            return
        if self.det is None or m is None:
            add("Measuring ...", "muted")
            return
        if m.pole is None:
            add(m.problem, "warn")
            return
        cr = self.get_crystal()
        if m.problem:
            add(m.problem, "warn")
        if m.cases:
            add("To bring the zone axis onto the beam, set", "head") if not need else add("This file has no alpha and beta, so only the total angle is known. Next time write them in the file name when you save, for example FluCam -526 +288 for −5.26° and +2.88°.", "warn")
        if len(m.cases) == 2 and not need:
            add("Two answers, because this camera was calibrated without changing beta. One of them is right.", "warn")
        for i, c in enumerate(m.cases):
            if not need:
                self.out.addWidget(self._card(c, i, len(m.cases), st))
        if not m.cases:
            add(f"The camera of this image is not known ({self.f['kv'].value():g} kV, {self.f['scale'].value():.4f} 1/nm per px), so the total angle cannot be split into alpha and beta.", "warn")
        elif len(m.cases) == 2 and not need:
            add("To decide: set the first one, bring the same spot back under the beam and take a new pattern. If the zone axis is on the beam, the first one was right. If it is still several degrees away, use the second one.", "muted")
        d = m.pole.displacement * q.bin
        add("Measured", "head")
        h, w = q.img.shape
        x, y = m.pole.xy + self.det.beam
        if not (0 <= x < w and 0 <= y < h):
            add("The zone axis lies outside the picture.", "muted")
        z = E.zone_name(m.cases[0].zone[0] if m.cases and m.cases[0].zone else m.zone, cr) if cr else "choose a crystal"
        add(f"Pole from the beam: {np.hypot(*d):.1f} px ({d[0]:+.1f} right, {d[1]:+.1f} up)\nAngle to the beam: {m.total:.2f}°"
            f"\nZone axis: {z}" + (f", assuming {cr.name}" if cr and z != "not identified" else "") + f"\nBands through the pole: {len(m.pole.bands)}\nQuality: {_grade(m)}" + (" (pole set by hand)" if m.by_hand else ""))
        if cr and m.score:
            add(f"Bands ({cr.name})", "head")
            bl = E.band_list(m, cr)
            cell = "<td style='padding-right:16px'>{}</td>"
            rows = [("Plane (h k l)", "d (Å)", "Direction in image")] + [(E.hkl_text(r["hkl"]), f"{r['d']:.2f}" if r["d"] else "", f"{r['angle']:.0f}°") for r in bl if r["hkl"]]
            add("<table cellspacing='0'>" + "".join("<tr>" + "".join(cell.format(c) for c in r) + "</tr>" for r in rows) + "</table>")
            n = sum(r["hkl"] is None for r in bl)
            add("Direction: 0° points right, counter-clockwise." + (f" {n} more bands pass through the pole but have no name." if n else ""), "muted")
        near = [np.hypot(*(o.xy - m.pole.xy)) for o in self.det.poles if 6 < np.hypot(*(o.xy - m.pole.xy)) < 25]
        if near:
            add(f"Another crossing lies only {m.total / max(np.hypot(*d) / q.bin, 1e-9) * min(near):.1f}° away, so the pole may be off by that much." if np.hypot(*d) > 5 else "Another crossing lies close to the pole.", "warn")
        if cr and z != "not identified":
            add("Other crystals with the same lattice type fit equally well.", "muted")

    def _card(self, c, i, n, st):
        f = QFrame(objectName="card" if i == 0 else "card2")
        lay = QVBoxLayout(f)
        lay.setSpacing(3)
        p = self.profile()
        if n == 2:
            fav = p.get("favoured_mirrored")
            lay.addWidget(label(c.label + ("" if fav is None else " (more likely, not proven)" if c.camera.mirrored == fav else " (less likely)"), "head"))
        r = c.result
        if r.status == "ok":
            a, b = np.degrees([r.alpha, r.beta])
            lay.addWidget(label(f"α {a:+.2f}°   β {b:+.2f}°".replace("-", "−"), "big"))
            lay.addWidget(label(f"This image is off the zone axis by α {st['alpha'] - a:+.2f}°, β {st['beta'] - b:+.2f}°.\n"
                                f"Change α by {a - st['alpha']:+.2f}° and β by {b - st['beta']:+.2f}°. Error about ±{max(c.sigma):.2f}°.".replace("-", "−")))
            if self.twin.is_current(self.q.path):
                lay.addWidget(button("Move the twin here", partial(self.twin.move, a, b, True), tip="Tilts the virtual holder and takes the next image"))
        else:
            lay.addWidget(label("Out of reach", "big"))
            lay.addWidget(label(r.note, "warn"))
            if np.isfinite(r.alpha):
                lay.addWidget(label("It would need α {:+.1f}°, β {:+.1f}°.".format(*np.degrees([r.alpha, r.beta]))))
        return f

    # ---------------------------------------------------------------- saving
    def save(self):
        q, m, st, cr = self.q, self.m, self.stage(), self.get_crystal()
        now, d = datetime.now(), m.pole.displacement * q.bin
        base = dict(saved=now.isoformat(" ", "seconds"), file=str(q.path), alpha_deg=st["alpha"], beta_deg=st["beta"], kv=self.f["kv"].value(),
                    scale_inv_nm_per_px=self.f["scale"].value(), camera=(self.profile() or {}).get("name", "unknown"), crystal=self.crystal.currentText(), pole_right_px=round(d[0], 2),
                    pole_up_px=round(d[1], 2), quality=round(m.quality, 3), total_deg=round(m.total, 3))
        base["bands"] = "; ".join(E.hkl_text(r["hkl"]).replace("−", "-") for r in E.band_list(m, cr)) if cr and m.score else ""
        rows = []
        for c in m.cases or [None]:
            r = dict(base)
            if c is not None:
                r.update(case=c.label, total_deg=round(c.total, 3), zone=E.zone_name(c.zone[0], cr) if c.zone else "")
                if c.result is not None and c.result.status == "ok":
                    r.update(set_alpha_deg=round(float(np.degrees(c.result.alpha)), 3), set_beta_deg=round(float(np.degrees(c.result.beta)), 3),
                             sigma_alpha_deg=round(float(c.sigma[0]), 3), sigma_beta_deg=round(float(c.sigma[1]), 3))
            rows.append(r)
        try:
            E.append_log(rows, RESULTS / "log.csv")
            png = RESULTS / f"{now:%Y%m%d_%H%M%S}_{''.join(ch if ch.isalnum() or ch in '+-._' else '_' for ch in q.path.stem)[:80]}.png"
            if not self.view.grab().save(str(png)):
                raise OSError(f"Could not write {png}")
        except PermissionError:
            QMessageBox.warning(self, "Could not save", "results/log.csv is open in another program, for example Excel. Close it and try again.")
            return
        except OSError as exc:
            QMessageBox.warning(self, "Could not save", str(exc))
            return
        self.statusBar().showMessage(f"Saved to {RESULTS}")

    def open_results(self):
        RESULTS.mkdir(exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(RESULTS)))

    def closeEvent(self, e):
        for t in list(self.tasks):
            t.cancel.set()
            t.blockSignals(True)
        super().closeEvent(e)


def _clip(b, beam, w, h):
    """The part of a band's centre line inside the image."""
    c, s = np.cos(b.theta), np.sin(b.theta)
    p, u, lo, hi = beam + b.rho * np.array([c, s]), np.array([-s, c]), -1e9, 1e9
    for k, n in ((0, w), (1, h)):
        if abs(u[k]) < 1e-9:
            if not 0 <= p[k] <= n:
                return None
            continue
        a = sorted(((0 - p[k]) / u[k], (n - 1 - p[k]) / u[k]))
        lo, hi = max(lo, a[0]), min(hi, a[1])
    return None if lo >= hi else (p + lo * u, p + hi * u)


def _grade(m):
    return "good" if m.quality >= 0.5 and m.pole.confidence >= 0.6 else "fair, check the red ✕" if m.quality >= E.MIN_QUALITY else "poor, check the red ✕"


def item(text, edit=False, right=True):
    it = QTableWidgetItem(text)
    it.setTextAlignment((Qt.AlignRight if right else Qt.AlignLeft) | Qt.AlignVCenter)
    if not edit:
        it.setFlags(it.flags() & ~Qt.ItemIsEditable)
    return it


# ==================================================================== other zones
class ZonesTab(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win, self.rows = win, []
        lay = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Go to zone axis"))
        self.zone = QComboBox(editable=True)
        self.zone.addItems(["1 1 1", "0 0 1", "0 1 1", "2 1 1", "0 1 2", "0 1 3", "1 1 3", "1 2 3"])
        self.zone.setMinimumWidth(110)
        self.zone.setToolTip("Three whole numbers with spaces, for example -1 1 2")
        self.zone.currentTextChanged.connect(lambda _: self.refresh())
        row.addWidget(self.zone)
        self.eq = QCheckBox("with equivalent axes", checked=True)
        self.eq.toggled.connect(lambda _: self.refresh())
        row.addWidget(self.eq)
        self.case = QComboBox()
        self.case.setMinimumWidth(190)
        self.case.currentIndexChanged.connect(lambda _: self.refresh(False))
        row.addWidget(self.case)
        row.addStretch()
        row.addWidget(QLabel("Holder limits"))
        self.lim = {}
        for k, s in zip(E.NAMES, "αβ"):
            try:
                v = float(win.prefs.value(f"limit_{k}", E.HOLDER))
            except (TypeError, ValueError):
                v = E.HOLDER
            b = QDoubleSpinBox(minimum=1, maximum=80, decimals=1, singleStep=1, value=v, prefix=f"{s} ±", suffix="°")
            b.setToolTip("How far your holder can tilt to each side. Also used in the Align tab.")
            b.valueChanged.connect(lambda v, k=k: self.limit_changed(k, v))
            self.lim[k] = b
            row.addWidget(b)
        self.later = QTimer(self, singleShot=True, interval=300)          # the answer in the Align tab, once the arrows are released
        self.later.timeout.connect(lambda: win.measure())
        lay.addLayout(row)
        self.info = label("", "warn")
        lay.addWidget(self.info)
        split = QSplitter(Qt.Horizontal)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Zone axis", "Away now", "Set α to", "Set β to", "Change α", "Change β"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.itemSelectionChanged.connect(self.selected)
        self.map = ZoneMap()
        split.addWidget(self.table); split.addWidget(self.map)
        split.setSizes([600, 520])
        lay.addWidget(split, 1)
        lay.addWidget(label("The box shows the holder limits. Set them for your holder at the top right. Green: within reach. Grey: out of reach. For a large move, stop on the way, take a new pattern and correct.", "muted"))

    def reach(self):
        return tuple(self.lim[k].value() for k in E.NAMES)

    def limit_changed(self, k, v):
        self.win.prefs.setValue(f"limit_{k}", v)
        self.refresh()
        self.later.start()

    def refresh(self, refill=True):
        if self.win.tabs.currentWidget() is not self:
            return
        m, st = self.win.m, self.win.stage()
        cases = m.cases if m else []
        if refill:
            old = max(0, self.case.currentIndex())
            self.case.blockSignals(True)
            self.case.clear()
            self.case.addItems([c.label for c in cases if c.label])
            self.case.setCurrentIndex(min(old, self.case.count() - 1))
            self.case.blockSignals(False)
        self.case.setVisible(len(cases) == 2)
        self.rows, text = [], ""
        try:
            uvw = tuple(int(v) for v in self.zone.currentText().replace(",", " ").split())
        except ValueError:
            uvw = ()
        cr, i = self.win.get_crystal(), max(0, self.case.currentIndex())
        if not cases:
            text = ("Open a pattern in the Align tab first." if self.win.q is None else
                    "No zone axis was found in this image." if m is None or m.pole is None else
                    "The camera of this image is not known, so alpha and beta cannot be calculated.")
        elif cr is None:
            text = "Choose the crystal in the Align tab."
        elif st["alpha"] is None or st["beta"] is None:
            text = "This image has no alpha and beta in the file or its name, so the settings cannot be calculated."
        elif cases[i].R is None:
            text = "The bands could not be indexed with this crystal, so the rotation around the pole is unknown."
        elif len(uvw) != 3 or not any(uvw):
            text = "Type three whole numbers, for example 1 1 2."
        else:
            self.rows = E.other_zones(cases[i], cr, uvw, st, self.win.limits())
            if not self.eq.isChecked():
                self.rows = [r for r in self.rows if tuple(r["zone"]) in (uvw, tuple(-v for v in uvw))]
            self.rows = _one_per_axis(self.rows)
            if len(cases) == 2:
                text = "The mirror of this camera is not decided. The settings differ between the two cases, so first find out on the Align tab which one is right."
        self.info.setText(text)
        self.info.setVisible(bool(text))
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.rows))
        for r, z in enumerate(self.rows):
            ok = np.isfinite(z["alpha"])
            t = ["[" + " ".join(map(str, z["zone"])) + "]", f"{z['away']:.1f}°"] + ([f"{z['alpha']:+.2f}°", f"{z['beta']:+.2f}°", f"{z['alpha'] - st['alpha']:+.2f}°", f"{z['beta'] - st['beta']:+.2f}°"] if ok else ["–"] * 4)
            for c, s in enumerate(t):
                it = item(s)
                if not z["ok"]:
                    it.setForeground(Qt.gray)
                    it.setToolTip(z["why"])
                self.table.setItem(r, c, it)
        self.table.blockSignals(False)
        self.selected()

    def selected(self):
        st, i = self.win.stage(), self.table.currentRow()
        now = (st["alpha"], st["beta"]) if st["alpha"] is not None and st["beta"] is not None else None
        self.map.set(self.rows, now, self.reach(), i if i >= 0 else None)


def _one_per_axis(rows):
    """[uvw] and [-u-v-w] are the same axis. Keep the sense that points towards the beam."""
    out = []
    for r in sorted(rows, key=lambda r: (not r["ok"], r["away"])):
        if tuple(-v for v in r["zone"]) not in {tuple(o["zone"]) for o in out}:
            out.append(r)
    return out
