"""Tab "Digital twin": make images with a hidden tilt, find the angles in the Align tab, compare with the truth."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPlainTextEdit, QSpinBox, QVBoxLayout, QWidget

from kikuchialign.files.preprocessing import display_original

from . import engine as E
from . import twin as T
from .widgets import Number, Viewer, crystal_box


class TwinTab(QWidget):
    def __init__(self, win, button, label):
        super().__init__()
        self.win, self.twin, self.last, self.task = win, None, None, None
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 8, 0, 0)
        self.view = Viewer()
        lay.addWidget(self.view, 1)
        side = QWidget()
        side.setFixedWidth(375)
        s = QVBoxLayout(side)
        s.setContentsMargins(10, 0, 8, 0)
        head = lambda t: s.addWidget(QLabel(t, objectName="head"))

        head("Patterns from")
        self.kind = QComboBox()
        self.kind.addItems(["TEM-view (large-angle CBED)", "Our simulation (like the FluCam)"])
        self.kind.currentIndexChanged.connect(lambda _: self.kind_changed())
        s.addWidget(self.kind)
        head("1. Put a lamella in the virtual holder")
        g = QGridLayout()
        g.setColumnStretch(1, 1)
        self.mat = crystal_box(cubic=True)
        g.addWidget(QLabel("Crystal"), 0, 0); g.addWidget(self.mat, 0, 1)
        self.b_new = button("New lamella", self.new, "primary", "Random hidden orientation. The first image is taken at once.")
        self.off = QDoubleSpinBox(minimum=0.5, maximum=10, decimals=1, singleStep=0.5, value=4, suffix="°")
        g.addWidget(QLabel("Start off axis by"), 1, 0); g.addWidget(self.off, 1, 1)
        s.addLayout(g)
        self.far = label("Above about 6° a TEM-view image may show too little to find the angles.", "muted")
        s.addWidget(self.far)
        s.addWidget(self.b_new)
        self.mirrored = QCheckBox("Camera mirrored (second answer is right)")
        s.addWidget(self.mirrored)

        head("2. Find the angles")
        self.b_align = button("Open this image in Align", self.open_align, tip="Alpha and beta are read from the file name, as with a real image")
        s.addWidget(self.b_align)
        s.addWidget(label("There, press 'Move the twin here' under an answer. The twin tilts and takes the next image.", "muted"))

        head("Or move it yourself")
        g = QGridLayout()
        self.a, self.b = Number("alpha", "°", True), Number("beta", "°", True)
        self.b_move = button("Tilt and take image", self.move_by_hand)
        g.addWidget(self.a, 0, 0); g.addWidget(self.b, 0, 1); g.addWidget(self.b_move, 0, 2, Qt.AlignVCenter)
        s.addLayout(g)

        head("Automatic")
        row = QHBoxLayout()
        self.b_run = button("Run to the zone axis", self.run, tip="Closed loop: image, angles, tilt, until the pole is on the beam")
        self.b_stop = button("Stop", lambda: self.task and self.task.cancel.set())
        row.addWidget(self.b_run, 1); row.addWidget(self.b_stop)
        s.addLayout(row)
        row = QHBoxLayout()
        self.number = QSpinBox(minimum=2, maximum=50, value=10)
        self.b_series = button("Make a series of images", self.series, tip="The same lamella at different known tilts. The files appear in the list of the Align tab.")
        row.addWidget(self.b_series, 1); row.addWidget(self.number)
        s.addLayout(row)

        self.log = QPlainTextEdit(readOnly=True)
        s.addWidget(self.log, 1)
        row = QHBoxLayout()
        self.b_truth = button("Show the true answer", self.truth)
        self.b_folder = button("Open image folder", self.open_folder)
        row.addWidget(self.b_truth); row.addWidget(self.b_folder)
        s.addLayout(row)
        self.credit = label("", "muted")
        s.addWidget(self.credit)
        lay.addWidget(side)
        self.kind_changed()
        self.state()

    # ---------------------------------------------------------------- helpers
    def say(self, t):
        self.log.appendPlainText(t.replace("-", "−") if "°" in t else t)

    def temview(self):
        return self.kind.currentIndex() == 0

    def kind_changed(self):
        tv = self.temview()
        self.off.setValue(2 if tv else 4)
        self.mirrored.setVisible(not tv)
        self.far.setVisible(tv)
        self.credit.setText("Simulated with TEM-view by Roberto dos Reis (noncommercial use, doi.org/10.5281/zenodo.24124292). LACBED, not Kikuchi. Not a real microscope." if tv else
                            "Simulated images: band geometry is right, brightness is simplified. Not a real microscope.")
        self.state()

    def state(self):
        busy, ready = self.task is not None, self.twin is not None
        for b in (self.b_align, self.b_move, self.b_run, self.b_series, self.b_truth, self.b_folder):
            b.setEnabled(ready and not busy)
        self.b_new.setEnabled(not busy)
        self.kind.setEnabled(not busy)
        self.b_stop.setEnabled(busy)

    def start(self, fn, done):
        def step(r):
            text, f = r
            if f is not None:
                self.show_file(f)
            if text:
                self.say(text)

        def end(r):
            self.task = None
            self.state()
            done(r)

        def bad(text):
            self.task = None
            self.state()
            self.say(text)
        self.task = self.win.run(fn, end, bad, step)
        self.state()

    def show_file(self, f):
        a = E.load(f).pattern.data
        self.view.show_image(display_original(a), a.shape)
        self.last = f
        al, be = np.degrees(self.twin.stage())
        self.a.set(round(al, 2), "now", "{:.2f}"); self.b.set(round(be, 2), "now", "{:.2f}")

    def crystal(self):
        return self.win.get_crystal(self.mat.currentData())

    # ---------------------------------------------------------------- actions
    def new(self):
        self.log.clear()
        if self.temview():
            self.twin = T.TemViewTwin(self.crystal(), off_axis=self.off.value())
        else:
            self.twin = T.Twin(self.crystal(), next(p for p in self.win.profiles.values() if not p.get("simulation")), self.off.value(), self.mirrored.isChecked())
        self.last = None
        self.say(f"New {self.twin.crystal.name} lamella. Its true tilt is hidden.")
        self.take(lambda f: None)

    def take(self, done):
        def after(f):
            self.show_file(f)
            a, b = np.degrees(self.twin.stage())
            self.say(f"Image {self.twin.n} taken at α {a:+.2f}°, β {b:+.2f}°")
            done(f)
        self.start(lambda _: self.twin.save(), after)

    def open_align(self):
        if self.last is None:
            return
        self.win.load(self.last)
        self.win.tabs.setCurrentIndex(0)

    def is_current(self, path):
        return self.twin is not None and self.last == path and self.task is None

    def move_by_hand(self):
        a, b = self.a.value(), self.b.value()
        if a is None or b is None:
            self.say("Type alpha and beta first.")
            return
        self.move(a, b)

    def move(self, a, b, align=False):
        try:
            self.twin.go(a, b)
        except ValueError as exc:
            QMessageBox.information(self, "Digital twin", str(exc))
            return
        self.take(lambda f: self.open_align() if align else None)

    def run(self):
        self.say("Automatic run:")
        self.start(lambda t: T.run_loop(self.twin, lambda text, f: t.step.emit((text, f)), t.cancel.is_set), lambda r: None)

    def series(self):
        n = self.number.value()

        def work(t):
            return T.series(self.twin, n, t.cancel.is_set, lambda k, f: t.step.emit(("", f)))

        def done(out):
            self.say(f"{len(out)} images made. They are in the list of the Align tab; click one to find its angles.")
            self.win.open_folder(self.twin.folder)
        self.start(work, done)

    def truth(self):
        t = self.twin.truth()
        self.say(f"TRUE ANSWER: zone axis at α {t['on_axis_alpha']:+.2f}°, β {t['on_axis_beta']:+.2f}°. Now {t['off_axis']:.2f}° off axis.")

    def open_folder(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.twin.folder)))
