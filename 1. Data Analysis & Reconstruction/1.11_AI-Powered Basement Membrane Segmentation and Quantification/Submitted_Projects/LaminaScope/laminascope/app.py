"""The LaminaScope window: open a micrograph, mark or correct the basal lamina, measure, review, export."""
from __future__ import annotations

import json
import os
import queue
import threading
import tkinter as tk
import traceback
from dataclasses import replace
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk
from scipy.spatial import cKDTree

from . import __version__, detect
from .analysis import FLAG_COLOR, FLAG_KINDS, FLAG_LABEL, analyse
from .batch import Dataset, analyse_folder, export_dataset, organ_text
from .chat import LiteraturePanel, suggestions
from .config import ORGANS, Params
from .discover import discover, window_groups
from .explain import EXPERIMENTAL_NOTE, FLAG_EXPLAIN, GLOSSARY, explain_flag, metric_table, trust_notes
from .export import DISCLAIMER, export_all
from .io import EMImage, list_stack, load_image, load_stack
from .render import CLUSTER_COLORS, draw_overlay, ramp, thickness_range
from .ribbon import LINE, NONE
from .segment import mask_agreement, refined_mask
from .volume import analyse_stack

LOOKS = {"Decide automatically": "auto", "Grey band between cell membranes (TEM)": "between_lines",
         "Single dark band (SBF-SEM)": "dark_band"}
EDGE_CLARITY = {"Lenient": 2.2, "Normal": 2.8, "Strict": 3.6}
THICK_THIN = {"Sensitive (1.3 x / 0.75 x)": (1.3, 0.75), "Normal (1.5 x / 0.6 x)": (1.5, 0.6), "Only large changes (2 x / 0.5 x)": (2.0, 0.5)}
DETECT_LEVELS = {"Only the surest": (0.93, True), "Normal": (0.85, True), "More": (0.7, True), "Everything it sees": (0.5, False)}
EDGE_WORD = {LINE: "a dark cell-membrane line", 2: "a step to brighter ground", NONE: "no clear edge"}


def _hex(rgb):
    return "#%02x%02x%02x" % tuple(int(c) for c in rgb)


PATTERN_COLUMNS = [("thickness_nm", "thickness", lambda v: f"{v:.0f} nm"),
                   ("thickness_cv", "unevenness", lambda v: f"{100 * v:.0f} %"),
                   ("abs_curvature", "curvature", lambda v: f"{v:.2f} rad/µm"),
                   ("tortuosity", "tortuosity", lambda v: f"{v:.2f}"),
                   ("layers", "layers", lambda v: f"{v:.1f}"),
                   ("band_contrast", "band darkness", lambda v: f"{v:.0f}")]


def _deviation_colour(z):
    """Robust z of a group median -> (cell fill, text colour): blue lower, white same, red higher."""
    t = 0.85 * min(abs(z) / 2.0, 1.0)
    base = (215, 48, 39) if z > 0 else (69, 117, 180)
    rgb = [255 * (1 - t) + b * t for b in base]
    return _hex(rgb), "#ffffff" if t > 0.55 else "#222222"


def _f(v, unit="", nd=0):
    return "n/a" if v is None or not np.isfinite(v) else f"{v:.{nd}f}{unit}"


TEXT_DARK = {"bg": "black", "fg": "#f2f2f2", "insertbackground": "white", "highlightthickness": 0,
             "selectbackground": "#2f4f8f", "selectforeground": "white"}


def _dark_style(root):
    """Black tables everywhere; aqua honours these colours for Treeview rows and the empty area below them."""
    st = ttk.Style(root)
    st.configure("Treeview", background="black", fieldbackground="black", foreground="#f2f2f2")
    st.map("Treeview", background=[("selected", "#2f4f8f")], foreground=[("selected", "white")])


class Tooltip:
    def __init__(self, widget):
        self.widget, self.win, self.text = widget, None, None

    def show(self, text: str, x: int, y: int):
        if self.win is None:
            self.win = tk.Toplevel(self.widget)
            self.win.wm_overrideredirect(True)
            self.win.wm_attributes("-topmost", True)
            self.label = tk.Label(self.win, justify="left", wraplength=300, bg="#1e1e22", fg="#f2f2f2",
                                  font=("Helvetica", 12), padx=8, pady=5, highlightthickness=1,
                                  highlightbackground="#555")
            self.label.pack()
        if text != self.text:
            self.label.configure(text=text)
            self.text = text
        self.win.wm_geometry(f"+{x}+{y}")
        self.win.deiconify()

    def hide(self):
        if self.win is not None:
            self.win.withdraw()
        self.text = None


class App:
    def __init__(self, root: tk.Tk, open_path: str | None = None, auto: bool = False, selfcheck: str | None = None,
                 demo: str | None = None):
        self.root = root
        self._selfcheck = selfcheck
        self._demo = demo
        root.title(f"LaminaScope {__version__}: basal lamina measurement (research use only)")
        root.geometry("1500x920")
        self.params = Params()
        self.images: list[EMImage] = []
        self.cur = 0
        self.masks: dict[int, np.ndarray] = {}
        self.mask_source: dict[int, str] = {}
        self.results: dict = {}
        self.volume = None
        self.discovery = None
        self.dataset = Dataset()
        self.reviewed: dict = {}                 # (slice, flag id) -> "accepted" / "rejected"
        self.selected_flag = None
        self.site = None                         # (path id, point index) whose cross-section is shown
        self.view = [0.0, 0.0, 1.0]              # image x, y at the canvas origin; screen pixels per image pixel
        self.detector = None
        self.busy = False
        self.q: queue.Queue = queue.Queue()
        self._drag = None
        self._redraw_pending = False
        self._photo = None
        self._auto = auto
        self._undo: list = []
        self._kd = None
        self._seg: dict = {}
        self._thumbs: list = []
        self.last_export: dict = {}
        self.last_pdf: dict = {}
        self._pending_reviewed: dict = {}
        self._restoring = False
        self._dirty: set = set()               # slices whose yellow band changed since they were measured
        try:
            self.detector = detect.load_default()
        except Exception:
            self.detector = None
        self.detector_note = detect.training_summary()
        root.configure(bg="black")
        _dark_style(root)
        self._build()
        root.after(60, self._poll)
        if demo and open_path:
            from .demo import Demo
            Demo(self, open_path, demo).start()
        elif open_path:
            root.after(200, lambda: self.open_path(open_path))

    # ------------------------------------------------------------------------------------- layout
    def _build(self):
        r = self.root
        bold = ("Helvetica", 12, "bold")
        # Three rows, in the order of use. Each is kept narrower than a 1280-pixel screen (checked in the self-check).
        bar = ttk.Frame(r, padding=(8, 6, 8, 1))
        bar.pack(fill="x")
        ttk.Label(bar, text="1 Open", font=bold).pack(side="left")
        ttk.Button(bar, text="Image…", command=self.open_image).pack(side="left", padx=(4, 0))
        ttk.Button(bar, text="Stack folder…", command=self.open_stack).pack(side="left", padx=(2, 0))
        ttk.Button(bar, text="Saved work…", command=self.open_work).pack(side="left", padx=(2, 10))
        ttk.Label(bar, text="Organ").pack(side="left")
        self.organ = tk.StringVar(value=ORGANS[0])
        ttk.Combobox(bar, textvariable=self.organ, values=ORGANS, width=14).pack(side="left", padx=(3, 6))
        ttk.Label(bar, text="Sample").pack(side="left")
        self.sample = tk.StringVar()
        ttk.Entry(bar, textvariable=self.sample, width=8).pack(side="left", padx=(3, 6))
        ttk.Label(bar, text="nm per pixel").pack(side="left")
        self.px_var = tk.StringVar()
        ttk.Entry(bar, textvariable=self.px_var, width=6).pack(side="left", padx=(3, 6))
        self.btn_chat = ttk.Button(bar, text="Show literature", command=self.toggle_chat)
        self.btn_chat.pack(side="right")
        ttk.Button(bar, text="Settings…", command=self.settings).pack(side="right", padx=2)

        bar2 = ttk.Frame(r, padding=(8, 1, 8, 1))
        bar2.pack(fill="x")
        ttk.Label(bar2, text="2 Mark", font=bold).pack(side="left")
        ttk.Button(bar2, text="Annotation from file", command=self.use_annotation).pack(side="left", padx=(4, 0))
        self.btn_detect = ttk.Button(bar2, text="Detect", command=self.detect_auto)
        self.btn_detect.pack(side="left", padx=(2, 2))
        self.detect_level = tk.StringVar(value="Normal")
        if self.detector is not None:
            ttk.Label(bar2, text="marking").pack(side="left")
            lvl = ttk.Combobox(bar2, textvariable=self.detect_level, values=list(DETECT_LEVELS), state="readonly", width=14)
            lvl.pack(side="left", padx=(2, 6))
            lvl.bind("<<ComboboxSelected>>", lambda e: self._apply_detection())
        self.tool = tk.StringVar(value="pan")
        for text, val in (("Move / select", "pan"), ("Paint lamina", "paint"), ("Erase", "erase")):
            ttk.Radiobutton(bar2, text=text, variable=self.tool, value=val).pack(side="left", padx=(5, 0))
        ttk.Label(bar2, text="brush (nm)").pack(side="left", padx=(8, 3))
        self.brush_nm = tk.DoubleVar(value=80.0)
        ttk.Spinbox(bar2, from_=20, to=600, increment=10, textvariable=self.brush_nm, width=4).pack(side="left")
        ttk.Button(bar2, text="Undo", command=self.undo, width=5).pack(side="left", padx=(6, 0))
        ttk.Button(bar2, text="Clear", command=self.clear_mask, width=5).pack(side="left", padx=(2, 0))

        bar3 = ttk.Frame(r, padding=(8, 1, 8, 4))
        bar3.pack(fill="x")
        ttk.Label(bar3, text="3", font=bold).pack(side="left")
        self.btn_measure = ttk.Button(bar3, text="Measure", command=self.measure)
        self.btn_measure.pack(side="left", padx=(4, 6))
        ttk.Label(bar3, text="Reference (nm)").pack(side="left")
        self.ref_var = tk.StringVar()
        ttk.Entry(bar3, textvariable=self.ref_var, width=4).pack(side="left", padx=(3, 14))
        ttk.Label(bar3, text="5", font=bold).pack(side="left")
        ttk.Button(bar3, text="PDF report…", command=self.pdf_report).pack(side="left", padx=(4, 0))
        ttk.Button(bar3, text="Export all…", command=self.export).pack(side="left", padx=(2, 0))
        ttk.Button(bar3, text="Save work…", command=self.save_work).pack(side="left", padx=(2, 12))
        ttk.Button(bar3, text="Fit", command=self.fit_view, width=4).pack(side="left")
        ttk.Label(bar3, text="Show").pack(side="left", padx=(8, 0))
        self.show_mask, self.show_traces, self.show_flags = (tk.BooleanVar(value=True) for _ in range(3))
        self.show_seg = tk.BooleanVar(value=False)
        self.show_groups = tk.BooleanVar(value=True)
        for text, var in (("mask", self.show_mask), ("traces", self.show_traces), ("flags", self.show_flags),
                          ("groups", self.show_groups), ("segmentation", self.show_seg)):
            ttk.Checkbutton(bar3, text=text, variable=var, command=self.redraw).pack(side="left", padx=(5, 0))
        self.slice_label = ttk.Label(bar3, text="")
        self.slice_label.pack(side="right")
        self.slice_scale = ttk.Scale(bar3, from_=0, to=0, orient="horizontal", length=120, command=self._on_slice)
        self.slice_scale.pack(side="right", padx=6)

        self._bars = (bar, bar2, bar3)
        self._stale_shown = False

        status = ttk.Frame(r, padding=(8, 2))
        status.pack(fill="x", side="bottom")
        self.status = tk.StringVar(value="")                 # kept for the self-check; not shown in the window
        self.progress = ttk.Progressbar(status, length=200, maximum=1.0)
        self.progress.pack(side="right")

        self.pane = ttk.Panedwindow(r, orient="horizontal")
        self.pane.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(self.pane, bg="#18181c", highlightthickness=0, cursor="crosshair")
        self.pane.add(self.canvas, weight=3)
        self.tabs = ttk.Notebook(self.pane, width=470)
        self.pane.add(self.tabs, weight=1)
        self.chat = LiteraturePanel(self.pane, self)          # opened with 'Show literature', so the image keeps its room

        sm = ttk.Frame(self.tabs)
        self.tabs.add(sm, text="Summary")
        self.summary_head = tk.Text(sm, wrap="word", height=3, font=("Helvetica", 12), padx=8, pady=4, **TEXT_DARK)
        self.summary_head.pack(fill="x")
        self.summary = tk.Text(sm, wrap="word", height=7, font=("Helvetica", 12), padx=8, pady=6, **TEXT_DARK)
        self.summary.pack(fill="x", side="bottom")
        for lv, col in (("good", "#4ade80"), ("care", "#fbbf24"), ("poor", "#f87171")):
            self.summary.tag_configure(lv, foreground=col)
        self.summary.tag_configure("h", font=("Helvetica", 12, "bold"))
        self.summary_tree = ttk.Treeview(sm, columns=("metric", "result", "how"), show="headings", selectmode="browse")
        for c, text, w, anchor in (("metric", "Metric", 190, "w"), ("result", "Result", 240, "w"), ("how", "", 34, "center")):
            self.summary_tree.heading(c, text=text, anchor=anchor)
            self.summary_tree.column(c, width=w, minwidth=w if c == "how" else 60, stretch=(c == "result"), anchor=anchor)
        self.summary_tree.tag_configure("section", background="#26262c", font=("Helvetica", 12, "bold"))
        self.summary_tree.tag_configure("found", foreground="#fbbf24")
        sbar = ttk.Scrollbar(sm, orient="vertical", command=self.summary_tree.yview)
        self.summary_tree.configure(yscrollcommand=sbar.set)
        sbar.pack(side="right", fill="y")
        self.summary_tree.pack(side="left", fill="both", expand=True)
        self.summary_tree.bind("<<TreeviewSelect>>", self._on_metric_select)
        self._metric_tip = Tooltip(self.summary_tree)
        self.summary_tree.bind("<Motion>", self._on_metric_hover)
        self.summary_tree.bind("<Leave>", lambda e: self._metric_tip.hide())
        self._metric_rows: list = []

        ff = ttk.Frame(self.tabs)
        self.tabs.add(ff, text="Flags")
        top = ttk.Frame(ff, padding=4)
        top.pack(fill="x")
        ttk.Label(top, text="Show").pack(side="left")
        self.flag_filter = tk.StringVar(value="all")
        cb = ttk.Combobox(top, textvariable=self.flag_filter, width=15, state="readonly",
                          values=["all"] + [FLAG_LABEL[k] for k in FLAG_KINDS])
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", lambda e: (self._fill_flags(), self.redraw()))
        ttk.Button(top, text="Accept", command=lambda: self._review("accepted")).pack(side="left", padx=(8, 0))
        ttk.Button(top, text="Reject", command=lambda: self._review("rejected")).pack(side="left", padx=4)
        ttk.Button(top, text="Find literature", command=self._flag_literature).pack(side="left", padx=4)
        self.show_unclear = tk.BooleanVar(value=False)
        ttk.Checkbutton(ff, text="also list unclear stretches (many; they already count in the continuity range)",
                        variable=self.show_unclear, command=lambda: (self._fill_flags(), self.redraw())).pack(anchor="w", padx=6)
        self.flag_explain = tk.Text(ff, wrap="word", height=9, font=("Helvetica", 12), padx=8, pady=6, **TEXT_DARK)
        self.flag_explain.pack(fill="x", side="bottom")
        cols = ("id", "pattern", "size", "confidence", "review")
        self.flag_tree = ttk.Treeview(ff, columns=cols, show="headings", selectmode="browse")
        for c, w in zip(cols, (40, 150, 90, 90, 80)):
            self.flag_tree.heading(c, text=c.capitalize())
            self.flag_tree.column(c, width=w, stretch=(c == "pattern"))
        self.flag_tree.pack(fill="both", expand=True)
        self.flag_tree.bind("<<TreeviewSelect>>", self._on_flag_select)
        for k in FLAG_KINDS:
            self.flag_tree.tag_configure(k, foreground=_hex(FLAG_COLOR[k]))

        pf = ttk.Frame(self.tabs)
        self.tabs.add(pf, text="Profile")
        ptop = ttk.Frame(pf, padding=4)
        ptop.pack(fill="x")
        ttk.Label(ptop, text="Trace").pack(side="left")
        self.path_var = tk.StringVar()
        self.path_box = ttk.Combobox(ptop, textvariable=self.path_var, state="readonly", width=20)
        self.path_box.pack(side="left", padx=4)
        self.path_box.bind("<<ComboboxSelected>>", lambda e: self._draw_profile())
        ttk.Label(ptop, text="click a trace in the image to see how it was read", foreground="#999").pack(side="left")
        self.profile_canvas = tk.Canvas(pf, bg="black", highlightthickness=0)
        self.profile_canvas.pack(fill="both", expand=True)
        self.profile_canvas.bind("<Configure>", lambda e: self._draw_profile())

        df = ttk.Frame(self.tabs)
        self.tabs.add(df, text="Patterns (experimental)")
        ttk.Button(df, text="Find patterns in this image", command=self.find_patterns).pack(anchor="w", padx=4, pady=4)
        self.pattern_text = tk.Text(df, wrap="word", height=6, font=("Menlo", 11), padx=8, pady=6, **TEXT_DARK)
        self.pattern_text.pack(fill="x")
        pwrap = ttk.Frame(df)
        pwrap.pack(fill="both", expand=True)
        self.pattern_canvas = tk.Canvas(pwrap, bg="black", highlightthickness=0)
        psb = ttk.Scrollbar(pwrap, orient="vertical", command=self.pattern_canvas.yview)
        self.pattern_canvas.configure(yscrollcommand=psb.set)
        psb.pack(side="right", fill="y")
        self.pattern_canvas.pack(side="left", fill="both", expand=True)
        self.pattern_canvas.bind("<Configure>", lambda e: self._draw_patterns())
        self.pattern_canvas.bind("<Button-1>", self._on_pattern_click)
        self.pattern_canvas.bind("<MouseWheel>", lambda e: self.pattern_canvas.yview_scroll(-1 if e.delta > 0 else 1, "units"))

        sf = ttk.Frame(self.tabs)
        self.tabs.add(sf, text="Stack (3D)")
        ttk.Button(sf, text="Follow the marked membranes through the stack", command=self.follow_stack).pack(anchor="w", padx=4, pady=4)
        self.stack_text = tk.Text(sf, wrap="word", font=("Menlo", 12), padx=10, pady=8, **TEXT_DARK)
        self.stack_text.pack(fill="both", expand=True)

        dsf = ttk.Frame(self.tabs)
        self.tabs.add(dsf, text="Dataset")
        dtop = ttk.Frame(dsf, padding=4)
        dtop.pack(fill="x")
        ttk.Button(dtop, text="Analyse folder…", command=self.analyse_folder).pack(side="left")
        ttk.Button(dtop, text="Find patterns across images", command=lambda: self.find_patterns(pooled=True)).pack(side="left", padx=4)
        ttk.Button(dtop, text="Clear", command=self._clear_dataset).pack(side="left")
        self.dataset_text = tk.Text(dsf, wrap="none", height=9, font=("Menlo", 11), padx=8, pady=6, **TEXT_DARK)
        self.dataset_text.pack(fill="x", side="bottom")
        dcols = ("image", "nm/px", "µm", "thickness", "continuity", "gaps", "flags")
        self.dataset_tree = ttk.Treeview(dsf, columns=dcols, show="headings", selectmode="browse")
        for c, w in zip(dcols, (130, 50, 50, 110, 80, 45, 45)):
            self.dataset_tree.heading(c, text=c)
            self.dataset_tree.column(c, width=w, stretch=(c == "image"))
        self.dataset_tree.pack(fill="both", expand=True)
        self.dataset_tree.bind("<Double-1>", self._open_dataset_row)

        self.help_text = tk.Text(self.tabs, wrap="word", font=("Menlo", 11), padx=10, pady=8, **TEXT_DARK)
        self.tabs.add(self.help_text, text="Help")
        help_body = GLOSSARY + "\nFLAGS\n" + "\n".join(
            f" {FLAG_LABEL[k]:<16} {FLAG_EXPLAIN[k][0]}\n {'':<16} Could also be: {FLAG_EXPLAIN[k][2]}" for k in FLAG_KINDS)
        help_body += "\n\nAUTOMATIC DETECTION\n " + (self.detector_note or (
            "No trained detector is installed yet (models/detector.pt). Until then, use the annotation in the "
            "file or paint the band yourself." if self.detector is None else
            "A detector is installed; no held-out scores were found next to it."))
        self._write(self.help_text, help_body)

        c = self.canvas
        c.bind("<Configure>", lambda e: self.redraw())
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._motion)
        c.bind("<ButtonRelease-1>", self._release)
        c.bind("<Motion>", self._hover)
        c.bind("<MouseWheel>", self._wheel)
        c.bind("<Button-4>", lambda e: self._zoom(1.2, e.x, e.y))
        c.bind("<Button-5>", lambda e: self._zoom(1 / 1.2, e.x, e.y))
        r.bind("<Command-z>", lambda e: self.undo())
        r.bind("<Control-z>", lambda e: self.undo())
        r.bind("<Command-s>", lambda e: self.save_work())
        if self.detector is None:
            self.btn_detect.state(["disabled"])
        self._write(self.summary_head, "No image yet.")
        self._write(self.summary, "1 Open, 2 Mark, 3 Measure, then review and 5 Export. Hover over ? in the table for "
                    "a definition. Help explains colours and terms.\n\n" + DISCLAIMER)
        self._write(self.flag_explain, "Flags appear here after measuring.")
        self._fill_dataset()
        self._update_hint()

    # ------------------------------------------------------------------------------------ helpers
    @staticmethod
    def _write(widget: tk.Text, text: str):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", text)
        widget.configure(state="disabled")

    @property
    def image(self) -> EMImage | None:
        return self.images[self.cur] if self.images else None

    @property
    def result(self):
        return self.results.get(self.cur)

    def px(self) -> float | None:
        try:
            v = float(self.px_var.get().replace(",", "."))
            return v if v > 0 else None
        except ValueError:
            return None

    def run(self, label, fn, done):
        if self.busy:
            return
        self.busy = True
        self.status.set(label)
        self.progress["value"] = 0

        def work():
            try:
                out = fn(lambda msg, frac=None: self.q.put(("progress", msg, frac)))
                self.q.put(("done", done, out))
            except Exception as e:                                   # shown to the user, with the traceback in the terminal
                traceback.print_exc()
                self.q.put(("error", str(e) or type(e).__name__, None))

        threading.Thread(target=work, daemon=True).start()

    def _poll(self):
        try:
            while True:
                kind, a, b = self.q.get_nowait()
                if kind == "progress":
                    self.status.set(a)
                    if b is not None:
                        self.progress["value"] = b
                elif kind == "done":
                    self.busy = False
                    self.progress["value"] = 0
                    a(b)
                elif kind == "error":
                    self.busy = False
                    self.progress["value"] = 0
                    self.status.set("Failed: " + a)
                    if not self._selfcheck:
                        messagebox.showerror("LaminaScope", a)
        except queue.Empty:
            pass
        self.root.after(60, self._poll)

    def _reference(self) -> float:
        try:
            v = float(self.ref_var.get().replace(",", "."))
            return v if v > 0 else 0.0
        except ValueError:
            return 0.0

    def _params(self) -> Params:
        """The settings plus the reference thickness typed at the top (empty = the image's own median)."""
        return replace(self.params, reference_thickness_nm=self._reference())

    def _hidden_kinds(self) -> tuple:
        want = self.flag_filter.get()
        if want != "all":
            return tuple(k for k in FLAG_KINDS if FLAG_LABEL[k] != want)
        return () if self.show_unclear.get() else ("uncertain_gap",)

    def _update_hint(self):
        stale = self.result is not None and self.cur in self._dirty
        if stale and not self._stale_shown:
            self.status.set("The yellow band has changed since the last measurement. Press Measure to update "
                            "the numbers; until then the traces and flags show the old band.")
        self._stale_shown = stale

    def toggle_chat(self):
        if str(self.chat) in self.pane.panes():
            self.pane.forget(self.chat)
            self.btn_chat.configure(text="Show literature")
        else:
            self.pane.add(self.chat, weight=0)
            self.btn_chat.configure(text="Hide literature")

    # ------------------------------------------------------------------------------------ opening
    def open_image(self):
        path = filedialog.askopenfilename(title="Open a micrograph", filetypes=[
            ("Micrographs", "*.nxs *.tif *.tiff *.TIF *.png *.jpg"), ("All files", "*")])
        if path:
            self.open_path(path)

    def open_path(self, path):
        if os.path.isdir(path):
            return self._open_stack_folder(path)
        self.run(f"Opening {os.path.basename(path)}…", lambda say: [load_image(path)], self._loaded)

    def open_stack(self):
        folder = filedialog.askdirectory(title="Folder with the slices of one stack")
        if folder:
            self._open_stack_folder(folder)

    def _open_stack_folder(self, folder):
        files = list_stack(folder)
        if len(files) < 2:
            return messagebox.showinfo("LaminaScope", "That folder holds fewer than two slices.")

        def work(say):
            say(f"Reading {len(files)} slices…", 0.3)
            return load_stack(files)

        self.run("Opening stack…", work, self._loaded)

    def _loaded(self, images):
        self.images = images
        self.masks, self.mask_source, self.results, self.reviewed = {}, {}, {}, {}
        self.volume = self.selected_flag = self.site = None
        if getattr(self.discovery, "scope", "") != "dataset":
            self.discovery = None
        self._undo, self._seg, self._kd = [], {}, None
        self._dirty = set()
        self.cur = 0
        for i, im in enumerate(images):
            if im.mask is not None:
                self.masks[i] = im.mask.copy()
                self.mask_source[i] = "annotation in file"
                self.cur = i
        n = len(images)
        self.slice_scale.configure(to=max(n - 1, 0))
        self.slice_scale.set(self.cur)
        im = self.image
        self.px_var.set(f"{im.px_nm:.4g}" if im.px_nm else "")
        self.fit_view()
        self._refresh_all()
        have = "The annotation from the file is loaded (yellow)." if self.cur in self.masks else "No annotation in this file."
        self.status.set(f"{im.name}: {im.shape[1]} x {im.shape[0]} px. {have} {'; '.join(im.notes)}")
        if not im.px_nm and not self._selfcheck:
            messagebox.showwarning("LaminaScope", "This file carries no pixel size. Enter it (nm per pixel) before measuring.")
        if self._selfcheck:
            if not hasattr(self, "_sc"):
                self.root.after(300, self._run_selfcheck)
        elif self._auto and self.cur in self.masks:
            self._auto = False
            self.root.after(100, lambda: self.measure(then_patterns=True))

    # ------------------------------------------------------------------------------------ the view
    def fit_view(self):
        im = self.image
        if im is None:
            return
        W, H = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        s = min(W / im.shape[1], H / im.shape[0])
        self.view = [-(W / s - im.shape[1]) / 2, -(H / s - im.shape[0]) / 2, s]
        self.redraw()

    def centre_on(self, x, y, span_px=None):
        W, H = self.canvas.winfo_width(), self.canvas.winfo_height()
        if span_px:
            self.view[2] = min(W, H) / span_px
        s = self.view[2]
        self.view[0], self.view[1] = x - W / s / 2, y - H / s / 2
        self.redraw()

    def redraw(self):
        if not self._redraw_pending:
            self._redraw_pending = True
            self.root.after_idle(self._redraw_now)

    def _segmentation(self):
        res = self.result
        if res is None or not self.show_seg.get():
            return None
        if self._seg.get("key") != id(res):
            self._seg = {"key": id(res), "seg": refined_mask(res)}
        return self._seg["seg"]

    def _groups(self, force=False):
        """Pattern group per trace point of the open image, or None to colour by thickness."""
        d, res = self.discovery, self.result
        if d is None or not d.n_clusters or res is None or not (force or self.show_groups.get()):
            return None
        key = (id(d), id(res), self.params.window_nm)
        if getattr(self, "_grp", {}).get("key") != key:
            self._grp = {"key": key, "groups": window_groups(d.windows, res, self.params.window_nm)}
        return self._grp["groups"] or None

    def _site_marker(self):
        res = self.result
        if res is None or self.site is None:
            return None
        rb = res.ribbon(self.site[0])
        if rb is None or self.site[1] >= len(rb.path.yx):
            return None
        i = self.site[1]
        return {"yx": rb.path.yx[i], "normal": rb.path.normal[i], "left_nm": rb.left_nm[i], "right_nm": rb.right_nm[i],
                "half_nm": float(rb.path.half_width_nm[i])}

    def _redraw_now(self):
        self._redraw_pending = False
        im = self.image
        self.canvas.delete("all")
        self._update_hint()
        if im is None:
            return
        W, H = max(self.canvas.winfo_width(), 2), max(self.canvas.winfo_height(), 2)
        x0, y0, s = self.view
        hidden = self._hidden_kinds()
        pic = draw_overlay(im.data, self.result if (self.show_traces.get() or self.show_flags.get()) else None,
                           (x0, y0, x0 + W / s, y0 + H / s), (W, H), self.masks.get(self.cur),
                           show_mask=self.show_mask.get(), show_traces=self.show_traces.get(),
                           show_flags=self.show_flags.get(), selected=self.selected_flag, hidden_kinds=hidden,
                           px_nm=self.px(), seg=self._segmentation(), legend=True, site=self._site_marker(),
                           groups=self._groups(), n_groups=self.discovery.n_clusters if self.discovery else 0)
        self._photo = ImageTk.PhotoImage(pic)
        self.canvas.create_image(0, 0, image=self._photo, anchor="nw")

    def _to_image(self, ex, ey):
        return self.view[0] + ex / self.view[2], self.view[1] + ey / self.view[2]

    def _zoom(self, factor, ex, ey):
        if self.image is None:
            return
        ix, iy = self._to_image(ex, ey)
        self.view[2] = float(np.clip(self.view[2] * factor, 0.02, 40.0))
        self.view[0], self.view[1] = ix - ex / self.view[2], iy - ey / self.view[2]
        self.redraw()

    def _wheel(self, e):
        d = e.delta if abs(e.delta) < 20 else e.delta / 120.0
        self._zoom(1.12 ** float(np.clip(d, -4, 4)), e.x, e.y)

    def _nearest_site(self, ix, iy, max_screen_px=12.0):
        """(ribbon, point index) of the traced point nearest to an image position, or None."""
        res = self.result
        if res is None or not res.ribbons:
            return None
        if self._kd is None or self._kd[0] != id(res):
            pts = np.vstack([rb.path.yx for rb in res.ribbons])
            owner = np.concatenate([np.full(len(rb.path.yx), k) for k, rb in enumerate(res.ribbons)])
            index = np.concatenate([np.arange(len(rb.path.yx)) for rb in res.ribbons])
            self._kd = (id(res), cKDTree(pts), owner, index)
        d, j = self._kd[1].query([iy, ix])
        if d * self.view[2] > max_screen_px:
            return None
        return res.ribbons[self._kd[2][j]], int(self._kd[3][j])

    @staticmethod
    def _describe_site(rb, i) -> str:
        where = f"Trace #{rb.path.id} at {rb.path.s_nm[i] / 1e3:.2f} µm"
        if rb.resolved[i]:
            extra = f", lamina densa {rb.densa_nm[i]:.0f} nm" if np.isfinite(rb.densa_nm[i]) else ""
            return f"{where}: {rb.thickness_nm[i]:.0f} nm thick{extra}"
        return f"{where}: edges unclear here, no thickness given"

    def _hover(self, e):
        if self.busy or self._drag is not None or self.tool.get() != "pan":
            return
        hit = self._nearest_site(*self._to_image(e.x, e.y))
        if hit:
            self.status.set(self._describe_site(*hit) + "   (click to see how it was read)")

    def _press(self, e):
        self._drag = {"x": e.x, "y": e.y, "moved": False, "last": self._to_image(e.x, e.y)}
        if self.tool.get() != "pan" and self.image is not None:
            m = self.masks.get(self.cur)
            self._undo.append((self.cur, None if m is None else m.copy(), self.mask_source.get(self.cur)))
            del self._undo[:-6]
            self._paint(*self._drag["last"], *self._drag["last"])

    def _motion(self, e):
        if self._drag is None or self.image is None:
            return
        if abs(e.x - self._drag["x"]) + abs(e.y - self._drag["y"]) > 3:
            self._drag["moved"] = True
        if self.tool.get() == "pan":
            s = self.view[2]
            self.view[0] -= (e.x - self._drag["x"]) / s
            self.view[1] -= (e.y - self._drag["y"]) / s
            self._drag["x"], self._drag["y"] = e.x, e.y
            self.redraw()
        else:
            cur = self._to_image(e.x, e.y)
            self._paint(*self._drag["last"], *cur)
            self._drag["last"] = cur

    def _release(self, e):
        if self._drag and not self._drag["moved"] and self.tool.get() == "pan" and self.result is not None:
            self._click_at(*self._to_image(e.x, e.y))
        self._drag = None

    def _click_at(self, ix, iy):
        best, bd = None, 14.0 / self.view[2]
        for f in self._visible_flags():
            d = float(np.hypot(f.x - ix, f.y - iy))
            if d < bd:
                best, bd = f, d
        if best is not None:
            return self._select_flag(best.id, centre=False)
        hit = self._nearest_site(ix, iy)
        if hit:
            self._select_site(hit[0].path.id, hit[1])

    def _select_site(self, path_id, i):
        rb = self.result.ribbon(path_id)
        self.site = (path_id, i)
        self.path_var.set(self._path_label(rb))
        self.tabs.select(2)
        self._draw_profile()
        self.redraw()
        self.status.set(self._describe_site(rb, i))

    def _paint(self, x0, y0, x1, y1):
        im = self.image
        px = self.px()
        if im is None or not px:
            self.status.set("Enter the pixel size first: the brush width is set in nm.")
            return
        if self.cur not in self.masks:
            self.masks[self.cur] = np.zeros(im.shape, bool)
        mask = self.masks[self.cur]
        r = max(1.0, float(self.brush_nm.get()) / px / 2)
        bx0, by0 = int(max(0, min(x0, x1) - r - 1)), int(max(0, min(y0, y1) - r - 1))
        bx1, by1 = int(min(im.shape[1], max(x0, x1) + r + 2)), int(min(im.shape[0], max(y0, y1) + r + 2))
        if bx1 <= bx0 or by1 <= by0:
            return
        patch = Image.new("L", (bx1 - bx0, by1 - by0), 0)
        d = ImageDraw.Draw(patch)
        d.line([(x0 - bx0, y0 - by0), (x1 - bx0, y1 - by0)], fill=255, width=int(round(2 * r)))
        for cx, cy in ((x0, y0), (x1, y1)):
            d.ellipse([cx - bx0 - r, cy - by0 - r, cx - bx0 + r, cy - by0 + r], fill=255)
        stamp = np.asarray(patch) > 0
        if self.tool.get() == "paint":
            mask[by0:by1, bx0:bx1] |= stamp
        else:
            mask[by0:by1, bx0:bx1] &= ~stamp
        src = self.mask_source.get(self.cur) or ""
        self.mask_source[self.cur] = "painted by hand" if src in ("", "painted by hand") else src.split(",")[0] + ", edited by hand"
        self._dirty.add(self.cur)
        self.redraw()

    def undo(self):
        if not self._undo:
            return self.status.set("Nothing to undo.")
        i, mask, src = self._undo.pop()
        if mask is None:
            self.masks.pop(i, None)
            self.mask_source.pop(i, None)
        else:
            self.masks[i], self.mask_source[i] = mask, src
        self.status.set("Last change to the yellow band undone.")
        self._dirty.add(i)
        self.redraw()

    # ------------------------------------------------------------------------------------ the mask
    def use_annotation(self):
        im = self.image
        if im is None:
            return
        if im.mask is None:
            return messagebox.showinfo("LaminaScope", "This file has no annotation. Paint along the basal lamina instead.")
        self.masks[self.cur] = im.mask.copy()
        self.mask_source[self.cur] = "annotation in file"
        self._dirty.add(self.cur)
        self.redraw()

    def clear_mask(self):
        if self.cur in self.masks:
            self._undo.append((self.cur, self.masks[self.cur].copy(), self.mask_source.get(self.cur)))
        self.masks.pop(self.cur, None)
        self.mask_source.pop(self.cur, None)
        self._dirty.add(self.cur)
        self.redraw()

    def detect_auto(self):
        im, px = self.image, self.px()
        if self.detector is None:
            return messagebox.showinfo("LaminaScope", "No trained detector is installed (models/detector.pt). "
                                                      "Train one with train_detector.py, or paint the lamina.")
        if im is None or not px:
            return

        def done(prob):
            im.meta["prob"] = prob
            self.mask_source[self.cur] = "automatic detection"
            self._apply_detection()

        self.run("Detecting…", lambda say: self.detector.predict(im.data, px, progress=say), done)

    def _apply_detection(self):
        """Turn the stored probability map into the yellow band at the chosen strictness."""
        im, px = self.image, self.px()
        if im is None or not px or "prob" not in im.meta or not (self.mask_source.get(self.cur) or "").startswith("automatic"):
            return
        prob = im.meta["prob"]
        strict, shaped = DETECT_LEVELS.get(self.detect_level.get(), DETECT_LEVELS["Normal"])
        if self.cur in self.masks:
            self._undo.append((self.cur, self.masks[self.cur].copy(), self.mask_source.get(self.cur)))
        self._dirty.add(self.cur)
        self.masks[self.cur] = detect.clean_detection(prob, px, strict, shape_filter=shaped)
        self.mask_source[self.cur] = "automatic detection"
        msg = (f"Detected ({100 * self.masks[self.cur].mean():.1f} % of the image marked). It is a first guess: check the "
               "yellow band and correct it with Paint / Erase before measuring.")
        if im.mask is not None:
            a = mask_agreement(self.masks[self.cur], im.mask, px)
            seen = im.name in (self.detector.info.get("train_names") or [])
            im.meta["agreement"] = (
                f"Against the annotation in the file: the detector found {100 * a['centreline_recall']:.0f} % of the "
                f"annotated centre line within {a['tolerance_nm']:.0f} nm; {100 * a['centreline_precision']:.0f} % of what "
                "it marked lies on the annotation (the rest is wrong or was not annotated)."
                + (" This image was used to train the detector, so this is not an independent check." if seen else ""))
            msg = im.meta["agreement"]
        self.status.set(msg)
        self._fill_summary()
        self.redraw()

    # ------------------------------------------------------------------------------------ measuring
    def measure(self, then_patterns=False):
        im, px = self.image, self.px()
        if im is None:
            return
        if not px:
            return messagebox.showwarning("LaminaScope", "Enter the pixel size (nm per pixel). Nothing is measured without a scale.")
        mask = self.masks.get(self.cur)
        if mask is None or not mask.any():
            return messagebox.showinfo("LaminaScope", "Nothing is marked yet. Use the annotation from the file, or paint "
                                                      "roughly along the basal lamina (yellow), then press Measure.")
        i = self.cur
        src = self.mask_source.get(i) or ""
        kw = dict(name=im.name, organ=self.organ.get(), sample=self.sample.get(), source=src, slice_index=i,
                  prob=im.meta.get("prob") if src.startswith("automatic") else None)

        def done(res):
            self.results[i] = res
            self.reviewed = {k: v for k, v in self.reviewed.items() if k[0] != i}
            self.reviewed.update(self._take_pending(res, i))
            self._dirty.discard(i)
            self._restoring = False
            self.selected_flag = self.site = None
            self.volume = None
            self._refresh_all()
            s = res.summary
            self.status.set(f"Measured {s['traced_length_um']:.1f} µm of membrane in {s['n_traces']} traces; "
                            f"{len(res.flags)} sites flagged.")
            if then_patterns:
                self.find_patterns()

        params = self._params()
        self.run("Measuring…", lambda say: analyse(im.data, mask.copy(), px, params, progress=say, **kw), done)

    def find_patterns(self, pooled=False):
        res = [r for r in self.results.values() if r is not None]
        if pooled and not len(self.dataset.windows):
            return messagebox.showinfo("LaminaScope", "Analyse a folder first.")
        if not pooled and not res:
            return messagebox.showinfo("LaminaScope", "Measure first.")

        def done(d):
            d.scope = "dataset" if pooled else "image"
            self.discovery = d
            self.show_groups.set(True)
            self._fill_patterns()
            self.redraw()
            self.tabs.select(3)
            self.status.set(f"{d.n_clusters} groups among {len(d.windows)} windows." if d.n_clusters else d.note)

        win = self.dataset.windows if pooled else None
        self.run("Looking for patterns…", lambda say: discover(res, self.params, windows=win), done)

    def follow_stack(self):
        px = self.px()
        if len(self.images) < 2:
            return messagebox.showinfo("LaminaScope", "Open a stack folder first (several slices of one volume).")
        if not px:
            return messagebox.showwarning("LaminaScope", "Enter the pixel size first.")
        seed = self.cur if self.cur in self.masks and self.masks[self.cur].any() else next(
            (i for i, m in self.masks.items() if m.any()), None)
        if seed is None:
            return messagebox.showinfo("LaminaScope", "Mark the basal lamina on one slice first.")
        imgs = [im.data for im in self.images]
        names = [im.name for im in self.images]

        def done(vol):
            self.volume = vol
            for i, r in enumerate(vol.slices):
                self.results[i] = r
                if i != seed:
                    self.masks[i] = r.trace.mask
                    self.mask_source[i] = "followed from slice %d" % (seed + 1)
            self.reviewed = {}
            for i, r in enumerate(vol.slices):
                self.reviewed.update(self._take_pending(r, i))
            self._dirty = set()
            self.site = None
            self._refresh_all()
            self.tabs.select(4)
            self.status.set(f"Followed {vol.summary['n_membranes']} membranes through {vol.summary['n_slices']} slices.")

        self.run("Following membranes through the stack…",
                 lambda say, params=self._params(): analyse_stack(imgs, px, seed, self.masks[seed].copy(), params, names, say,
                                           self.organ.get(), self.sample.get()), done)

    def analyse_folder(self, folder=None):
        folder = folder or filedialog.askdirectory(title="Folder of images to analyse (uses each file's annotation, or the detector)")
        if not folder:
            return

        def done(ds):
            self.dataset.add(ds)
            self._fill_dataset()
            self.tabs.select(5)
            self.status.set(f"{len(ds.rows)} images analysed, {len(ds.skipped)} skipped.")

        organ, sample = self.organ.get(), self.sample.get()
        params = self._params()
        self.run("Analysing folder…", lambda say: analyse_folder(folder, params, organ, sample, self.detector, say), done)

    def export(self, folder=None):
        res = self.result
        if res is None and not len(self.dataset.rows):
            return messagebox.showinfo("LaminaScope", "Measure first.")
        folder = folder or filedialog.askdirectory(title="Folder to write the report, masks and tables into")
        if not folder:
            return
        reviewed = {fid: v for (sl, fid), v in self.reviewed.items() if sl == self.cur}
        im, mask, papers = self.image, self.masks.get(self.cur), list(self.chat.saved)
        disc = self.discovery if getattr(self.discovery, "scope", "image") == "image" else None

        def work(say):
            out = {}
            if res is not None:
                out.update(export_all(folder, im.data, res, disc, self.volume, reviewed, band_mask=mask, papers=papers,
                                      reviewed_all=dict(self.reviewed)))
            if len(self.dataset.rows):
                out.update({"dataset_" + k: v for k, v in export_dataset(self.dataset, folder).items()})
            return out

        def done(out):
            self.last_export = out
            self.status.set(f"Exported {len(out)} files to {folder}")
            if not self._selfcheck:
                messagebox.showinfo("LaminaScope", "Written to " + folder + ":\n\n" + "\n".join(os.path.basename(p) for p in out.values()))

        self.run("Exporting…", work, done)

    def pdf_report(self, path=None):
        """One PDF with the measurements, the flagged sites and the papers saved in the literature side bar."""
        res, im = self.result, self.image
        if res is None:
            return messagebox.showinfo("LaminaScope", "Measure first.")
        if self.cur in self._dirty and not self._selfcheck:
            if not messagebox.askyesno("LaminaScope", "The yellow band has changed since the last measurement, so the report "
                                                      "would show the old numbers. Make it anyway?"):
                return
        path = path or filedialog.asksaveasfilename(title="Save the PDF report", defaultextension=".pdf",
                                                    initialfile=f"{res.name}_report.pdf", filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        from .pdf import pdf_report
        reviewed = {fid: v for (sl, fid), v in self.reviewed.items() if sl == self.cur}
        papers = list(self.chat.saved)
        disc = self.discovery if getattr(self.discovery, "scope", "image") == "image" else None
        volume = self.volume

        def done(info):
            self.last_pdf = dict(info, path=path)
            self.status.set(f"PDF report written: {info['pages']} pages, {info['flags_shown']} flagged sites pictured, "
                            f"{info['papers']} saved paper(s). {os.path.basename(path)}")
            if not self._selfcheck and not self._demo:
                import webbrowser
                webbrowser.open("file://" + os.path.abspath(path))

        self.run("Writing the PDF report…", lambda say: pdf_report(path, im.data, res, disc, volume, reviewed, papers), done)

    def settings(self):
        p = self.params
        win = tk.Toplevel(self.root)
        win.title("Settings")
        ttk.Label(win, padding=10, wraplength=560, justify="left", text="Changes apply the next time you press Measure. Every export "
                  "records the values used. (The full list of thresholds is in laminascope/config.py.)").grid(row=0, column=0, columnspan=2, sticky="w")
        v = {}

        def choice(row, label, name, options, current):
            ttk.Label(win, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=3)
            v[name] = tk.StringVar(value=current)
            ttk.Combobox(win, textvariable=v[name], values=list(options), state="readonly", width=38).grid(row=row, column=1, padx=10, pady=3, sticky="w")

        def number(row, label, name):
            ttk.Label(win, text=label).grid(row=row, column=0, sticky="w", padx=10, pady=3)
            v[name] = tk.StringVar(value=f"{getattr(p, name):g}")
            ttk.Entry(win, textvariable=v[name], width=10).grid(row=row, column=1, padx=10, pady=3, sticky="w")

        nearest = lambda table, value, key=lambda x: x: min(table, key=lambda k: abs(key(table[k]) - value))
        choice(1, "How the lamina looks", "appearance", LOOKS, next((k for k, val in LOOKS.items() if val == p.appearance), "Decide automatically"))
        choice(2, "How clear an edge must be to count", "boundary_z", EDGE_CLARITY, nearest(EDGE_CLARITY, p.boundary_z))
        choice(3, "Thickening / thinning (times the reference)", "thick_thin", THICK_THIN, nearest(THICK_THIN, p.thick_ratio, key=lambda x: x[0]))
        number(4, "Shortest unclear stretch to report (nm)", "min_gap_nm")
        number(5, "Stack: distance between slices (nm)", "z_spacing_nm")
        ttk.Label(win, padding=(10, 10, 10, 2), wraplength=560, justify="left", text="Experimental: none of these has been shown to "
                  "work on real tissue.").grid(row=6, column=0, columnspan=2, sticky="w")
        for k, (name, label) in enumerate((("split_layers", "Report lamina rara and lamina densa separately (fine images only)"),
                                           ("experimental_flags", "Deposit, multilamination, reduplication and lamellation flags (marked *)"),
                                           ("show_tilt_correction", "Tilt-corrected thickness in stacks"))):
            v[name] = tk.BooleanVar(value=getattr(p, name))
            ttk.Checkbutton(win, text=label, variable=v[name]).grid(row=7 + k, column=0, columnspan=2, sticky="w", padx=10)

        def apply(reset=False):
            if reset:
                self.params = Params()
            else:
                try:
                    thick, thin = THICK_THIN[v["thick_thin"].get()]
                    self.params = replace(self.params, appearance=LOOKS[v["appearance"].get()],
                                          boundary_z=EDGE_CLARITY[v["boundary_z"].get()], thick_ratio=thick, thin_ratio=thin,
                                          min_gap_nm=float(v["min_gap_nm"].get().replace(",", ".")),
                                          z_spacing_nm=float(v["z_spacing_nm"].get().replace(",", ".")),
                                          split_layers=bool(v["split_layers"].get()),
                                          experimental_flags=bool(v["experimental_flags"].get()),
                                          show_tilt_correction=bool(v["show_tilt_correction"].get()))
                except ValueError as e:
                    return messagebox.showerror("Settings", f"Not a number: {e}")
            win.destroy()
            self._fill_stack()
            self.status.set("Settings changed. Press Measure again to apply them.")

        row = ttk.Frame(win, padding=10)
        row.grid(row=10, column=0, columnspan=2)
        ttk.Button(row, text="Apply", command=apply).pack(side="left", padx=4)
        ttk.Button(row, text="Reset to defaults", command=lambda: apply(True)).pack(side="left", padx=4)
        ttk.Button(row, text="Cancel", command=win.destroy).pack(side="left", padx=4)
        return v, apply

    # ------------------------------------------------------------------------------------ saving work
    def _take_pending(self, res, sl) -> dict:
        """Verdicts read from a saved file that belong to slice ``sl``, kept only where the re-measured flag
        with that number is the same kind at the same place."""
        out = {}
        for (s_, fid), (val, kind, x, y) in list(self._pending_reviewed.items()):
            if s_ != sl:
                continue
            del self._pending_reviewed[(s_, fid)]
            f = next((f for f in res.flags if f.id == fid), None)
            if f is not None and f.kind == kind and abs(f.x - x) < 3 and abs(f.y - y) < 3:
                out[(sl, fid)] = val
        return out

    def save_work(self, path=None):
        """Write the yellow bands, the verdicts and the settings to one file, to carry on later."""
        im = self.image
        if im is None:
            return
        if any(not i.path for i in self.images):
            return messagebox.showinfo("LaminaScope", "The demo picture is made up on the spot and cannot be saved.")
        path = path or filedialog.asksaveasfilename(title="Save work", defaultextension=".npz", initialfile=f"{im.name}.laminascope.npz",
                                                    filetypes=[("LaminaScope work", "*.npz")])
        if not path:
            return
        verdicts = []                      # only for bands unchanged since measuring: flag numbers mean nothing otherwise
        for (sl, fid), val in self.reviewed.items():
            f = next((f for f in self.results[sl].flags if f.id == fid), None) if sl in self.results and sl not in self._dirty else None
            if val and f is not None:
                verdicts.append([sl, fid, val, f.kind, float(f.x), float(f.y)])
        meta = {"version": 1, "images": [os.path.abspath(i.path) for i in self.images], "cur": self.cur,
                "px_nm": self.px_var.get(), "organ": self.organ.get(), "sample": self.sample.get(), "reference": self.ref_var.get(),
                "mask_source": {str(k): val for k, val in self.mask_source.items()},
                "reviewed": verdicts, "measured": sorted(i for i in self.results if i not in self._dirty),
                "stack_followed": self.volume is not None, "params": self.params.to_dict()}
        np.savez_compressed(path, meta=np.array(json.dumps(meta)), **{f"mask_{i}": m for i, m in self.masks.items()})
        self.status.set(f"Saved the bands, verdicts and settings to {os.path.basename(path)}. Measurements are redone on opening.")

    def open_work(self, path=None):
        path = path or filedialog.askopenfilename(title="Open saved work", filetypes=[("LaminaScope work", "*.npz"), ("All files", "*")])
        if not path:
            return

        def work(say):
            with np.load(path, allow_pickle=False) as z:
                if "meta" not in z.files:
                    raise ValueError("That file is not LaminaScope work.")
                meta = json.loads(str(z["meta"]))
                masks = {int(k[5:]): z[k].astype(bool) for k in z.files if k.startswith("mask_")}
            gone = [p for p in meta["images"] if not os.path.exists(p)]
            if gone:
                raise FileNotFoundError(f"The image this work belongs to is no longer at {gone[0]}")
            images = load_stack(meta["images"]) if len(meta["images"]) > 1 else [load_image(meta["images"][0])]
            for i, m in masks.items():
                if i >= len(images) or m.shape != images[i].shape:
                    raise ValueError("The saved band does not fit the image it points to (the image file has changed).")
            return images, meta, masks

        def done(out):
            images, meta, masks = out
            self._auto = False
            self._restoring = True
            self._loaded(images)
            self.masks = masks
            self.mask_source = {int(k): val for k, val in meta["mask_source"].items()}
            self.cur = min(int(meta.get("cur", 0)), len(images) - 1)
            self.slice_scale.set(self.cur)
            if meta.get("px_nm"):
                self.px_var.set(meta["px_nm"])
            self.organ.set(meta.get("organ", self.organ.get()))
            self.sample.set(meta.get("sample", ""))
            self.ref_var.set(meta.get("reference", ""))
            self.params = Params.from_dict(meta.get("params", {}))
            self._pending_reviewed = {(int(sl), int(fid)): (val, kind, x, y) for sl, fid, val, kind, x, y in meta.get("reviewed", [])}
            self._refresh_all()
            note = " It was a followed stack: press 'Follow…' in the Stack tab to redo that." if meta.get("stack_followed") else ""
            self.status.set(f"Opened {os.path.basename(path)}: bands, verdicts and settings restored.{note}")

            def remeasure():
                self.measure()
                if not self.busy:
                    self._restoring = False

            if self.cur in self.masks and self.cur in meta.get("measured", []) and not meta.get("stack_followed"):
                self.root.after(100, remeasure)
            else:
                self._restoring = False

        self.run("Opening saved work…", work, done)

    # ------------------------------------------------------------------------------------ panels
    def _on_slice(self, value):
        i = int(round(float(value)))
        if self.images and i != self.cur and 0 <= i < len(self.images):
            self.cur = i
            self.selected_flag = self.site = None
            self._refresh_all()

    def _refresh_all(self):
        n = len(self.images)
        self.slice_label.configure(text=f"slice {self.cur + 1} of {n}" if n > 1 else "")
        self._fill_summary()
        self._fill_flags()
        self._fill_paths()
        self._fill_patterns()
        self._fill_stack()
        self.chat.set_context(self.result, None, self.organ.get())
        self.redraw()

    def _fill_summary(self):
        im, res = self.image, self.result
        if im is None:
            return
        fov = im.fov_um()
        head = [im.name + "   " + f"{im.shape[1]} x {im.shape[0]} px" + (f", {im.px_nm:.2f} nm per pixel, field {fov[0]:.1f} x {fov[1]:.1f} µm" if fov else ", no pixel size in the file")]
        self._write(self.summary_head, "\n".join(head + im.notes))
        tree = self.summary_tree
        tree.delete(*tree.get_children())
        self._metric_rows = metric_table(res) if res is not None else []
        section = None
        for k, (sec, label, value, how) in enumerate(self._metric_rows):
            if sec != section:
                section = sec
                tree.insert("", "end", iid=f"section{k}", values=(sec.upper(), "", ""), tags=("section",))
            found = sec == "Features" and value[:1].isdigit() and not value.startswith("0") and label != "Continuity"
            tree.insert("", "end", iid=str(k), values=(label, value, "?"), tags=(("found",) if found else ()))
        t = self.summary
        t.configure(state="normal")
        t.delete("1.0", "end")

        def put(text, tag=None):
            t.insert("end", text + "\n", tag or ())

        if im.meta.get("agreement"):
            put(im.meta["agreement"] + "\n")
        if res is None:
            put("Not measured yet.")
        else:
            s = res.summary
            put("Reliability", "h")
            for lv, txt in trust_notes(s, res.px_nm):
                put(f"{lv.upper()}  {txt}", lv)
            if res.source.startswith("annotation"):
                put("CARE  Annotations cover only visible membrane, so 'at most' continuity says little.", "care")
            put("CARE  About 4 in 10 breaks inside traced stretches were missed in testing.", "care")
            if not s.get("reference_given"):
                put("Thickening/thinning are relative to this image's median. Enter a reference thickness to compare against a norm.")
            put("\n" + EXPERIMENTAL_NOTE)
            if res.source.startswith("automatic") and self.detector_note:
                put("\n" + self.detector_note)
        put("\n" + DISCLAIMER)
        t.configure(state="disabled")

    def _on_metric_select(self, _e):
        sel = self.summary_tree.selection()
        if sel and sel[0].isdigit():
            _, label, value, how = self._metric_rows[int(sel[0])]
            self.status.set(f"{label}: {value}.  {how}")

    def _on_metric_hover(self, e):
        row, col = self.summary_tree.identify_row(e.y), self.summary_tree.identify_column(e.x)
        if col == "#3" and row.isdigit():
            self._metric_tip.show(self._metric_rows[int(row)][3], e.x_root + 14, e.y_root + 10)
        else:
            self._metric_tip.hide()

    def _summary_text(self) -> str:
        """Everything the Summary tab shows, as plain text (used by the self-check)."""
        rows = [" | ".join(str(v) for v in self.summary_tree.item(i, "values")) for i in self.summary_tree.get_children()]
        return self.summary_head.get("1.0", "end") + "\n".join(rows) + "\n\n" + self.summary.get("1.0", "end")

    def _visible_flags(self):
        res = self.result
        if res is None:
            return []
        hidden = self._hidden_kinds()
        return [f for f in res.flags if f.kind not in hidden]

    def _fill_flags(self):
        t = self.flag_tree
        t.delete(*t.get_children())
        for f in self._visible_flags():
            size = f"{f.length_nm:.0f} nm" if f.length_nm > 0 else f"{f.value:g} {f.unit}"
            t.insert("", "end", iid=str(f.id), tags=(f.kind,), values=(
                f.id, FLAG_LABEL[f.kind], size, f.confidence, self.reviewed.get((self.cur, f.id), "")))
        if self.selected_flag is None:
            self._write(self.flag_explain, "Select a flag to see what it means, why it was raised and what else it could be.\n\n"
                        "'Curved stretch' and 'Branch point' describe shape and are often normal anatomy. Names with * "
                        "(deposit, multilamination, reduplication, lamellation) are experimental rules, not confirmed on real tissue."
                        if self.result else "Flags appear here after measuring.")

    def _on_flag_select(self, _e):
        sel = self.flag_tree.selection()
        if sel and int(sel[0]) != self.selected_flag:
            self._select_flag(int(sel[0]), centre=True, from_tree=True)

    def _flag(self, fid):
        res = self.result
        return next((f for f in res.flags if f.id == fid), None) if res else None

    def _select_flag(self, fid, centre=True, from_tree=False):
        res, f = self.result, self._flag(fid)
        if f is None:
            return
        self.selected_flag = fid
        if not from_tree and self.flag_tree.exists(str(fid)):
            self.flag_tree.selection_set(str(fid))
            self.flag_tree.see(str(fid))
        rb = res.ribbon(f.path_id) if f.path_id >= 0 else None
        if rb is not None:
            self.path_var.set(self._path_label(rb))
            if f.s1_nm > f.s0_nm:
                self.site = (f.path_id, int(min(np.searchsorted(rb.path.s_nm, 0.5 * (f.s0_nm + f.s1_nm)), len(rb.path.s_nm) - 1)))
            self._draw_profile()
        if centre:
            self.centre_on(f.x, f.y, max(900.0, 3 * f.length_nm) / res.px_nm)
        else:
            self.redraw()
        self._write(self.flag_explain, f"{FLAG_LABEL[f.kind]} #{f.id}\n" + explain_flag(f))
        self.chat.set_context(res, f, self.organ.get())
        self.status.set(f"#{f.id} {FLAG_LABEL[f.kind]} ({f.confidence} confidence): {f.note}")

    def _review(self, verdict):
        if self.selected_flag is None:
            return
        key = (self.cur, self.selected_flag)
        self.reviewed[key] = "" if self.reviewed.get(key) == verdict else verdict
        if self.flag_tree.exists(str(self.selected_flag)):
            self.flag_tree.set(str(self.selected_flag), "review", self.reviewed[key])

    def _flag_literature(self):
        f = self._flag(self.selected_flag) if self.selected_flag is not None else None
        if f is None:
            return self.status.set("Select a flag first.")
        if str(self.chat) not in self.pane.panes():
            self.toggle_chat()
        label, queries = suggestions(self.result, f, self.organ.get())[0]
        self.chat.ask(label, queries)

    @staticmethod
    def _path_label(rb):
        return f"#{rb.path.id}  ({rb.path.length_nm / 1e3:.2f} µm)"

    def _fill_paths(self):
        res = self.result
        labels = [self._path_label(rb) for rb in sorted(res.ribbons, key=lambda r: -r.path.length_nm)] if res else []
        self.path_box.configure(values=labels)
        self.path_var.set(labels[0] if labels else "")
        self._draw_profile()

    def _draw_profile(self):
        c = self.profile_canvas
        c.delete("all")
        res = self.result
        W, H = max(c.winfo_width(), 100), max(c.winfo_height(), 100)
        if res is None or not self.path_var.get():
            c.create_text(W / 2, 40, text="Measure, then click a trace in the image.", fill="#999")
            return
        pid = int(self.path_var.get().split()[0][1:])
        rb = res.ribbon(pid)
        if rb is None:
            return
        pic = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(pic)
        L, R, top = 52, 12, 24
        ph, rh = int(H * 0.26), int(H * 0.2)
        s = rb.path.s_nm
        smax = max(s[-1], 1.0)
        th = rb.thickness_nm
        lo, hi = thickness_range(res)
        ymax = max(np.nanmax(th) if np.isfinite(th).any() else 200.0, hi) * 1.1
        X = lambda v: L + (W - L - R) * v / smax
        Y = lambda v: top + ph - ph * v / ymax
        d.rectangle([L, top, W - R, top + ph], outline=(150, 150, 150))
        for g in np.linspace(0, ymax, 5)[1:-1]:
            d.line([L, Y(g), W - R, Y(g)], fill=(45, 45, 50))
            d.text((6, Y(g) - 6), f"{g:.0f}", fill=(170, 170, 170))
        d.text((L, 6), f"Thickness (nm) along trace #{pid}. Coloured bars: flagged. Grey line: reference.", fill=(230, 230, 230))
        for f in res.flags:
            if f.path_id == pid and f.s1_nm > f.s0_nm:
                d.rectangle([X(f.s0_nm), top + ph - 7, X(f.s1_nm), top + ph], fill=FLAG_COLOR[f.kind])
        base = res.summary["thickness_reference_nm"]
        if np.isfinite(base):
            d.line([L, Y(base), W - R, Y(base)], fill=(150, 150, 150))
        col = ramp((th - lo) / (hi - lo))
        for i in range(len(s) - 1):
            if np.isfinite(th[i]) and np.isfinite(th[i + 1]):
                d.line([X(s[i]), Y(th[i]), X(s[i + 1]), Y(th[i + 1])], fill=tuple(col[i]), width=2)
            if np.isfinite(rb.densa_nm[i]) and np.isfinite(rb.densa_nm[i + 1]):
                d.line([X(s[i]), Y(rb.densa_nm[i]), X(s[i + 1]), Y(rb.densa_nm[i + 1])], fill=(235, 235, 235), width=1)
        d.text((L, top + ph + 3), "0", fill=(170, 170, 170))
        d.text((W - R - 60, top + ph + 3), f"{smax / 1e3:.2f} um", fill=(170, 170, 170))
        ry = top + ph + 34
        g = np.clip(np.nan_to_num(rb.raw, nan=0), 0, 255).astype(np.uint8).T
        strip = Image.fromarray(g).resize((W - L - R, rh), Image.BILINEAR).convert("RGB")
        sd = ImageDraw.Draw(strip)
        t0, t1 = rb.t_nm[0], rb.t_nm[-1]
        for arr in (rb.left_nm, rb.right_nm):
            pts = [((W - L - R) * s[i] / smax, rh * (arr[i] - t0) / (t1 - t0)) for i in range(len(s)) if np.isfinite(arr[i])]
            for x, y in pts[::max(1, len(pts) // 1500)]:
                sd.point((x, y), fill=(0, 255, 160))
        pic.paste(strip, (L, ry))
        d.text((L, ry - 15), "The same trace straightened out. Green: the two edges that were found.", fill=(230, 230, 230))
        cy = ry + rh + 34
        if self.site is not None and self.site[0] == pid and self.site[1] < len(s):
            i = self.site[1]
            for y0, y1 in ((top, top + ph), (ry, ry + rh)):
                d.line([X(s[i]), y0, X(s[i]), y1], fill=(255, 0, 200), width=1)
            self._draw_cross(d, rb, i, (L, cy, W - R, H - 48))
        else:
            d.text((L, cy), "Click on a coloured trace in the image to see, at that exact spot, the brightness", fill=(160, 160, 160))
            d.text((L, cy + 15), "profile across the membrane and the two edges the thickness is measured between.", fill=(160, 160, 160))
        self._profile_photo = ImageTk.PhotoImage(pic)
        c.create_image(0, 0, image=self._profile_photo, anchor="nw")

    @staticmethod
    def _draw_cross(d, rb, i, box):
        """The brightness profile across the membrane at one point, with the two edges marked."""
        x0, y0, x1, y1 = box
        if y1 - y0 < 50:
            return
        t = rb.t_nm
        left, right = rb.left_nm[i], rb.right_nm[i]
        hw = float(rb.path.half_width_nm[i])
        span = float(min(t[-1], max(abs(left) if np.isfinite(left) else hw, abs(right) if np.isfinite(right) else hw) + 130.0))
        sel = np.abs(t) <= span
        tt, raw, sm = t[sel], rb.raw[i][sel], rb.smooth[i][sel]
        lo, hi = float(np.nanmin(np.concatenate([raw, sm]))) - 4, float(np.nanmax(np.concatenate([raw, sm]))) + 4
        X = lambda v: x0 + (x1 - x0) * (v + span) / (2 * span)
        Y = lambda g: y1 - (y1 - y0) * (g - lo) / max(hi - lo, 1e-6)
        where = f"Across the membrane at {rb.path.s_nm[i] / 1e3:.2f} um (pink line above). "
        if rb.resolved[i]:
            d.rectangle([X(left), y0, X(right), y1], fill=(60, 52, 18))
            title = where + f"Thickness {rb.thickness_nm[i]:.0f} nm = distance between the green edges."
        else:
            title = where + "No thickness: an edge is missing."
        d.text((x0, y0 - 16), title, fill=(230, 230, 230))
        d.rectangle([x0, y0, x1, y1], outline=(150, 150, 150))
        ok = np.isfinite(raw)
        pts = [(X(a), Y(b)) for a, b in zip(tt[ok], raw[ok])]
        if len(pts) > 1:
            d.line(pts, fill=(110, 110, 110), width=1)
        d.line([(X(a), Y(b)) for a, b in zip(tt, sm)], fill=(240, 240, 240), width=2)
        for edge in (left, right):
            if np.isfinite(edge):
                d.line([X(edge), y0, X(edge), y1], fill=(0, 170, 90), width=2)
        d.text((x0 + 4, y0 + 3), "bright", fill=(150, 150, 150))
        d.text((x0 + 4, y1 - 14), "dark", fill=(150, 150, 150))
        d.text((x0, y1 + 3), f"-{span:.0f} nm", fill=(170, 170, 170))
        d.text(((x0 + x1) / 2 - 8, y1 + 3), "0", fill=(170, 170, 170))
        d.text((x1 - 52, y1 + 3), f"+{span:.0f} nm", fill=(170, 170, 170))
        d.text((x0, y1 + 17), f"left edge: {EDGE_WORD[int(rb.left_kind[i])]};  right edge: {EDGE_WORD[int(rb.right_kind[i])]}.", fill=(170, 170, 170))
        d.text((x0, y1 + 31), "Grey curve: this spot alone. White curve: averaged along the membrane.", fill=(170, 170, 170))

    def _fill_patterns(self):
        d = self.discovery
        if d is None:
            self._write(self.pattern_text, "Experimental. Press the button above after measuring (or, in the Dataset tab, across many images).\n\n"
                        "The measured membrane is cut into short windows. Windows that look alike by the numbers are grouped; "
                        "windows that fit no group are ringed. A group is a likeness, not a diagnosis: it can also reflect "
                        "the cut or the image quality.")
        elif not d.n_clusters:
            self._write(self.pattern_text, d.note)
        else:
            scope = "all analysed images" if getattr(d, "scope", "") == "dataset" else "this image"
            lines = [f"{len(d.windows)} windows of {self.params.window_nm:.0f} nm from {scope}: {d.n_clusters} groups, "
                     f"{int(d.windows['outlier'].sum())} outliers (white edge in the image).",
                     f"How separate the groups are: {d.silhouette:.2f} (above 0.5 is clear). "
                     f"How stable: {_f(d.stability, '', 2)} (1 = same groups when windows are left out)."]
            if d.note:
                lines.append(d.note)
            lines.append("The image shows the membrane coloured by group. Below: how the groups differ, and typical stretches of each.")
            self._write(self.pattern_text, "\n".join(lines))
        self._draw_patterns()

    def _draw_patterns(self):
        c = self.pattern_canvas
        c.delete("all")
        self._thumbs, self._pattern_hits = [], []
        d = self.discovery
        if d is None or not d.n_clusters:
            c.configure(scrollregion=(0, 0, 0, 0))
            return
        W = max(c.winfo_width(), 320)
        title, font, small = ("Helvetica", 12, "bold"), ("Helvetica", 11), ("Helvetica", 10)
        bottom = lambda item: c.bbox(item)[3]

        # how each group differs: one row per group, one column per measure, coloured by deviation
        y = 10
        c.create_text(12, y, anchor="nw", text="How each group differs from the rest", font=title, fill="#f2f2f2")
        y = bottom(c.create_text(12, y + 20, anchor="nw", width=W - 24, font=small, fill="#aaaaaa",
                                 text="Each cell is the group's median. Colour: blue = lower than across all windows, "
                                      "red = higher, white = about the same. Click a row to go to its most typical stretch.")) + 8
        name_w = 170
        cw = max(72.0, (W - 24 - name_w) / len(PATTERN_COLUMNS))
        for j, (_, label, _) in enumerate(PATTERN_COLUMNS):
            c.create_text(12 + name_w + cw * (j + 0.5), y + 9, text=label, font=small, fill="#cccccc")
        y += 20
        for cl in d.clusters:
            k = cl["id"]
            c.create_rectangle(12, y + 2, 18, y + 24, fill=_hex(CLUSTER_COLORS[k % len(CLUSTER_COLORS)]), outline="")
            c.create_text(26, y + 13, anchor="w", text=f"group {k + 1}  ({cl['n']} windows)", font=font, fill="#f2f2f2")
            for j, (f, _, fmt) in enumerate(PATTERN_COLUMNS):
                med, z = cl.get("medians", {}).get(f), cl.get("deviation", {}).get(f, 0.0)
                fill, ink = _deviation_colour(z)
                x0 = 12 + name_w + cw * j
                c.create_rectangle(x0 + 1, y + 1, x0 + cw - 1, y + 25, fill=fill, outline="")
                c.create_text(x0 + cw / 2, y + 13, text=fmt(med) if med is not None and np.isfinite(med) else "n/a",
                              font=font, fill=ink)
            self._pattern_hits.append((12, y, 12 + name_w + cw * len(PATTERN_COLUMNS), y + 26, cl["exemplar"]))
            y += 27
        x0 = 12 + name_w
        for s, z in enumerate(np.linspace(-2, 2, 11)):
            c.create_rectangle(x0 + 14 * s, y + 8, x0 + 14 * (s + 1), y + 18, fill=_deviation_colour(z)[0], outline="")
        c.create_text(x0 - 6, y + 13, anchor="e", text="lower", font=small, fill="#aaaaaa")
        c.create_text(x0 + 14 * 11 + 6, y + 13, anchor="w", text="higher than the rest", font=small, fill="#aaaaaa")
        y += 38

        # typical stretches: one row per group, the windows closest to the middle of the group
        im, res = self.image, self.result
        tsize, label_w = 120, 190
        c.create_text(12, y, anchor="nw", text="Typical stretches in the open image", font=title, fill="#f2f2f2")
        y = bottom(c.create_text(12, y + 20, anchor="nw", width=W - 24, font=small, fill="#aaaaaa",
                                 text="The windows closest to the middle of each group, 700 nm across, membrane coloured "
                                      "by group. Click a picture to go to that stretch.")) + 10
        here = (d.windows[(d.windows["image"] == res.name) & (d.windows["slice"] == self.cur)]
                if im is not None and res is not None else d.windows.iloc[:0])
        groups = self._groups(force=True)
        n_fit = max(1, min(3, int((W - 12 - label_w) // (tsize + 14))))
        for cl in d.clusters:
            k = cl["id"]
            col = _hex(CLUSTER_COLORS[k % len(CLUSTER_COLORS)])
            top = y
            c.create_rectangle(12, y, 18, y + tsize, fill=col, outline="")
            c.create_text(26, y, anchor="nw", text=f"Group {k + 1}", font=("Helvetica", 11, "bold"), fill="#f2f2f2")
            text_end = bottom(c.create_text(26, y + 18, anchor="nw", width=label_w - 34, font=small, fill="#cccccc",
                                            text=f"{cl['description']}; median {cl['thickness_median_nm']:.0f} nm thick"))
            g = here[here["cluster"] == k]
            if not len(g):
                c.create_text(12 + label_w, y + tsize / 2, anchor="w", font=small, fill="#888",
                              text="none in the open image" if res is not None else "open a measured image to see examples")
                y = max(text_end, top + tsize) + 16
                continue
            centre = g[["pc1", "pc2"]].mean().to_numpy()
            pick = g.iloc[np.argsort(((g[["pc1", "pc2"]].to_numpy() - centre) ** 2).sum(1))[:n_fit]]
            x, cap_end = 12 + label_w, y
            span = 700.0 / res.px_nm
            for idx, row in pick.iterrows():
                pic = draw_overlay(im.data, res, (row["x_px"] - span / 2, row["y_px"] - span / 2, row["x_px"] + span / 2, row["y_px"] + span / 2),
                                   (tsize, tsize), None, show_flags=False, scale_bar=False, groups=groups)
                ph = ImageTk.PhotoImage(pic)
                self._thumbs.append(ph)
                c.create_rectangle(x - 3, y - 3, x + tsize + 2, y + tsize + 2, outline=col, width=3)
                c.create_image(x, y, image=ph, anchor="nw")
                cap = (f"{row['thickness_nm']:.0f} nm thick{', outlier' if row['outlier'] else ''}\n"
                       f"trace #{int(row['path_id'])}, {row['s_nm'] / 1e3:.2f} µm along")
                cap_end = max(cap_end, bottom(c.create_text(x, y + tsize + 5, anchor="nw", width=tsize + 10,
                                                            text=cap, font=small, fill="#cccccc")))
                self._pattern_hits.append((x, y, x + tsize, cap_end, d.windows.index.get_loc(idx)))
                x += tsize + 14
            y = max(text_end, cap_end) + 16
        c.configure(scrollregion=(0, 0, W, y + 10))

    def _on_pattern_click(self, e):
        d = self.discovery
        if d is None or not d.n_clusters:
            return
        c = self.pattern_canvas
        x, y = c.canvasx(e.x), c.canvasy(e.y)
        for x0, y0, x1, y1, i in getattr(self, "_pattern_hits", []):
            if x0 <= x <= x1 and y0 <= y <= y1:
                return self._go_to_window(i)

    def _go_to_window(self, i):
        d = self.discovery
        row = d.windows.iloc[i]
        what = (f"Group {int(row['cluster']) + 1}{', outlier' if row['outlier'] else ''}: thickness {row['thickness_nm']:.0f} nm, "
                f"trace #{int(row['path_id'])} at {row['s_nm'] / 1e3:.2f} µm")
        if row["image"] not in [im.name for im in self.images]:
            return self.status.set(what + f" in image {row['image']} (open it from the Dataset tab to look).")
        sl = int(row["slice"])
        if sl != self.cur and sl < len(self.images):
            self.cur = sl
            self.slice_scale.set(sl)
            self._refresh_all()
        self.centre_on(row["x_px"], row["y_px"], 1200.0 / row["px_nm"])
        self.status.set(what)

    def _fill_stack(self):
        v = self.volume
        if v is None:
            self._write(self.stack_text, "For serial sections (SBF-SEM).\n\n1. Open 'Stack folder…'.\n2. Mark the basal lamina on one "
                        "slice (or use the annotation that came with it).\n3. Press the button above.\n\nEach membrane is "
                        "followed from slice to slice. That gives a thickness per slice, the membrane area, and whether an "
                        "unclear stretch is still unclear in the neighbouring slices.\n\nOn the SBF-SEM data of this project the "
                        "same spot measured in neighbouring slices differs a lot, so rely on the overall median, not on single "
                        f"points.\n\nSlice spacing used: {self.params.z_spacing_nm:.0f} nm (change it in Settings).")
            return
        s = v.summary
        lines = [f"{s['n_slices']} slices, {s['z_spacing_nm']:.0f} nm apart; started from slice {s['seed_slice'] + 1}",
                 f"{s['n_membranes']} membranes followed; profile match between slices {_f(s['match_quality_median'], '', 2)} (1 = identical)", "",
                 "THICKNESS (median over all slices)",
                 f"  apparent             {_f(s['thickness_apparent_median_nm'], ' nm')}",
                 *([f"  tilt-corrected       {_f(s['thickness_corrected_median_nm'], ' nm')}   (experimental)",
                    f"  median tilt          {_f(s['tilt_median_deg'], ' deg')}   (experimental)"] if self.params.show_tilt_correction else []),
                 f"  measured on          {_f(s['measured_fraction_pct'], ' %')} of all points", "",
                 f"Membrane area          {_f(s['membrane_area_um2'], ' µm²', 2)}", "",
                 "UNCLEAR STRETCHES", f"  in one slice only    {s['n_gaps_single_slice']}  (more likely noise)",
                 f"  in 2 or more slices  {s['n_gaps_persistent']}",
                 f"  of those, on membranes clear enough to call them gaps: {s['n_gaps_confirmed']}", "", "PER SLICE"]
        for i, r in enumerate(v.slices):
            lines.append(f"  {i + 1:>2}  median {_f(r.summary['thickness_median_nm'], ' nm'):>7}   measured {_f(r.summary['measured_fraction_pct'], ' %'):>5}"
                         f"   gaps {r.summary['n_gaps']:>3}   unclear {r.summary['n_possible_gaps']:>3}")
        lines += ["", "Slices are taken as registered to each other; no alignment is done."]
        self._write(self.stack_text, "\n".join(lines))

    def _fill_dataset(self):
        t = self.dataset_tree
        t.delete(*t.get_children())
        ds = self.dataset
        for k, r in ds.rows.iterrows():
            flags = int(sum(r.get(f"n_{kind}", 0) for kind in FLAG_KINDS if kind != "uncertain_gap"))
            t.insert("", "end", iid=str(k), values=(
                r["image"], f"{r['px_nm']:.1f}", f"{r['traced_length_um']:.0f}",
                f"{_f(r['thickness_median_nm'])} ({_f(r['thickness_median_ci_low_nm'])}-{_f(r['thickness_median_ci_high_nm'])})",
                f"{_f(r['continuity_lower_bound_pct'])}-{_f(r['continuity_pct'])} %", int(r["n_gaps"]), flags))
        if not len(ds.rows):
            text = ("Analyse a whole folder at once. Each image is measured from its own annotation (or by the\n"
                    "detector, once one is installed); images with neither are listed as skipped.\n\n"
                    "Set 'Organ' and 'Sample' at the top first: results are grouped by organ, so folders from\n"
                    "different organs can be compared.\n\nDouble-click a row to open that image.")
            if ds.skipped:
                text = f"No image could be analysed; {len(ds.skipped)} skipped ({'; '.join(sorted({r for _, r in ds.skipped}))})."
        else:
            text = organ_text(ds.rows)
            if ds.skipped:
                text += f"\n{len(ds.skipped)} images skipped ({'; '.join(sorted({r for _, r in ds.skipped}))})."
            text += "\nThickness column: median (spread within the image), nm. Double-click a row to open the image."
        self._write(self.dataset_text, text)

    def _clear_dataset(self):
        self.dataset = Dataset()
        if getattr(self.discovery, "scope", "") == "dataset":
            self.discovery = None
            self._fill_patterns()
        self._fill_dataset()

    def _open_dataset_row(self, _e):
        sel = self.dataset_tree.selection()
        if sel:
            self.open_path(self.dataset.rows.loc[int(sel[0]), "path"])

    # ------------------------------------------------------------------------------------ self-check
    def _run_selfcheck(self):
        """Drive the real window through its actions and write what it shows to a folder (for testing)."""
        self._sc, self._sc_wait = self._selfcheck_steps(), None
        self._sc_tick()

    def _sc_tick(self):
        try:
            if self._sc_wait is None or self._sc_wait():
                self._sc_wait = next(self._sc)
        except StopIteration:
            return self.root.destroy()
        except Exception:
            traceback.print_exc()
            return self.root.destroy()
        self.root.after(120, self._sc_tick)

    def _selfcheck_steps(self):
        import json
        out = self._selfcheck
        os.makedirs(out, exist_ok=True)
        idle = lambda: not self.busy
        state = {"status_before": self.status.get()}
        if self.detector is not None and len(self.images) == 1:
            keep = self.masks.get(self.cur)
            self.detect_auto()
            yield idle
            state["detected_pct"] = float(100 * self.masks[self.cur].mean())
            self.detect_level.set("Everything it sees")
            self._apply_detection()
            state["detected_raw_pct"] = float(100 * self.masks[self.cur].mean())
            state["detect_status"] = self.status.get()
            self.detect_level.set("Normal")
            self._apply_detection()
            state["detect_status_default"] = self.status.get()
            if keep is not None:
                self.masks[self.cur], self.mask_source[self.cur] = keep, "annotation in file"
        self.measure()
        yield idle
        if len(self.images) > 1:
            self.follow_stack()
            yield idle
            state["stack_text"] = self.stack_text.get("1.0", "end")
            state["slices_with_results"] = sorted(self.results)
        self.find_patterns()
        yield idle
        self.root.update()
        res = self.result
        state.update({"window": self.root.winfo_geometry(), "canvas": [self.canvas.winfo_width(), self.canvas.winfo_height()],
                      "panes_at_start": len(self.pane.panes()), "tabs": [self.tabs.tab(i, "text") for i in range(self.tabs.index("end"))],
                      "flag_rows": len(self.flag_tree.get_children()), "n_flags": len(res.flags),
                      "traces_in_box": len(self.path_box.cget("values")), "status_after": self.status.get(),
                      "summary": self._summary_text(), "pattern_text": self.pattern_text.get("1.0", "end"),
                      "pattern_thumbs": len(self._thumbs), "help_chars": len(self.help_text.get("1.0", "end"))})
        self.show_seg.set(True)
        self._redraw_now()
        ImageTk.getimage(self._photo).convert("RGB").save(os.path.join(out, "canvas_overview.png"))
        rb = max(res.ribbons, key=lambda r: int(r.resolved.sum()))
        ok = np.nonzero(rb.resolved)[0]
        i = int(ok[len(ok) // 2])
        y, x = rb.path.yx[i]
        self.centre_on(x, y, 900.0 / res.px_nm)
        self._redraw_now()
        ev = lambda px_, py_: type("E", (), {"x": (px_ - self.view[0]) * self.view[2], "y": (py_ - self.view[1]) * self.view[2]})()
        self._hover(ev(x, y))
        state["hover_status"] = self.status.get()
        self.flag_filter.set("Gap")                      # hide other flags so the click lands on the trace itself
        self._click_at(x, y) if not any(np.hypot(f.x - x, f.y - y) < 14 / self.view[2] for f in res.flags) else self._select_site(rb.path.id, i)
        self.flag_filter.set("all")
        self.root.update()
        self._draw_profile()
        self._redraw_now()
        state["site"] = [int(self.site[0]), int(self.site[1])] if self.site else None
        state["tab_after_click"] = self.tabs.tab(self.tabs.select(), "text")
        ImageTk.getimage(self._photo).convert("RGB").save(os.path.join(out, "canvas_site.png"))
        ImageTk.getimage(self._profile_photo).convert("RGB").save(os.path.join(out, "profile.png"))
        flag = next((f for f in res.flags if f.kind != "uncertain_gap"), res.flags[0] if res.flags else None)
        if flag is not None:
            self._select_flag(flag.id, centre=True)
            self._review("accepted")
            state["flag"] = [flag.id, flag.kind, self.flag_tree.set(str(flag.id), "review")]
            state["flag_explain"] = self.flag_explain.get("1.0", "end")
        before = int(self.masks[self.cur].sum())
        self.tool.set("paint")
        self._press(ev(x + 150, y + 150))
        self._motion(ev(x + 260, y + 190))
        self._release(ev(x + 260, y + 190))
        state["paint_added_px"] = int(self.masks[self.cur].sum()) - before
        self.undo()
        state["after_undo_px"] = int(self.masks[self.cur].sum()) - before
        self.tool.set("pan")
        boxes, apply = self.settings()
        boxes["min_gap_nm"].set("75")
        boxes["boundary_z"].set("Strict")
        boxes["appearance"].set("Single dark band (SBF-SEM)")
        boxes["experimental_flags"].set(False)
        apply()
        state["setting_applied"] = [self.params.min_gap_nm, self.params.boundary_z, self.params.appearance, self.params.experimental_flags]
        self.params = Params()
        self.root.update()
        state["toolbar_px"] = {"window": self.root.winfo_width(), "rows_need": [b.winfo_reqwidth() for b in self._bars]}
        state["flags_listed_default"] = len(self.flag_tree.get_children())
        self.show_unclear.set(True)
        self._fill_flags()
        state["flags_listed_with_unclear"] = len(self.flag_tree.get_children())
        self.show_unclear.set(False)
        self._fill_flags()
        self.ref_var.set(f"{0.5 * res.summary['thickness_median_nm']:.0f}")          # a reference far below this image
        self.measure()
        yield idle
        state["summary_with_reference"] = self._summary_text()
        state["thickening_with_low_reference"] = sum(1 for f in self.result.flags if f.kind == "thickening")
        self.ref_var.set("")
        self.measure()
        yield idle
        res = self.result
        if flag is not None and self._flag(flag.id) is not None:
            self._select_flag(flag.id, centre=False)
            self._review("accepted")
        if all(i.path for i in self.images):
            work = os.path.join(out, "work.laminascope.npz")
            if len(self.images) > 1:                       # measuring one slice dropped the 3-D result: follow again, then review
                self.follow_stack()
                yield idle
                flag = next((f for f in self.result.flags if f.kind != "uncertain_gap"), None)
                if flag is not None:
                    self._select_flag(flag.id, centre=False)
                    self._review("accepted")
            saved_px, saved_verdicts = int(self.masks[self.cur].sum()), dict(self.reviewed)
            self.sample.set("selfcheck sample")
            self.save_work(work)
            self.tool.set("paint")                         # now spoil the session: paint, forget verdicts and sample
            self._press(ev(x + 150, y + 150))
            self._motion(ev(x + 260, y + 190))
            self._release(ev(x + 260, y + 190))
            self.tool.set("pan")
            self._redraw_now()
            state["status_when_band_changed"] = self.status.get()
            self.sample.set("")
            self.reviewed = {}
            self.open_work(work)
            yield lambda: not self.busy and not self._restoring
            if len(self.images) > 1:                       # a followed stack is followed again by the user
                state["status_after_opening_stack_work"] = self.status.get()
                self.follow_stack()
                yield idle
            state["work_roundtrip"] = {"band_same": int(self.masks[self.cur].sum()) == saved_px,
                                       "verdicts_same": self.reviewed == saved_verdicts and bool(saved_verdicts),
                                       "sample": self.sample.get(), "source": self.mask_source.get(self.cur),
                                       "measured_again": self.result is not None, "file_kb": os.path.getsize(work) // 1024}
            res = self.result
        self.toggle_chat()
        chat = self.chat
        quiet = lambda: not chat.busy
        state["chat_suggestions"] = list(chat.listbox.get(0, "end"))
        state["chat_groups"] = {g: len(v) for g, v in chat.groups.items()}
        if os.environ.get("LAMINASCOPE_VALENCY_URL"):
            chat.ask("before sign-in", ["thickness"])
            chat.toggle_sign_in()
            yield quiet
            state["chat_signed_in"] = chat.session.signed_in
            chat.run_selected()
            yield quiet
            chat.refine("since")
            yield quiet
            chat.topic.set("Diseases")
            chat._fill_topic()
            state["chat_disease_items"] = list(chat.listbox.get(0, "end"))
            chat.run_selected()
            yield quiet
            chat.entry.insert(0, "thickness")
            chat.send()
            yield quiet
            if chat.papers:
                chat.save(next(iter(chat.papers.values())))
            state["chat_papers"] = sorted(p.title for p in chat.papers.values())
            state["chat_text"] = chat.text.get("1.0", "end")
        folder = os.environ.get("LAMINASCOPE_SELFCHECK_FOLDER")
        if folder:
            self.analyse_folder(folder)
            yield idle
            self.find_patterns(pooled=True)
            yield idle
            state["dataset_rows"] = len(self.dataset_tree.get_children())
            state["dataset_text"] = self.dataset_text.get("1.0", "end")
            state["pooled_pattern_text"] = self.pattern_text.get("1.0", "end")
        self.pdf_report(os.path.join(out, "report.pdf"))
        yield idle
        state["pdf"] = {k: v for k, v in self.last_pdf.items() if k != "path"}
        state["pdf_status"] = self.status.get()
        self.export(os.path.join(out, "export"))
        yield idle
        state["exported"] = sorted(os.path.basename(p) for p in self.last_export.values())
        with open(os.path.join(out, "state.json"), "w") as fh:
            json.dump(state, fh, indent=1)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="LaminaScope: basal lamina measurement in electron micrographs")
    ap.add_argument("path", nargs="?", help="image file or stack folder to open")
    ap.add_argument("--auto", action="store_true", help="measure straight away if the file carries an annotation")
    ap.add_argument("--selfcheck", metavar="FOLDER", help=argparse.SUPPRESS)
    ap.add_argument("--demo", metavar="FOLDER", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    root = tk.Tk()
    App(root, a.path, a.auto, a.selfcheck, a.demo)
    root.mainloop()


if __name__ == "__main__":
    main()
