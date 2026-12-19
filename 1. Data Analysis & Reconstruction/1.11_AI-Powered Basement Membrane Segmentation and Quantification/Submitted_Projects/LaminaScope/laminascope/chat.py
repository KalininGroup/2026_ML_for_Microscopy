"""The literature side bar: ask a question, get the papers the Valency search returns."""
from __future__ import annotations

import os
import queue
import threading
import tkinter as tk
import urllib.request
import webbrowser
from tkinter import ttk

from . import literature as lit
from .analysis import FLAG_KINDS, FLAG_LABEL
from .export import QUERIES

SHORT_ORGAN = {"lung (alveolus)": "alveolar", "kidney (glomerulus)": "glomerular", "skin": "epidermal",
               "vessel": "vascular", "other": ""}
THIS_IMAGE = "This image"

# Topic groups offered in the side bar. Each entry is (what the user sees, the searches it runs).
# These are search phrases, not statements: what comes back is whatever the index holds.
PATTERN_EXTRA = [
    ("Denudation (lamina left without its cell cover)",
     ["denuded basement membrane epithelial cell loss ultrastructure {org} injury",
      "epithelial denudation basal lamina exposed re-epithelialization electron microscopy"]),
    ("Mural incorporation (old lamina buried under a new one)",
     ["mural incorporation intra-alveolar exudate buried basal lamina new basal lamina fibrosis ultrastructure",
      "intraluminal fibrosis incorporation into alveolar wall basement membrane electron microscopy"]),
    ("Fusion of epithelial and endothelial laminae",
     ["fused basement membrane alveolar epithelium capillary endothelium thin blood-air barrier ultrastructure",
      "development fusion of epithelial and endothelial basement membranes alveolar septum"]),
]
DISEASES = {
    "alveolar": [
        ("Idiopathic pulmonary fibrosis", ["idiopathic pulmonary fibrosis alveolar basement membrane ultrastructure electron microscopy",
                                           "usual interstitial pneumonia basal lamina disruption collapse induration"]),
        ("Diffuse alveolar damage / ARDS", ["diffuse alveolar damage basement membrane denudation hyaline membrane ultrastructure",
                                            "acute respiratory distress syndrome alveolar epithelial basement membrane injury repair"]),
        ("Emphysema / COPD and smoking", ["emphysema alveolar basement membrane thickness ultrastructure smokers",
                                          "COPD alveolar septum basal lamina fenestrae electron microscopy"]),
        ("Diabetes", ["diabetes alveolar capillary basement membrane thickening lung electron microscopy morphometry",
                      "diabetic microangiopathy pulmonary basal lamina thickness"]),
        ("Lung transplant rejection", ["lung transplant chronic rejection capillary basement membrane multilayering ultrastructure",
                                       "antibody-mediated rejection lung allograft endothelial basal lamina electron microscopy"]),
        ("Pulmonary congestion and capillary stress failure", ["pulmonary capillary stress failure basement membrane blood-gas barrier ultrastructure",
                                                               "mitral stenosis pulmonary venous hypertension capillary basement membrane thickening"]),
        ("COVID-19 lung", ["COVID-19 lung ultrastructure alveolar basement membrane electron microscopy autopsy",
                           "SARS-CoV-2 alveolar capillary endothelial injury basal lamina transmission electron microscopy"]),
        ("Anti-GBM disease (Goodpasture) in the lung", ["anti-glomerular basement membrane disease alveolar basement membrane collagen IV alpha3 lung"]),
    ],
    "glomerular": [
        ("Alport syndrome", ["Alport syndrome glomerular basement membrane splitting lamellation basket-weave electron microscopy"]),
        ("Thin basement membrane nephropathy", ["thin basement membrane nephropathy glomerular basement membrane thickness cutoff morphometry"]),
        ("Diabetic nephropathy", ["diabetic nephropathy glomerular basement membrane thickening morphometry electron microscopy"]),
        ("Membranous nephropathy", ["membranous nephropathy subepithelial deposits basement membrane spikes ultrastructure stages"]),
        ("Transplant glomerulopathy", ["transplant glomerulopathy glomerular basement membrane duplication peritubular capillary multilayering"]),
        ("Thrombotic microangiopathy", ["thrombotic microangiopathy glomerular basement membrane double contour subendothelial widening"]),
        ("Lupus nephritis deposits", ["lupus nephritis electron dense deposits subendothelial subepithelial basement membrane"]),
    ],
}
GENERAL_DISEASES = [
    ("Cancer invasion through the basement membrane", ["carcinoma invasion basement membrane breach discontinuity ultrastructure",
                                                       "carcinoma in situ versus invasive basement membrane integrity electron microscopy"]),
    ("Ageing", ["age-related basement membrane thickening {org} ultrastructure morphometry"]),
    ("Diabetic microangiopathy (any organ)", ["diabetic microangiopathy capillary basement membrane thickening electron microscopy"]),
]
NORMAL = [
    ("Normal {org} basal lamina thickness", ["{org} basement membrane thickness normal values electron microscopy morphometry",
                                             "harmonic mean thickness {org} basal lamina stereology human"]),
    ("Lamina rara and lamina densa dimensions", ["lamina densa lamina lucida thickness {org} basement membrane ultrastructure",
                                                 "lamina rara externa interna lamina densa dimensions"]),
    ("Blood-air barrier thickness", ["blood-air barrier harmonic mean thickness human lung morphometry",
                                     "air-blood barrier thin and thick side alveolar septum basement membrane"]),
    ("Human versus animal models", ["{org} basement membrane thickness species comparison human rat mouse morphometry"]),
    ("Regional variation within one organ", ["basement membrane thickness regional heterogeneity {org} thin thick segments"]),
]
METHODS = [
    ("Oblique sectioning and how to correct for it", ["orthogonal intercept method basement membrane thickness oblique sectioning correction",
                                                      "harmonic mean thickness stereology correction factor membrane"]),
    ("Is the lamina lucida a preparation artefact?", ["lamina lucida artefact high-pressure freezing freeze substitution basement membrane",
                                                      "chemical fixation dehydration basement membrane shrinkage lamina rara"]),
    ("Measuring thickness: standard protocols", ["basement membrane thickness measurement protocol electron microscopy reproducibility",
                                                 "glomerular basement membrane thickness measurement methods comparison"]),
    ("Automated and AI segmentation of basement membranes", ["deep learning segmentation basement membrane transmission electron microscopy",
                                                             "automated glomerular basement membrane thickness measurement neural network"]),
    ("Volume EM (SBF-SEM, FIB-SEM) of the lung", ["serial block-face scanning electron microscopy lung alveolar septum three-dimensional",
                                                  "volume electron microscopy basement membrane 3D reconstruction"]),
    ("Observer variability", ["interobserver variability basement membrane thickness electron microscopy"]),
]
BIOLOGY = [
    ("Collagen IV", ["collagen IV network basement membrane structure {org} alpha chains",
                     "collagen IV mutation basement membrane ultrastructure thinning splitting"]),
    ("Laminins", ["laminin isoforms {org} basement membrane laminin-511 laminin-332 assembly"]),
    ("Nidogen and perlecan", ["nidogen perlecan heparan sulfate proteoglycan basement membrane integrity"]),
    ("Breakdown by proteases", ["matrix metalloproteinase basement membrane degradation {org} injury gelatinase"]),
    ("Repair and re-epithelialisation", ["basement membrane integrity re-epithelialization repair versus fibrosis lung injury",
                                         "basement membrane turnover remodeling after injury"]),
    ("How new layers form", ["basement membrane reduplication mechanism repeated endothelial injury regeneration",
                             "basement membrane deposition new layer cell turnover lamination"]),
]


def _open_browser(url: str):
    if os.environ.get("LAMINASCOPE_TEST_BROWSER"):          # tests: act as a user who completes the sign-in
        threading.Thread(target=lambda: urllib.request.urlopen(url, timeout=10).read(), daemon=True).start()
    else:
        webbrowser.open(url)


def _org(organ: str) -> str:
    return SHORT_ORGAN.get(organ, organ.split(" ")[0] if organ else "")


def _fill(items, organ: str):
    org = _org(organ)
    plain = (organ or "tissue").replace("(", "").replace(")", "")         # "lung (alveolus)" -> "lung alveolus"
    tidy = lambda t: " ".join(t.format(org=org, organ=plain).split())
    return [(tidy(label), [tidy(q) for q in queries]) for label, queries in items]


def suggestions(result, flag, organ: str) -> list[tuple[str, list[str]]]:
    """Searches that follow from what was measured in the open image; the selected flag comes first."""
    out = []
    if flag is not None and flag.kind in QUERIES:
        out.append((f"This flag: {FLAG_LABEL[flag.kind].lower()}", QUERIES[flag.kind]))
    if result is not None:
        s = result.summary
        for k in sorted({f.kind for f in result.flags if f.kind in QUERIES}, key=FLAG_KINDS.index):
            if flag is None or k != flag.kind:
                out.append((f"{FLAG_LABEL[k]} ({sum(1 for f in result.flags if f.kind == k)} here)", QUERIES[k]))
        med = s.get("thickness_median_nm")
        if med is not None and med == med:
            out.append((f"Is {med:.0f} nm usual for {{org}} basal lamina?", NORMAL[0][1]))
        if s.get("n_possible_gaps", 0) and not any(f.kind == "gap" for f in result.flags):
            out.append((f"Unclear stretches ({s['n_possible_gaps']} here): tangential cuts and artefacts",
                        ["basement membrane tangential section indistinct electron microscopy interpretation pitfalls",
                         "apparent basement membrane discontinuity artefact oblique sectioning"]))
        if s.get("layers_resolved_pct", 0) >= 10:
            out.append(NORMAL[1])
        if s.get("length_two_layers_pct", 0) >= 10:
            out.append(PATTERN_EXTRA[2])
        if s.get("appearance") == "dark_band":
            out.append(METHODS[4])
    else:
        out.append(NORMAL[0])
    return _fill(out, organ)


def suggestion_groups(result, flag, organ: str) -> dict:
    """All topic groups, in display order. 'This image' depends on the measurements; the rest on the organ."""
    org = _org(organ)
    patterns = [(FLAG_LABEL[k], QUERIES[k]) for k in FLAG_KINDS if k in QUERIES] + PATTERN_EXTRA
    return {THIS_IMAGE: suggestions(result, flag, organ),
            "Patterns and what they can mean": _fill(patterns, organ),
            "Diseases": _fill(DISEASES.get(org, []) + GENERAL_DISEASES, organ),
            "Normal structure and values": _fill(NORMAL, organ),
            "Methods and pitfalls": _fill(METHODS, organ),
            "Molecules and repair": _fill(BIOLOGY, organ)}


class LiteraturePanel(ttk.Frame):
    def __init__(self, parent, app=None):
        super().__init__(parent, padding=(6, 4))
        self.app = app
        self.session = lit.LiteratureSession()
        self.saved: list[lit.Paper] = []
        self.papers: dict[str, lit.Paper] = {}
        self.busy = False
        self.q: queue.Queue = queue.Queue()
        self._n = 0
        head = ttk.Frame(self)
        head.pack(fill="x")
        ttk.Label(head, text="Literature", font=("Helvetica", 14, "bold")).pack(side="left")
        self.btn_sign = ttk.Button(head, text="Sign in", command=self.toggle_sign_in, width=9)
        self.btn_sign.pack(side="right")
        self.state_lbl = ttk.Label(head, text="", foreground="#999")
        self.state_lbl.pack(side="right", padx=6)
        ttk.Label(self, wraplength=300, foreground="#999", justify="left",
                  text="Searches Valency (PubMed and preprints). Only your search words are sent. "
                       "Papers are shown as returned; nothing is AI-written.").pack(fill="x", pady=(2, 4))
        self.sugg = ttk.LabelFrame(self, text="Suggested searches", padding=4)
        self.sugg.pack(fill="x")
        self.groups: dict = {}
        self.topic = tk.StringVar(value=THIS_IMAGE)
        self.topic_box = ttk.Combobox(self.sugg, textvariable=self.topic, state="readonly")
        self.topic_box.pack(fill="x")
        self.topic_box.bind("<<ComboboxSelected>>", lambda e: self._fill_topic())
        lf = ttk.Frame(self.sugg)
        lf.pack(fill="x", pady=(3, 0))
        self.listbox = tk.Listbox(lf, height=7, activestyle="none", exportselection=False, font=("Helvetica", 12),
                                  bg="black", fg="#f2f2f2", selectbackground="#2f4f8f", selectforeground="white", highlightthickness=0)
        sb = ttk.Scrollbar(lf, orient="vertical", command=self.listbox.yview)
        self.listbox.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.listbox.pack(side="left", fill="x", expand=True)
        self.listbox.bind("<Double-Button-1>", lambda e: self.run_selected())
        self.listbox.bind("<Return>", lambda e: self.run_selected())
        srow = ttk.Frame(self.sugg)
        srow.pack(fill="x", pady=(3, 0))
        ttk.Button(srow, text="Search selected", command=self.run_selected).pack(side="left")
        ttk.Label(srow, text="or double-click", foreground="#999").pack(side="left", padx=6)
        bottom = ttk.Frame(self)
        bottom.pack(fill="x", side="bottom")
        self.add_context = tk.BooleanVar(value=True)
        ttk.Checkbutton(bottom, text="add organ and 'basement membrane' to my words", variable=self.add_context).pack(anchor="w")
        row = ttk.Frame(bottom)
        row.pack(fill="x", pady=(2, 0))
        self.entry = ttk.Entry(row)
        self.entry.pack(side="left", fill="x", expand=True)
        self.entry.bind("<Return>", lambda e: self.send())
        ttk.Button(row, text="Search", command=self.send, width=7).pack(side="left", padx=(4, 0))
        srow2 = ttk.Frame(bottom)
        srow2.pack(fill="x", pady=(2, 0))
        self.saved_lbl = ttk.Label(srow2, text="", foreground="#999")
        self.saved_lbl.pack(side="left")
        self.btn_clear = ttk.Button(srow2, text="remove them", command=self.clear_saved, width=11)
        self.text = tk.Text(self, wrap="word", width=38, font=("Helvetica", 12), padx=6, pady=6, cursor="arrow",
                            spacing3=2, state="disabled", bg="black", fg="#f2f2f2", highlightthickness=0)
        self.text.pack(fill="both", expand=True, pady=4)
        t = self.text
        t.tag_configure("you", foreground="#7aa7ff", font=("Helvetica", 12, "bold"), spacing1=8)
        t.tag_configure("note", foreground="#aaaaaa", font=("Helvetica", 11))
        t.tag_configure("err", foreground="#f87171")
        t.tag_configure("title", font=("Helvetica", 12, "bold"), spacing1=8)
        t.tag_configure("meta", foreground="#bbbbbb", font=("Helvetica", 11))
        t.tag_configure("abs", font=("Helvetica", 11), lmargin1=10, lmargin2=10)
        t.tag_configure("link", foreground="#7aa7ff", underline=True, font=("Helvetica", 11))
        self._context = (None, None, "")
        self._last: tuple | None = None
        self.set_context(None, None, "")
        self._refresh_state()
        self.say("note", "Sign in once (free Valency account, opens in your browser), then pick a suggestion or type a question.\n"
                 if not self.session.signed_in else "Signed in. Pick a suggestion or type a question.\n")
        self.after(80, self._poll)

    # ---------------------------------------------------------------------------------- plumbing
    def _poll(self):
        try:
            while True:
                fn, args = self.q.get_nowait()
                fn(*args)
        except queue.Empty:
            pass
        self.after(80, self._poll)

    def _bg(self, work, done):
        if self.busy:
            return self.say("note", "Still working on the last request…\n")
        self.busy = True

        def run():
            try:
                out = work()
                self.q.put((self._finish, (done, out)))
            except lit.NeedsSignIn as e:
                self.q.put((self._finish, (self._fail, f"{e}. Press 'Sign in'.")))
            except Exception as e:                              # shown to the user as it is
                self.q.put((self._finish, (self._fail, str(e) or type(e).__name__)))

        threading.Thread(target=run, daemon=True).start()

    def _finish(self, fn, arg):
        self.busy = False
        fn(arg)
        self._refresh_state()

    def _fail(self, msg):
        self.say("err", msg + "\n")

    def say(self, tag, text, link=None):
        t = self.text
        t.configure(state="normal")
        if link is None:
            t.insert("end", text, tag)
        else:
            self._n += 1
            name = f"l{self._n}"
            t.insert("end", text, ("link", name))
            t.tag_bind(name, "<Button-1>", lambda e: link())
            t.tag_bind(name, "<Enter>", lambda e: t.configure(cursor="hand2"))
            t.tag_bind(name, "<Leave>", lambda e: t.configure(cursor="arrow"))
        t.configure(state="disabled")
        t.see("end")

    def _refresh_state(self):
        on = self.session.signed_in
        self.state_lbl.configure(text="signed in" if on else "not signed in")
        self.btn_sign.configure(text="Sign out" if on else "Sign in")
        self.saved_lbl.configure(text=f"{len(self.saved)} paper(s) saved for the report" if self.saved else "")
        if self.saved:
            self.btn_clear.pack(side="left", padx=6)
        else:
            self.btn_clear.pack_forget()

    def clear_saved(self):
        self.saved = []
        self.say("note", "Saved papers removed; the next export will list none.\n")
        self._refresh_state()

    # ---------------------------------------------------------------------------------- actions
    def toggle_sign_in(self):
        if self.session.signed_in:
            self.session.client.auth.sign_out()
            self.session = lit.LiteratureSession()
            self.say("note", "Signed out; the stored sign-in was deleted.\n")
            return self._refresh_state()
        self.say("note", "Opening the Valency sign-in in your browser…\n")

        def work():
            self.session.client.auth.sign_in(open_browser=_open_browser, say=lambda m: self.q.put((self.say, ("note", m + "\n"))))
            return self.session.client.connect()

        self._bg(work, lambda tools: self.say("note", f"Signed in. The server offers {len(tools)} tools.\n"))

    def set_context(self, result, flag, organ):
        """Rebuild the suggestion groups for what is open now. Selecting a flag switches to 'This image'."""
        changed_flag = flag is not None and flag is not self._context[1]
        self._context = (result, flag, organ or "")
        self.groups = suggestion_groups(result, flag, organ or "")
        self.topic_box.configure(values=list(self.groups))
        if changed_flag or self.topic.get() not in self.groups:
            self.topic.set(THIS_IMAGE)
        self._fill_topic()

    def _fill_topic(self):
        self.listbox.delete(0, "end")
        for label, _ in self.groups.get(self.topic.get(), []):
            self.listbox.insert("end", label)
        if self.listbox.size():
            self.listbox.selection_set(0)

    def run_selected(self):
        sel = self.listbox.curselection()
        items = self.groups.get(self.topic.get(), [])
        if sel and sel[0] < len(items):
            self.ask(*items[sel[0]])

    def send(self):
        words = self.entry.get().strip()
        if not words:
            return
        self.entry.delete(0, "end")
        query = words
        organ = self._context[2]
        if self.add_context.get() and not lit.DOI_RE.search(words):
            extra = [w for w in (SHORT_ORGAN.get(organ, organ.split(" ")[0] if organ else ""), "basement membrane")
                     if w and w.lower() not in words.lower()]
            query = " ".join([words] + extra)
        self.ask(words, [query])

    def ask(self, label: str, queries: list[str], since: int | None = None):
        self.say("you", label + "\n")
        if not self.session.signed_in:
            return self.say("err", "Not signed in yet. Press 'Sign in' above, then ask again.\n")
        self._last = (label, list(queries))
        self.say("note", "searched for: " + " | ".join(queries) + (f"  (from {since} on)" if since else "") + "\n")
        self._bg(lambda: self.session.search_many(queries, since_year=since),
                 lambda out: self.show(out, " ".join(queries), refine=since is None))

    def refine(self, how: str):
        """Run the last search again, narrowed."""
        if not self._last:
            return
        label, queries = self._last
        if how == "since":
            return self.ask(f"{label}: from 2015 on", queries, since=2015)
        word = {"reviews": "review", "human": "human", "em": "electron microscopy"}[how]
        self.ask(f"{label}: {how if how != 'em' else 'electron microscopy'} only",
                 [q if word in q.lower() else f"{q} {word}" for q in queries])

    def show(self, out, query: str, refine: bool = False):
        papers, text = out
        if not papers:
            return self.say("note", (text[:1500] + "\n") if text else "The search returned no papers.\n")
        last = self._last
        self.say("note", f"{len(papers)} paper(s) returned, in the order the search ranked them:\n")
        for i, p in enumerate(papers, 1):
            self.papers[p.id or p.title] = p
            self.say("title", f"{i}. {p.title}\n")
            self.say("meta", " · ".join(b for b in (p.authors, p.year, p.venue) if b) + "\n")
            if p.abstract:
                self.say("abs", "from the abstract: " + lit.best_sentences(p.abstract, query) + "\n")
            if p.link():
                self.say("", p.link(), link=lambda u=p.link(): webbrowser.open(u))
                self.say("meta", "   ")
            self.say("", "similar", link=lambda p=p: self.follow(p, "similar"))
            self.say("meta", "   ")
            self.say("", "cited by", link=lambda p=p: self.follow(p, "citing"))
            self.say("meta", "   ")
            self.say("", "save for report", link=lambda p=p: self.save(p))
            self.say("meta", "\n")
        if refine and last:
            self.say("note", "narrow this search: ")
            for k, (how, text_) in enumerate((("reviews", "reviews"), ("human", "human tissue"), ("em", "electron microscopy"), ("since", "2015 onwards"))):
                self.say("", text_, link=lambda h=how, l=last: (setattr(self, "_last", l), self.refine(h)))
                self.say("note", "\n" if k == 3 else "  ·  ")

    def follow(self, paper, how: str):
        self.say("you", ("Similar to: " if how == "similar" else "Cited by: ") + paper.title[:80] + "\n")
        if not self.session.signed_in:
            return self.say("err", "Not signed in yet. Press 'Sign in' above, then ask again.\n")
        fn = self.session.similar if how == "similar" else self.session.citing
        self._bg(lambda: fn(paper), lambda out: self.show(out, paper.title))

    def save(self, paper):
        if all((q.id or q.title) != (paper.id or paper.title) for q in self.saved):
            self.saved.append(paper)
        self.say("note", f"Saved: {paper.title[:70]} (goes into the next export)\n")
        self._refresh_state()
