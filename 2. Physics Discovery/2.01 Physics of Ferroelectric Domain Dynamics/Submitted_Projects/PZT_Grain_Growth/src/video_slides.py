"""Slides, movie and transcript of the two-minute video (video/). The transcript is also in the speaker notes.

Run: python video_slides.py     (needs python-pptx, python-docx and ffmpeg)
"""
import subprocess
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches as DInches, Pt as DPt, RGBColor as DRGB
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

import originstyle as ls
from creep import displacement
from load import PROCESSED, ROOT
from model import Case, switching_frame
from model_grain import disorder

OUT = ROOT / "video"
STATE = ListedColormap(["#d9a066", "#4a6fa5"])          # unfavored, favored (as hh_switching_map.png)
RED = "#d62728"
ASSETS = OUT / "assets"                                # Ohio State logo (bux.osu.edu) and QR codes
SCARLET = RGBColor(0xBA, 0x0C, 0x2F)


def maps(n, width, height):
    plt.rcParams.update(matplotlib.rcParamsDefault)
    plt.rcParams.update({"font.family": "Arial", "font.size": 14})
    return plt.subplots(1, n, figsize=(width, height), layout="constrained", squeeze=False)


class Figures:
    def __init__(self, folder):
        self.dir, self.c = Path(folder), Case("HH")
        self.z = np.load(PROCESSED / "model_grain.npz")
        c, self.n = self.c, len(self.c.bias)
        self.kw = dict(origin="lower", interpolation="nearest",
                       extent=[0, c.gb.shape[1] * c.px / 1000, 0, c.gb.shape[0] * c.px / 1000])
        self.k = np.where(c.cls == 1, c.k, self.n)
        self.d = displacement(self.k, c.favored[0] & c.valid, c.eligible, c.px, self.n, c.valid)[0][1:]

    def save(self, fig, name):
        fig.savefig(self.dir / f"{name}.png", dpi=200)
        plt.close(fig)
        return self.dir / f"{name}.png"

    def boundary(self, a):
        a.imshow(np.where(self.c.gb, 0.0, np.nan), cmap=ListedColormap([RED]), **self.kw)

    def states(self):
        fig, ax = maps(2, 7.6, 4.9)
        for a, i, t in zip(ax[0], (0, self.n - 1), ("First frame", "Last frame")):
            a.imshow(self.c.favored[i], cmap=STATE, vmin=0, vmax=1, **self.kw)
            a.set(title=t, xlabel="x (µm)")
        ax[0, 0].set_ylabel("y (µm)")
        fig.legend(handles=[Patch(color=STATE(1.0), label="Favored"), Patch(color=STATE(0.0), label="Unfavored")],
                   loc="outside lower center", ncol=2, frameon=False)
        return self.save(fig, "states")

    def bias(self):
        ls.apply(14)
        fig, a = plt.subplots(figsize=(4.4, 4.0), layout="constrained")
        a.plot(np.arange(self.n), self.c.bias, "-s", color=ls.K, ms=5)
        a.set(xlabel="Frame", ylabel="Tip bias (V)", ylim=(0, 12))
        return self.save(fig, "bias")

    def switching(self, names, width):
        c, n = self.c, self.n
        ks = {"Measured": np.where(c.cls == 1, c.k, np.where(c.cls == 2, n, -1)),
              "Uniform field": switching_frame(self.z["HH_uni"], n), "Field per grain": switching_frame(self.z["HH_grn"], n)}
        fig, ax = maps(len(names), width, 4.6)
        for a, t in zip(ax[0], names):
            k = np.where(c.eligible, ks[t], -1)
            a.imshow(np.where(k < 0, 0.0, np.where(k >= n, 1.0, np.nan)), cmap=ListedColormap(["#e6e6e6", "#000000"]), vmin=0, vmax=1, **self.kw)
            im = a.imshow(np.where((k > 0) & (k < n), c.bias[np.clip(k, 0, n - 1)], np.nan), cmap="viridis",
                          vmin=c.bias.min(), vmax=c.bias.max(), **self.kw)
            self.boundary(a)
            a.set(title=t, xlabel="x (µm)")
        ax[0, 0].set_ylabel("y (µm)")
        fig.colorbar(im, ax=ax[0].tolist(), label="Switching bias (V)", shrink=0.85)
        fig.legend(handles=[Patch(color="#e6e6e6", label="Favored at start"), Patch(color="#000000", label="Not switched"),
                            Patch(color=RED, label="Grain boundary")], loc="outside lower center", ncol=3, frameon=False,
                   fontsize=12, columnspacing=1.0, handlelength=1.2)
        return self.save(fig, f"switching{len(names)}")

    def visits(self):
        ls.apply(14)
        V = self.c.bias[1:]
        visit = np.array([np.sum(V[:i + 1] == V[i]) for i in range(len(V))])
        fig, a = plt.subplots(figsize=(6.4, 4.6), layout="constrained")
        for j, (q, name) in enumerate(((visit == 1, "first visit"), (visit == 2, "second visit"), (visit >= 3, "later visits"))):
            a.plot(V[q], self.d[q], "so^"[j], color=ls.SERIES[j], label=name)
        a.set(xlabel="Bias (V)", ylabel="Wall displacement (nm/frame)", ylim=(0, 24))
        a.legend(loc="upper right")
        return self.save(fig, "visits")

    def inputs(self):
        c = self.c
        fig, ax = maps(3, 12.0, 3.9)
        a = ax[0]
        a[0].imshow(c.favored[0], cmap=STATE, vmin=0, vmax=1, **self.kw)
        a[0].set_title("First image")
        sigma, ell, _ = self.z["grn_params"]
        im = a[1].imshow(disorder(c, sigma, ell, 0), cmap="Greys", norm=matplotlib.colors.LogNorm(), **self.kw)
        a[1].set_title("Well depth")
        fig.colorbar(im, ax=a[1], label="a", shrink=0.85)
        m = np.full(c.gb.shape, np.nan)
        for i, b in enumerate(self.z["grn_b"], start=1):
            m[c.grain == i] = b / self.z["grn_b"][c.grains["central"] - 1]
        im = a[2].imshow(m, cmap="Blues", vmin=0, vmax=1.2, **self.kw)
        a[2].set_title("Field factor")
        fig.colorbar(im, ax=a[2], label="$m_g$", shrink=0.85)
        for x in a:
            self.boundary(x)
            x.set_xlabel("x (µm)")
        a[0].set_ylabel("y (µm)")
        return self.save(fig, "inputs")

    def equation(self):
        plt.rcParams.update(matplotlib.rcParamsDefault)
        plt.rcParams["mathtext.fontset"] = "stix"
        fig = plt.figure(figsize=(8, 0.8))
        fig.text(0.5, 0.5, r"$\partial p/\partial t = a(\mathbf{x})\,(p - p^3) + \kappa\nabla^2 p + m_g\,\beta V(t)$",
                 ha="center", va="center", fontsize=28)
        return self.save(fig, "equation")

    def displacement(self):
        ls.apply(14)
        fig, a = plt.subplots(figsize=(7.4, 4.6), layout="constrained")
        f, V = np.arange(1, self.n), self.c.bias
        low = V[1:] < np.maximum.accumulate(V)[:-1]
        a.plot(f, self.d, "-", color=ls.K)
        a.plot(f[~low], self.d[~low], "s", color=ls.K, label="at or above earlier maximum")
        a.plot(f[low], self.d[low], "o", color=ls.R, label="below earlier maximum")
        a.set(xlabel="Frame", ylabel="Wall displacement (nm/frame)", ylim=(0, 28))
        a.legend(loc="upper right")
        return self.save(fig, "displacement")

    def movie(self):
        c, s = self.c, self.z["HH_grn"]
        frames = self.dir / "movie"
        frames.mkdir()
        for i in range(self.n):
            fig, ax = maps(2, 9.6, 5.4)
            for a, x, t in zip(ax[0], (c.favored[i], s[i]), ("Measured", "Model")):
                a.imshow(x, cmap=STATE, vmin=0, vmax=1, **self.kw)
                self.boundary(a)
                a.set(title=t, xlabel="x (µm)")
            ax[0, 0].set_ylabel("y (µm)")
            fig.supxlabel(f"Frame {i}, bias {c.bias[i]:.1f} V")
            fig.savefig(frames / f"{i:03d}.png", dpi=200)
            plt.close(fig)
        out = OUT / "switching_movie.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", str(frames / "%03d.png"), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-r", "24", str(out)], check=True)
        return out, frames / "000.png"


SCRIPT = [
    ("Grain-dependent ferroelectric domain growth", 14,
     "Hello, my name is Zexu Chen, from The Ohio State University. This project is for Challenge 2.1. The question is what controls where "
     "and when a ferroelectric domain switches in lead zirconate titanate (PZT) ceramics."),
    ("Time-resolved PFM images", 18,
     "We used the time-resolved piezoresponse force microscopy (PFM) images of series HH. The bias increases from 1 to 11.5 volts, with several decreases in between. "
     "Blue is the polarization favored by the positive bias, and it grows during the experiment."),
    ("Switching by domain growth", 25,
     "For each pixel, we measured the bias at which it switches. About 99 percent of the newly switched area is connected to the favored area of "
     "the previous frame, compared with 15 percent for random placement. The second series, CC, gives a similar result, with 98 percent compared with 33 percent. Therefore, switching occurs mainly by the growth of existing domains."),
    ("Wall velocity and bias history", 14,
     "The wall velocity is not determined by the bias alone. When the same bias is applied again, the walls move about half as fast. "
     "This suggests that weakly pinned wall segments move first."),
    ("Wall motion below maximum bias", 17,
     "The walls also keep moving when the bias is below its earlier maximum. In frames 22 to 31, they move at about 8 nanometers per frame, "
     "which is far above the noise level. Therefore, switching does not require a new maximum in bias."),
    ("Phase-field model", 19,
     "We then developed a phase-field model and solved it with our own C code. It starts from the first measured image. "
     "A random well depth pins the walls, and each grain has its own field factor, which is similar to the Schmid factor."),
    ("Measured and simulated switching", 19,
     "With a uniform field, the right grain switches almost completely, which is not observed. With a field factor for each grain, a large area "
     "remains unswitched, as in the measurement. This model also predicts the switching sequence better than the distance to the initial domains."),
    ("Domain evolution", 22,
     "This movie compares the measured and the simulated domain evolution in all 39 frames. The model captures which grains switch. However, "
     "below the maximum bias its walls move at only about 3 nanometers per frame, and adding thermal noise did not improve this."),
    ("Data and code", 18,
     "The field factors are fitted, so orientation measurements are needed to test them. The agreement with series CC is still limited, and the model needs to be improved for this series. The data and the code are openly available. "
     "Thank you for watching."),
]


def slides(f):
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    made = []

    def text(s, lines, x, y, w, h, size=18):
        tf = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        tf.word_wrap = True
        for i, line in enumerate(lines):
            assert len(line.split()) <= 5, line
            q = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            q.space_after = Pt(10)
            for j, part in enumerate(line.split("*")):      # *red*
                r = q.add_run()
                r.text = part
                r.font.name, r.font.size = "Arial", Pt(size)
                r.font.color.rgb = RGBColor(0xC0, 0, 0) if j % 2 else RGBColor(0, 0, 0)

    def picture(s, path, x, y, w, alt):
        s.shapes.add_picture(str(path), Inches(x), Inches(y), width=Inches(w))._element.nvPicPr.cNvPr.set("descr", alt)

    for title, _, words in SCRIPT:
        s = prs.slides.add_slide(prs.slide_layouts[5])       # title only
        t = s.shapes.title
        t.left, t.top, t.width, t.height = Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.7)
        t.text_frame.text = title
        q = t.text_frame.paragraphs[0]
        q.alignment = 1
        q.runs[0].font.name, q.runs[0].font.size, q.runs[0].font.color.rgb = "Arial", Pt(24), RGBColor(0, 0, 0)
        s.notes_slide.notes_text_frame.text = words
        first = not made
        if not first:
            picture(s, ASSETS / "osu_logo.png", 10.4, 0.42, 2.35, "The Ohio State University")
        line = s.shapes.add_shape(1, Inches(0.6), Inches(3.3 if first else 1.05), Inches(6.6 if first else 12.15), Inches(0.035))
        line.fill.solid()
        line.fill.fore_color.rgb = SCARLET
        line.line.fill.background()
        line.shadow.inherit = False
        made.append(s)

    s = made[0]
    s.shapes.title.top, s.shapes.title.width, s.shapes.title.height = Inches(2.4), Inches(7.0), Inches(0.7)
    picture(s, ASSETS / "osu_logo.png", 0.65, 0.6, 3.9, "The Ohio State University")
    text(s, ["Zexu Chen", "Microscopy Hackathon 3", "Challenge 2.1"], 0.6, 3.6, 5.6, 2)
    picture(s, f.switching(["Measured"], 6.0), 7.5, 1.4, 5.6, "Measured switching bias of each pixel")
    picture(made[1], f.states(), 0.6, 1.5, 7.6, "Polarization state in the first and last frame")
    picture(made[1], f.bias(), 8.4, 1.6, 4.4, "Tip bias in each frame")
    picture(made[2], f.switching(["Measured"], 6.0), 0.8, 1.5, 6.8, "Measured switching bias of each pixel")
    text(made[2], ["Newly switched area", "connected to existing domains:", "Series HH: *99%* (random 15%)", "Series CC: *98%* (random 33%)"], 8.2, 2.6, 4.8, 3)
    picture(made[3], f.visits(), 0.8, 1.4, 7.4, "Wall displacement against bias by visit")
    text(made[3], ["Same bias, later visit:", "*about half* the velocity"], 8.8, 3.0, 4.2, 2)
    picture(made[4], f.displacement(), 0.8, 1.4, 8.0, "Measured wall displacement per frame")
    text(made[4], ["Bias below earlier maximum", "(frames 22 to 31):", "*7.9 nm/frame*", "Noise level: 0.04 nm/frame"], 9.2, 2.6, 3.9, 3)
    picture(made[5], f.equation(), 2.6, 1.2, 8.0, "Phase-field equation")
    picture(made[5], f.inputs(), 0.6, 2.4, 12.1, "Model inputs: first image, well depth, field factor")
    picture(made[6], f.switching(["Measured", "Uniform field", "Field per grain"], 12.1), 0.6, 1.2, 12.1, "Measured and simulated switching bias")
    text(made[6], ["Rank correlation, switching sequence: *0.52*"], 0.6, 6.1, 6, 0.5)
    text(made[6], ["Distance alone: 0.39"], 7.2, 6.1, 5, 0.5)
    mp4, poster = f.movie()
    made[7].shapes.add_movie(str(mp4), Inches(1.87), Inches(1.25), Inches(9.6), Inches(5.4), poster_frame_image=str(poster), mime_type="video/mp4")
    text(made[7], ["Wall motion, frames 22–31:"], 1.87, 6.8, 3.6, 0.5)
    text(made[7], ["measured 7.9 nm/frame"], 5.6, 6.8, 3.4, 0.5)
    text(made[7], ["model 3.1 nm/frame"], 8.8, 6.8, 3.2, 0.5)
    for x, name, label, link in ((0.9, "qr_code", "Code (MIT License)", "github.com/chen1923/ mic-hackathon3-pzt-domains"),
                                 (5.1, "qr_website", "Personal website", "chen1923.github.io")):
        picture(made[8], ASSETS / f"{name}.png", x, 1.7, 2.9, f"QR code: {link.replace(' ', '')}")
        text(made[8], [label], x, 4.75, 3.9, 0.5)
        text(made[8], link.split(), x, 5.2, 4.1, 0.8, 14)
    text(made[8], ["Data:", "R. Proksch, Zenodo", "doi 10.5281/zenodo.23320090"], 9.2, 2.2, 3.9, 2)
    prs.core_properties.author, prs.core_properties.title = "Zexu Chen", SCRIPT[0][0]
    prs.save(OUT / "slides.pptx")


def transcript():
    d = Document()
    s = d.sections[0]
    s.page_width, s.page_height = DInches(8.27), DInches(11.69)
    s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = DInches(1)
    for name in ("Normal", "Heading 1"):
        st = d.styles[name]
        st.font.name, st.font.size, st.font.color.rgb, st.font.bold = "Times New Roman", DPt(12), DRGB(0, 0, 0), name != "Normal"
        rf = st.element.get_or_add_rPr().get_or_add_rFonts()
        for a in [a for a in rf.attrib if "Theme" in a]:
            del rf.attrib[a]
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), "Times New Roman")
        st.paragraph_format.space_before, st.paragraph_format.space_after = DPt(8 if name != "Normal" else 0), DPt(0)
        st.paragraph_format.line_spacing = 1.0
    start = 0
    for i, (title, seconds, words) in enumerate(SCRIPT, start=1):
        title = title.replace("PFM", "piezoresponse force microscopy (PFM)")
        end = start + seconds
        d.add_paragraph(f"Slide {i}. {title} ({start // 60}:{start % 60:02d}–{end // 60}:{end % 60:02d})", style="Heading 1")
        d.add_paragraph(words).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        start = end
    d.core_properties.author, d.core_properties.title, d.core_properties.comments = "Zexu Chen", "Video transcript", ""
    d.save(OUT / "transcript.docx")
    for t, sec, w in SCRIPT:
        print(f"{t:45s} {len(w.split()):3d} words {sec:3d} s  {60 * len(w.split()) / sec:.0f} words/min")
    print(f"total {sum(len(w.split()) for _, _, w in SCRIPT)} words, {start} s")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        slides(Figures(tmp))
    transcript()
