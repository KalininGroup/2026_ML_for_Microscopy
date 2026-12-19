"""LaminaCaliper: measure a basement membrane in an electron micrograph and see where to look.

One path: tissue -> image -> scale -> membrane line -> results. The measurement is in core.py
(two dark lines, lung) and other_membranes.py (one dark band); nothing here changes a value.
The previous interface is app_classic.py.

Run from the project folder:
    python -m streamlit run app/app.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw

import app_logic as logic
import core
import flags
import loading
import other_membranes as other
import parallel
import prototypes as proto
from compare_canvas import compare_canvas  # noqa: F401  (kept for the classic screen)
from draw_canvas import draw_canvas
from methods_canvas import methods_canvas
from place_picker import place_picker

LUNG, BAND = "Lung", "Kidney or other"
AUTO, DOCTOR, DRAW, PREPARED = "Automatic", "Doctor's marking", "Draw it myself", "Prepared example"
KIDNEY_IMAGE = logic.DATA_ROOT / "other_organs/wellcome_B0008764/B0008764_mouse_glomerulus.jpg"
KIDNEY_LINES = logic.ROOT / "results/other_organs/kidney_lines_by_claude.json"
KIDNEY_PX = 14500 / 2200
COLOURS = {"thicker": "#ff3b30", "thinner": "#2a8cff", "possible break": "#c44dff"}
UNREAD, TYPICAL = "#1a1a1a", "#f2f2f2"

st.set_page_config(page_title="LaminaCaliper", layout="wide")

loading.show()          # one of five small animations while the page is working


# ------------------------------------------------------------ cached work
@st.cache_data(max_entries=10)
def load(name, data, folder):
    img, px, note, mask, origin = logic.load_marked(name, data, folder)
    doctor = None
    if mask is not None:
        doctor = dict(lines=[np.round(l, 1).tolist() for l in logic.skeleton_lines(mask)],
                      origin=origin, band=logic.band_layer(mask))
    return img, px, note, logic.data_url(img), doctor, mask


@st.cache_data(max_entries=12, show_spinner="Looking for the membrane...")
def detector_for(image_id, px, fold, _img):
    import find_membrane
    lines, _ = find_membrane.propose(_img, px, fold)
    return [line.tolist() for line in lines]


@st.cache_data(max_entries=16, show_spinner="Measuring...")
def ruler_for(image_id, px, lines_text, _img, _lines):
    r = parallel.measure_lines(_img, px, _lines, logic.HALF_WIDTH_NM, logic.STEP_NM)
    return r, (flags.find(r) if r["n_used"] else [])


@st.cache_data(max_entries=8, show_spinner="Reading the dark band...")
def band_for(image_id, px, lines_text, _img, _lines):
    used = [other.centre_on_band(_img, px, l) for l in _lines]
    r = parallel.measure_lines(_img, px, used, logic.HALF_WIDTH_NM, logic.STEP_NM)
    return used, r, other.band_width(_img, r)


@st.cache_data(max_entries=12, show_spinner="Measuring at every pixel...")
def mask_for(image_id, px, lines_text, _img, _lines, _expert):
    return proto.mask_report(_img, px, _lines, _expert, measure=parallel.measure_lines)


@st.cache_data(max_entries=24, show_spinner="Drawing the report...")
def page_for(image_id, px, lines_text, kind, title, line_from, source, _img, _r, _b):
    fig = (proto.fingerprint_figure(_img, _r, title, line_from, source) if kind == LUNG
           else proto.band_page(_img, _r, _b, title, line_from, source))
    return proto.figure_bytes(fig, "png"), proto.figure_bytes(fig, "pdf")


@st.cache_data(max_entries=12, show_spinner="Running the ridge filter...")
def filter_for(image_id, px, fold, _img):
    import line_finders
    pred = line_finders.ridge_pixels(_img, px, fold)
    return logic.filter_layer(pred), line_finders.native_points(pred, _img.shape)


@st.cache_data(max_entries=12, show_spinner="Building the hybrid line...")
def hybrid_for(image_id, px, fold, _img):
    import line_finders
    _, ridge_xy = filter_for(image_id, px, fold, _img)
    detector = [np.asarray(line) for line in detector_for(image_id, px, fold, _img)]
    lines, share = line_finders.hybrid(_img, px, detector, ridge_xy)
    return [line.tolist() for line in lines], share


def stored(path):
    """A results file of this project, or None."""
    p = logic.ROOT / "results" / path
    return json.loads(p.read_text()) if p.is_file() else None


# ------------------------------------------------------------ the formulas behind the numbers
HELP = {
    "sep": "**Separation** = distance between the centres of the two dark lines, at each place "
           "$i$: $s_i = t_{R,i} - t_{L,i}$ (each line = centre of a Gaussian fitted to the dip in "
           "brightness).\n\nShown: the **median** of all readable places.\n\nNot proven to equal "
           "membrane thickness; not corrected for slanted cutting.",
    "iqr": "$[P_{25}, P_{75}]$ of $s_i$: half of the places lie inside.",
    "read": "$|U| / N$ : places where two clear dark lines were found, out of all $N$ places "
            "(one every 25 nm). A refused place is not proof of a gap.",
    "len": "$N \\times 25$ nm. The median depends on which stretch was traced.",
    "mean": "Arithmetic mean $A = \\frac{1}{n}\\sum s_i$ . Sensitive to a few very wide places.",
    "harm": "Harmonic mean $H = n \\,/ \\sum (1/s_i)$ . Ruled by the thin places (used for gas "
            "exchange); a single tiny reading can pull it down.",
    "med": "The middle value of the sorted $s_i$.",
    "sd": "$\\sqrt{\\frac{1}{n-1}\\sum (s_i - A)^2}$ . Spread between places of this image, not "
          "between patients.",
    "band": "**Width of the dark band.** The brightness profile is averaged over 300 nm of "
            "membrane. On each side the edge $e$ is the nearest strong step "
            "$J(e) = \\overline{y}_{30\\,nm outside} - \\overline{y}_{30\\,nm inside}$ ; "
            "width $= e_R - e_L$. Shown: the median.\n\nDark band only, not the whole membrane.",
}


def thick_help():
    return ("Local width $w_i$ = median of $s_j$ within ±150 nm. **Thicker** if $w_i > 1.25\\,M$, "
            "**thinner** if $w_i < 0.75\\,M$, where $M$ is this membrane's median. Listed from "
            "500 nm: stretches that long were 6 times rarer on random lines than on membrane.\n\n"
            "It compares a stretch with the **rest of the same membrane**: a membrane that is "
            "thick everywhere is not flagged.")


def break_help():
    ev = stored("prototypes/flag_check.json")
    tail = ""
    if ev:
        at = [t for d in ev.values() for t in d["table"] if t["gap_nm"] == 500]
        tail = (f"\n\nTest with 500 nm of membrane erased: found "
                f"{100 * min(t['found'] for t in at):.0f}-{100 * max(t['found'] for t in at):.0f}% "
                f"of the gaps; flagged {100 * min(t['false'] for t in at):.0f}-"
                f"{100 * max(t['false'] for t in at):.0f}% of intact stretches too. "
                "**No flag does not mean the membrane is whole.**")
    return ("$c_i$ = correlation of the brightness profile around place $i$ (±100 nm) with this "
            "membrane's average profile. Flagged where $c_i$ is among its lowest 5% for at least "
            "100 nm: the tissue there does not look like the rest." + tail)


# a tab that is closed is not drawn; keep what was chosen on it
for k in list(st.session_state):
    if str(k).startswith(("show-", "mask-", "crop-", "zoom-", "cmp-mode-")):
        st.session_state[k] = st.session_state[k]

# ------------------------------------------------------------ sidebar: the four steps
with st.sidebar:
    st.markdown("### 1 · Tissue")
    tissue = st.radio("Tissue", [LUNG, BAND], label_visibility="collapsed", key="tissue",
                      help="**Lung**: the membrane shows two thin dark lines; the distance between "
                           "them is measured.\n\n**Kidney or other**: the membrane is one dark "
                           "band; its width is measured (experimental).")
    st.markdown("### 2 · Image")
    name = data = folder = None
    examples = logic.list_marked() if tissue == LUNG else ([KIDNEY_IMAGE] if KIDNEY_IMAGE.is_file() else [])
    how_open = st.radio("Source", ["Example", "My file"], horizontal=True, label_visibility="collapsed")
    if how_open == "Example":
        chosen = st.selectbox("Image", examples, index=None, placeholder="Choose an image",
                              label_visibility="collapsed", key=f"example-{tissue}",
                              format_func=lambda p: "Mouse kidney (Wellcome, CC BY 4.0)"
                              if p == KIDNEY_IMAGE else logic.label(p))
        if chosen:
            name, data, folder = chosen.name, chosen.read_bytes(), str(chosen.parent)
    else:
        up = st.file_uploader("NeXus, TIF, PNG or JPG", type=["nxs", "h5", "tif", "tiff", "png", "jpg"])
        local = st.text_input("or a file path on this computer")
        if up is not None:
            name, data = logic.read_upload(up)
        elif local.strip():
            path = Path(local.strip().strip("'\"")).expanduser()
            if path.is_file():
                name, data, folder = path.name, path.read_bytes(), str(path.parent)
            else:
                st.error("No file at this path.")

head = st.container()
head.title("LaminaCaliper")
head.caption("Basement-membrane measurement in electron micrographs")
head.badge("Research prototype · not a diagnostic device", color="orange")

intro = st.empty()          # cleared as soon as an image is chosen, so no card lingers
if data is None:
    with intro.container():
        a, b, c = st.columns(3)
        with a.container(border=True):
            st.markdown("#### Measure\nWidth of a basement membrane at hundreds of places, not six. "
                        "Every number shows its formula under **?**")
        with b.container(border=True):
            st.markdown("#### Point out\nStretches that are thicker, thinner or unlike the rest, with "
                        "what published studies link to such changes.")
        with c.container(border=True):
            st.markdown("#### Where it could help\nStudies of diabetes (lung, kidney), inherited kidney "
                        "disease, tumour invasion; screening many TEM images before an expert looks.")
        st.info("Start in the left panel: **1** tissue, **2** image.")
    st.stop()
intro.empty()

img, meta_px, meta_note, url, doctor, mask = load(name, data, folder)
image_id = hashlib.md5(data).hexdigest()[:10]
number = logic.image_number(name)
is_kidney_example = folder is not None and Path(folder) == KIDNEY_IMAGE.parent
if number in logic.TEST_IMAGES:
    head.badge("Held-out test image", color="violet",
               help="Kept unseen while the tool was built, then checked once. See Method & tests.")

with st.sidebar:
    st.markdown("### 3 · Scale")
    px = source = None
    segment_key = f"segment-{image_id}"
    if meta_px:
        px, source = meta_px, meta_note
    elif is_kidney_example:
        px, source = KIDNEY_PX, "author's statement: the image is 14.5 µm long (not a calibration)"
    else:
        how = st.radio("Pixel size", ["Type it in", "Scale bar"], horizontal=True)
        if how == "Type it in":
            value = st.number_input("nm per pixel", 0.0, 1000.0, 0.0, format="%.4f")
            px, source = (value or None), "typed in by the user"
        else:
            length = st.number_input("Printed length of the bar", 0.0, 1e6, 0.0)
            unit = st.selectbox("Unit", ["nm", "µm"])
            seg = st.session_state.get(segment_key, [])
            if len(seg) == 2 and length > 0:
                try:
                    px = logic.pixel_size_from_bar(seg, length, unit)
                    source = f"scale bar: {length:g} {unit}"
                except ValueError as e:
                    st.error(str(e))
    if px:
        st.success(f"{px:.3f} nm per pixel", icon="📏")
        st.caption(source)
    else:
        st.warning("Set the pixel size to measure.")

st.session_state["lc-px"] = px            # for the scale bar on the pictures
if px is None:
    if st.session_state.get(segment_key) is not None or not meta_px:
        st.markdown("**Click the two ends of the scale bar**, or type the pixel size on the left.")
        _, seg, _ = draw_canvas(url, "calibrate", None, f"scale-{image_id}", [],
                                st.session_state.get(segment_key, []), auto=[])
        if seg != st.session_state.get(segment_key, []):
            st.session_state[segment_key] = seg
            st.rerun()
    st.stop()

# ------------------------------------------------------------ 4: which line
lines_key = f"lines-{image_id}"
options = []
if tissue == LUNG:
    options.append(AUTO)
if doctor:
    options.append(DOCTOR)
if is_kidney_example and KIDNEY_LINES.is_file():
    options.append(PREPARED)
options.append(DRAW)
with st.sidebar:
    st.markdown("### 4 · Membrane line")
    which = st.radio("Line", options, label_visibility="collapsed", key=f"line-{image_id}-{tissue}")
if px > 10:
    st.warning(f"{px:.1f} nm per pixel is too coarse: the structure cannot be resolved.")

choice = logic.model_choice(img, name)
if which == AUTO:
    lines = detector_for(image_id, px, choice["fold"], img)
    line_from = f"automatic (model trained without TEM {choice['fold']})"
    def _edit_automatic(auto_lines=lines, key_lines=lines_key, key_done=f"measured-{image_id}",
                        key_radio=f"line-{image_id}-{tissue}", tolerance_px=max(2.0, 15.0 / px)):
        """Hand the automatic line to the drawing editor as a few movable points.

        Each line is reduced with the Douglas-Peucker rule (largest allowed deviation 15 nm), so a
        line of several hundred points becomes a few dozen that can be dragged by hand."""
        from skimage.measure import approximate_polygon
        few = [approximate_polygon(np.asarray(l, float), tolerance_px).round(1).tolist()
               for l in auto_lines]
        st.session_state[key_lines] = few      # the points shown in the editor
        st.session_state[key_done] = few       # and measured at once, nothing to press
        st.session_state[key_radio] = DRAW     # switch the sidebar to "Draw it myself"

    note, edit, more = st.columns([5, 1.4, 1])
    note.markdown("🟣 **Automatic line.** Check that it follows the membrane; if not, press "
                  "*Edit this line* and move its points, or choose *Draw it myself*.")
    edit.button("Edit this line", on_click=_edit_automatic,
                help="Opens the line in the drawing editor as a few points you can drag, add or "
                     "delete. The results are updated when you press Measure.")
    with more.popover("How reliable?"):
        st.markdown(logic.auto_notice(px))
        st.caption(choice["text"])
elif which == DOCTOR:
    lines, line_from = doctor["lines"], "middle of the doctor's marking"
    st.session_state[f"seen-{image_id}"] = True
elif which == PREPARED:
    lines = json.loads(KIDNEY_LINES.read_text())
    line_from = "prepared example, traced by an AI assistant, not by an expert"
    st.caption("🟡 " + line_from[0].upper() + line_from[1:] + ".")
else:
    draft = st.session_state.get(lines_key, [])
    done_key = f"measured-{image_id}"
    with st.expander("Draw or correct the line", expanded=True):
        st.caption("Click along the middle of the membrane, then press **Measure**. More points "
                   "follow curves better; **New line** starts another stretch.")
        new_lines, _, _ = draw_canvas(url, "line", None, f"draw-{image_id}", draft,
                                      st.session_state.get(segment_key, []), auto=[False] * len(draft))
        if new_lines != draft:
            st.session_state[lines_key] = new_lines
            st.rerun()
        ready = [l for l in draft if len(l) > 1]
        if st.button("Measure", type="primary", disabled=not ready):
            st.session_state[done_key] = ready
            st.rerun()
    lines = st.session_state.get(done_key, [])
    if lines and lines != [l for l in draft if len(l) > 1]:
        st.caption("The line was changed: press **Measure** again to update the results below.")
    line_from = "drawn by hand"
if not lines:
    st.info("No line yet." if which == DRAW else "The automatic search found no membrane here. "
            "Choose **Draw it myself**.")
    st.stop()
lines = [np.asarray(l, float) for l in lines]
key = str([l.round(1).tolist() for l in lines])


def zoom(at, r, colour):
    """A 1.2 µm square around one flagged stretch, with the stretch drawn on it."""
    mid = r["xy"][at[len(at) // 2]]
    row, col, side = proto.centred_crop(img.shape, px, mid)
    pic = Image.fromarray(logic.to_8bit(img)[row:row + side, col:col + side]).convert("RGB")
    k = 600 / side
    pic = pic.resize((600, 600), Image.BICUBIC)
    d = ImageDraw.Draw(pic)
    pts = [((x - col) * k, (y - row) * k) for x, y in r["xy"][at]]
    d.line(pts, fill=colour, width=3)
    bar = 200 / px * k
    d.rectangle([600 - bar - 30, 560, 590, 595], fill=(255, 255, 255))
    d.rectangle([600 - bar - 20, 578, 580, 586], fill=(0, 0, 0))
    d.text((580 - bar / 2, 564), "200 nm", fill=(0, 0, 0), anchor="mt")
    return pic


def look_here(found, r, kind_of_tissue):
    """The list of flagged stretches, each with its rule and what studies report."""
    st.subheader(f"Look here ({len(found)})")
    if not found:
        st.success("No stretch stands out from the rest of this membrane. That is **not** proof "
                   "that the membrane is normal or unbroken.")
        return
    left, right = st.columns([3, 2])
    with left:
        for i, f in enumerate(found, 1):
            what = (f"{f['kind'].capitalize()}" if f["change"] is None else
                    f"{f['kind'].capitalize()}: {100 * f['change']:+.0f}% from this membrane's usual")
            with st.container(border=True):
                a, b = st.columns([3, 1])
                a.markdown(f"<span style='color:{COLOURS[f['kind']]};font-size:1.3em'>●</span> "
                           f"**{i}. {what}**<br><span style='color:gray'>line {f['line']}, "
                           f"{f['start_um']:.1f} µm from its start, {f['length_nm']:.0f} nm long</span>",
                           unsafe_allow_html=True)
                with b.popover("?"):
                    st.markdown(break_help() if f["kind"] == "possible break" else thick_help())
                    said = flags.ASSOCIATED.get((kind_of_tissue, f["kind"]))
                    if said:
                        st.markdown("---\n**In published studies, such a change is seen in:**\n\n" + said)
                    st.caption("Context, not a diagnosis. This image alone cannot tell disease from "
                               "normal variation or from the way the tissue was cut. Further "
                               "examination by a specialist may be warranted.")
    with right:
        at = st.selectbox("Zoom to", range(len(found)), key=f"zoom-{image_id}",
                          format_func=lambda i: f"{i + 1}. {found[i]['kind']}")
        st.image(zoom(found[at]["at"], r, COLOURS[found[at]["kind"]]), width="stretch")


def result_map(r, found, key_name):
    """The whole image with every place coloured by what it is."""
    groups = [dict(colour=TYPICAL, width=2, lines=[np.round(l, 1).tolist() for l in lines]),
              dict(colour=UNREAD, width=5, lines=proto.segments(r, r["rejected"]))]
    for f in found:
        groups.append(dict(colour=COLOURS[f["kind"]], width=10,
                           lines=[np.round(r["xy"][f["at"]], 1).tolist()]))
    methods_canvas(url, [], groups, key=key_name)
    legend = [(TYPICAL, "typical"), (COLOURS["thicker"], "thicker"), (COLOURS["thinner"], "thinner")]
    if tissue == LUNG:                                     # the break rule was tested on lung only
        legend.append((COLOURS["possible break"], "possible break"))
    legend.append((UNREAD, "could not be read"))
    st.markdown(" &nbsp; ".join(f"<span style='color:{c};font-size:1.3em;text-shadow:0 0 1px #000'>"
                                f"━</span> {t}" for c, t in legend), unsafe_allow_html=True)


def limits(items):
    with st.expander("What this cannot tell you"):
        st.markdown("\n".join(f"- {x}" for x in items))


@st.fragment
def evidence(r):
    """One place explained; moving its slider redraws only this part."""
    st.markdown("#### How one value is read")
    pos_key = f"position-{image_id}"
    if not 1 <= st.session_state.get(pos_key, 0) <= len(u):
        st.session_state[pos_key] = logic.example_position(r) + 1
    i = st.session_state[pos_key] - 1
    _, middle, _ = st.columns([1, 5, 1])
    with middle:
        place_picker(url, logic.place_data(r), i, pos_key)
    st.pyplot(logic.profile_figure(r, i, img))


def method_tab():
    """How it works, what was tested, where it could be used."""
    st.markdown("#### How it works")
    st.markdown("1. A line along the membrane (automatic, the doctor's, or yours).\n"
                "2. Every 25 nm, the brightness **across** the line is read.\n"
                "3. **Lung:** find the two dark dips, $s_i = t_R - t_L$. "
                "**One-band membranes:** find the two edges of the dark band.\n\n"
                "The **measurement is not trained**: it can be adapted to a new tissue, and must "
                "then be tested again. Only the automatic line uses a trained network.")
    st.markdown("#### Tests")
    test = stored("test_final/test_final.json")
    if test:
        st.markdown("**Three images never used while building it (checked once, 2026-12-17)**, "
                    "automatic line against the doctor's:")
        st.dataframe([{"image": r["image"], "nm per pixel": r["px_nm"],
                       "doctor (nm)": round(r["matched_doctor"], 1), "app (nm)": round(r["matched_auto"], 1),
                       "difference (nm)": round(r["matched_diff"], 1), "centreline F1 @ 50 nm": round(r["f1"], 2),
                       "random lines further off": f"{100 * r['random_further_share']:.0f}%"}
                      for r in test["rows"]], hide_index=True)
        st.caption("Same stretches of membrane. 'Random lines further off': share of 20 sets of "
                   "random lines that disagree with the doctor more than the app does; near 100% "
                   "means the agreement is informative. TEM 46 (70%) is weak.")
    st.markdown("- Drawn pictures with known width: two-line ruler median error about 1 nm on "
                "clear lines, up to 10 nm on faint ones; one-band rule 1-4 nm.\n"
                "- One mouse kidney image: one-band width 78 nm, 93-95% of places read, against "
                "40-49% on random lines. No expert has checked it.")
    st.markdown("#### Where it could be used")
    st.markdown("- **Diabetes research** (lung, kidney): follow membrane thickness across many "
                "places and patients.\n- **Kidney pathology** (thin or thick membranes), after "
                "validation against experts.\n- **Tumour invasion studies**: pointing to places to "
                "check for breaks (still weak).\n- **Pre-screening** large TEM sets so an expert "
                "looks at the flagged stretches first.")


# ------------------------------------------------------------ results: one-dark-band tissue
if tissue == BAND:
    used_lines, r, b = band_for(image_id, px, key, img, lines)
    if b["used"].sum() < 2:
        st.error("No dark band could be read along this line.")
        st.stop()
    w = b["width"][b["used"]]
    rb = dict(r, sep_nm=b["width"], used=b["used"], rejected=~b["used"], n_used=int(b["used"].sum()),
              n_rejected=int((~b["used"]).sum()), median_sep_nm=float(np.median(w)))
    f = proto.width_flags(rb)
    found = []
    for kind, flag in (("thicker", f["thick"]), ("thinner", f["thin"])):
        for at in flags.runs(flag, rb, flags.LOOK_NM):
            start = rb["pos_um"][rb["line"] == rb["line"][at[0]]][0]
            found.append(dict(kind=kind, at=at, line=int(rb["line"][at[0]]) + 1,
                              start_um=float(rb["pos_um"][at[0]] - start),
                              length_nm=float(len(at) * rb["step_nm"]),
                              change=float(np.nanmean(f["w"][at]) / f["ref"] - 1)))
    st.badge("One-band method: experimental, not checked by an expert", color="orange")
    tab_sum, tab_num, tab_rep, tab_how = st.tabs(["Summary", "Measurements", "Report", "Method & tests"],
                                                  key="tabs-band", on_change="rerun")
    if tab_sum.open:          # only the open tab is computed
        with tab_sum:
            a, c, d, e = st.columns(4)
            a.metric("Band width", f"{np.median(w):.0f} nm", help=HELP["band"], border=True)
            c.metric("Middle half, nm", f"{np.percentile(w, 25):.0f}–{np.percentile(w, 75):.0f}",
                     help=HELP["iqr"], border=True)
            d.metric("Readable", f"{100 * b['used'].mean():.0f}%", border=True,
                     help="Share of sampled positions where both edges of the dark band were found.")
            e.metric("Length", f"{len(b['used']) * logic.STEP_NM / 1000:.1f} µm",
                     help=HELP["len"], border=True)
            result_map(rb, found, f"map-{image_id}-band")
            look_here(found, rb, "band")
            limits(["It is the dark band only, not the membrane as pathologists measure it.",
                    "Possible breaks are not flagged here: that rule was not tested on this tissue.",
                    "Each value covers 300 nm, so short local changes are averaged away.",
                    "Where the membrane is folded, the edges scatter and a flag there is doubtful."])
    if tab_num.open:          # only the open tab is computed
        with tab_num:
            m = proto.three_means(w)
            a, c, d = st.columns(3)
            a.metric("Median", f"{m['median']:.0f} nm", help=HELP["med"])
            c.metric("Arithmetic mean", f"{m['arithmetic']:.0f} nm", help=HELP["mean"])
            d.metric("Harmonic mean", f"{m['harmonic']:.0f} nm", help=HELP["harm"])
            st.pyplot(proto.band_figure(r, b))
            st.markdown("**Edges found** (zoom in to check them)")
            methods_canvas(url, [], proto.band_groups(r, b, used_lines), key=f"edges-{image_id}")
    if tab_rep.open:          # only the open tab is computed
        with tab_rep:
            png, pdf = page_for(image_id, px, key, BAND, f"file: {name}", line_from, source, img, r, b)
            a, c = st.columns(2)
            a.download_button("Download PDF", pdf, f"{Path(name).stem}_report.pdf", "application/pdf")
            c.download_button("Download PNG", png, f"{Path(name).stem}_report.png", "image/png")
            st.image(png, width=850)
    if tab_how.open:          # only the open tab is computed
        with tab_how:
            method_tab()
    st.stop()

# ------------------------------------------------------------ results: lung
try:
    r, found = ruler_for(image_id, px, key, img, lines)
except ValueError as e:
    st.error(str(e))
    st.stop()
if not r["n_used"]:
    st.error("No place could be measured along this line.")
    st.stop()
u = r["used"]
s = r["sep_nm"][u]
rejected = r["n_rejected"] / len(u)

tab_sum, tab_num, tab_mask, tab_rep, tab_cmp, tab_how = st.tabs(
    ["Summary", "Measurements", "Mask", "Report", "Compare", "Method & tests"],
    key="tabs-lung", on_change="rerun")

if tab_sum.open:          # only the open tab is computed
    with tab_sum:
        a, b, c, d = st.columns(4)
        a.metric("Separation", f"{r['median_sep_nm']:.0f} nm", help=HELP["sep"], border=True)
        b.metric("Middle half, nm", f"{np.percentile(s, 25):.0f}–{np.percentile(s, 75):.0f}",
                 help=HELP["iqr"], border=True)
        c.metric("Readable", f"{100 * (1 - rejected):.0f}%", help=HELP["read"], border=True)
        d.metric("Length", f"{len(u) * logic.STEP_NM / 1000:.1f} µm", help=HELP["len"], border=True)
        if rejected >= 0.25:
            st.warning("A quarter or more of the places could not be read: check the line first.")
        result_map(r, found, f"map-{image_id}")
        look_here(found, r, "lung")
        limits(["Separation is not proven to be the membrane's thickness (the two lines may be the "
                "neighbouring cell membranes).",
                "A readable place is not proof of a membrane: 60-67% of erased places were still read.",
                "No flag does not mean the membrane is normal or unbroken.",
                "Images at 3.38 and 5.51 nm per pixel give different numbers; do not mix them."])

if tab_num.open:          # only the open tab is computed
    with tab_num:
        m = proto.three_means(s)
        sd = logic.mean_sd(r)[1]
        a, b, c, d = st.columns(4)
        a.metric("Median", f"{m['median']:.0f} nm", help=HELP["med"])
        b.metric("Arithmetic mean", f"{m['arithmetic']:.0f} nm", help=HELP["mean"])
        c.metric("Harmonic mean", f"{m['harmonic']:.0f} nm", help=HELP["harm"])
        d.metric("SD", f"{sd:.0f} nm", help=HELP["sd"])
        st.pyplot(logic.results_figure(r))
        evidence(r)
        st.download_button("Download every place (CSV)", logic.csv_text(r, name, source, line_from),
                           f"{Path(name).stem}_separation.csv", "text/csv")

if tab_mask.open:          # only the open tab is computed
    with tab_mask:
        expert = mask if doctor else None
        mk = mask_for(image_id, px, key, img, lines, expert)
        a, b, c = st.columns([2, 1, 1])
        at = a.selectbox("Crop", range(len(lines) + 1), key=f"crop-{image_id}",
                         format_func=lambda i: "Best overlap (automatic)" if i == 0 else f"Middle of line {i}")
        smooth = b.toggle("Smooth edges", key="mask-smooth",
                          help="Display only: running median over 100 nm of each edge.")
        fill = c.toggle("Fill short gaps", key="mask-fill",
                        help="Display only, shown in blue: interpolated over refused stretches up to "
                             "100 nm. Blue is not measured and can cover a real break.")
        box = (proto.best_crop(mk["mask"], expert, px) if at == 0 else
               proto.centred_crop(img.shape, px, lines[at - 1][len(lines[at - 1]) // 2]))
        shown_r = proto.smooth_edges(mk["result"], 100) if smooth else mk["result"]
        shown = proto.measured_mask(shown_r, img.shape) if smooth else mk["mask"]
        filled = None
        if fill:
            filled_r, _ = proto.fill_short(shown_r)
            filled = proto.measured_mask(filled_r, img.shape) & ~shown
            shown = shown | filled
        theirs, ours = proto.side_by_side(img, shown, expert, px, box, filled)
        if theirs is not None:      # the doctor's band is on screen: a later comparison is not blind
            st.session_state[f"seen-{image_id}"] = True
        st.caption("Smoothing and gap filling change only the picture. The overlap score and the "
                   "PNG export use the original measured mask.")
        left, right = st.columns(2)
        if theirs is not None:
            left.markdown("**Doctor's painted band**",
                          help="One width along the whole stroke: the drawing brush (14 or 27 pixels). "
                               "It does not show how the thickness changes along the membrane.")
            left.image(theirs, width="stretch")
        right.markdown("**Measured mask**", help="At every pixel of the line, the region between the "
                       "two dark-line centres: $L_i = x_i + t_{L,i}a_i$, $R_i = x_i + t_{R,i}a_i$. "
                       "Refused places stay open.")
        right.image(ours, width="stretch")
        st.image(proto.overview(img, lines, box, px=px), width=600, caption="Red square: the crop.")
        if "dice" in mk:
            st.metric("Overlap with the doctor's band (Dice)", f"{mk['dice']:.2f}",
                      help="$2|M \\cap E| / (|M| + |E|)$. Low is expected: the band has the brush's "
                           f"width; even perfectly centred it could reach only {mk['dice_max']:.2f}.")
        st.download_button("Download mask (PNG)", proto.mask_png(mk["mask"]),
                           f"{Path(name).stem}_mask.png", "image/png")

if tab_rep.open:          # only the open tab is computed
    with tab_rep:
        png, pdf = page_for(image_id, px, key, LUNG, f"file: {name}", line_from, source, img, r, None)
        a, b = st.columns(2)
        a.download_button("Download PDF", pdf, f"{Path(name).stem}_report.pdf", "application/pdf")
        b.download_button("Download PNG", png, f"{Path(name).stem}_report.png", "image/png")
        st.image(png, width=850)


def compare_finders():
    """Three ways of finding the membrane on one image."""
    show_doctor = False
    cols = st.columns(4)
    if doctor:
        show_doctor = cols[0].checkbox("Doctor's line", value=False, key="show-doctor",
                                       help=logic.DOCTOR_TEXT)
        if show_doctor:
            st.session_state[f"seen-{image_id}"] = True
    shown = {}
    short = {"detector": "Neural network", "filter": "Ridge filter", "hybrid": "Hybrid"}
    for col, (k, m) in zip(cols[1:], logic.METHODS.items()):
        shown[k] = col.checkbox(short[k], value=k == "detector", key=f"show-{k}", help=m["score"])
    fold = choice["fold"]
    layers, groups = [], []
    try:
        if shown["filter"]:
            layers.append(filter_for(image_id, px, fold, img)[0])
        if shown["detector"]:
            groups.append(dict(colour=logic.METHODS["detector"]["colour"], width=4,
                               lines=detector_for(image_id, px, fold, img)))
        if shown["hybrid"]:
            groups.append(dict(colour=logic.METHODS["hybrid"]["colour"], width=2,
                               lines=hybrid_for(image_id, px, fold, img)[0]))
    except Exception as e:                             # missing model or settings files
        st.error(f"This could not be computed: {e}")
        return
    if show_doctor:
        groups.append(dict(colour=logic.DOCTOR_COLOUR, width=5, dash=[14, 9], casing="#0b0b0b",
                           lines=doctor["lines"]))
    methods_canvas(url, layers, groups, key=f"methods-{image_id}")
    st.caption("🟢 dashed: doctor · 🟣 network · 🟠 filter · 🔵 hybrid")


def compare_own():
    """Your line against the doctor's: the doctor's stays hidden until you press Compare."""
    ck, rk = f"cmp-lines-{image_id}", f"cmp-result-{image_id}"
    own = st.session_state.get(ck, [])
    saved = st.session_state.get(rk)
    res = saved[1] if saved and saved[0] == (px, str(own)) else None
    st.markdown("Draw your line. The doctor's appears after you press **Compare**." if res is None
                else "**Green: the doctor's line. Yellow: yours.**")
    new, _, _ = draw_canvas(url, "line", None, f"cmp-canvas-{image_id}", own, [],
                            reference=None if res is None else doctor["lines"])
    if new != own:
        st.session_state[ck] = new
        st.session_state[f"blind-{image_id}"] = not st.session_state.get(f"seen-{image_id}", False)
        st.rerun()
    if own and st.button("Compare", type="primary"):
        try:
            st.session_state[rk] = ((px, str(own)), core.measure_lines(
                img, px, own, logic.HALF_WIDTH_NM, logic.STEP_NM))
            st.rerun()
        except ValueError as e:
            st.error(str(e))
    if res is None:
        return
    st.session_state[f"seen-{image_id}"] = True
    expert, _ = ruler_for(image_id, px, str(doctor["lines"]), img, doctor["lines"])
    if not res["n_used"] or not expert["n_used"]:
        st.error("No place could be measured on one of the lines.")
        return
    if not st.session_state.get(f"blind-{image_id}", False):
        st.warning("You had already seen the doctor's line, so this is not independent.")
    a, b, c = st.columns(3)
    a.metric("Doctor's line", f"{expert['median_sep_nm']:.1f} nm", help=HELP["sep"])
    b.metric("Your line", f"{res['median_sep_nm']:.1f} nm", help=HELP["sep"])
    c.metric("Difference", f"{res['median_sep_nm'] - expert['median_sep_nm']:+.1f} nm",
             help="A 25 nm sideways shift of a line alone moved the median by up to 30 nm, so a "
                  "difference of 30 nm or less does not show that either line is wrong.")
    st.pyplot(logic.compare_figure(expert, res))
    st.caption("These medians describe the whole lines traced, which may cover different stretches "
               "of membrane; their difference is not necessarily a measurement error.")


if tab_cmp.open:          # only the open tab is computed
    with tab_cmp:
        if doctor:
            mode = st.radio("Compare", ["Line finders", "My line with the doctor's"], horizontal=True,
                            label_visibility="collapsed", key=f"cmp-mode-{image_id}")
            if mode == "Line finders":
                compare_finders()
            else:
                compare_own()
        else:
            compare_finders()

if tab_how.open:          # only the open tab is computed
    with tab_how:
        method_tab()
