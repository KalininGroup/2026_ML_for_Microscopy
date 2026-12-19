"""Run with streamlit run app.py."""
from time import perf_counter
import hashlib
import io
import json

import streamlit as st
from PIL import Image
from download_model import DEMO, WEIGHTS
from src.segmentation import decode, load_model, segment
from src.membrane_analysis import assess
from src.visualization import overlay

st.set_page_config(page_title="TileBac • Membrane review", layout="wide")
from src.visualization import gap_detail, legend_items, legend_html, with_legend

st.markdown("""<style>
.block-container {max-width:1120px;padding:1.75rem 2rem 3rem}
[data-testid="stHeader"] {display:none}
[data-testid="stVerticalBlock"] {gap:.72rem}
[data-testid="stFileUploaderDropzone"] {background:white;border:1px dashed #9fb6bf}
[data-testid="stImage"] img {border-radius:10px}
.brand {display:flex;align-items:center;gap:12px;padding:0 0 16px;
        margin-bottom:8px;border-bottom:1px solid #d6e1e6}
.brand strong {letter-spacing:-1px;font-size:1.55rem;color:#03695f}
.brand span {font-size:1rem;color:#456173}
.brand i {width:27px;height:17px;border-radius:20px;transform:rotate(-30deg);
          border:3px solid #037c70;outline:1px solid #037c70;outline-offset:3px;margin:0 5px}
.counts {display:flex;justify-content:space-between;margin:6px 0 0}
.counts b {font-size:1.4rem;margin-right:5px}
.counts span {font-size:.92rem}
@media print {
 .block-container {padding:0!important;width:100%!important}
 [data-testid="stHorizontalBlock"] {flex-wrap:wrap!important}
 [data-testid="stColumn"] {min-width:0!important}
 [data-testid="stFileUploader"],[data-testid="stDownloadButton"],[data-testid="stToolbar"] {display:none!important}
}
</style><div class="brand"><i></i><strong>TileBac</strong><span>Membrane review</span></div>""",
            unsafe_allow_html=True)
model = st.cache_resource(show_spinner=False)(load_model)
viewer, controls = st.columns([1.62, 1], gap="medium")
with controls:
    upload = st.file_uploader("Upload a tile", type=["jpg","jpeg","png","tif","tiff"],
        help="8-bit grayscale or RGB. Use a complete 1024 or 2048 px square TileBac image.")
    if not WEIGHTS.exists():
        st.error("Install the model first.")
        st.code("python download_model.py")
        st.stop()
    if upload is None:
        if not DEMO.exists():
            st.info("Upload a tile to begin.")
            st.stop()
        st.caption("Showing demo tile 30576761_28")
        data, name = DEMO.read_bytes(), "Tile_30576761_28.jpg"
    else:
        data, name = upload.getvalue(), upload.name
    digest = hashlib.sha256(data).hexdigest()
    with st.expander("Pixel calibration"):
        scale = st.number_input("nm per working pixel", min_value=1.0, value=4.256,
                                format="%.4f", step=0.001, key="scale_"+digest)
        st.caption("Use the scale at 1024 px. For a 2048 px upload, double the source nm/px. "
                   "Changing the scale also changes the outer membrane search and length cutoff.")
    key = "metrics-v5", digest, name, scale
    if key != st.session_state.get("key"):
        st.session_state.pop("key", None)
        st.session_state.pop("analysis", None)
        started = perf_counter()
        try:
            color, gray = decode(data)
        except (ValueError, OSError, Image.DecompressionBombError, SyntaxError) as err:
            st.error(f"Cannot read this tile. {err}")
            st.stop()
        with st.spinner("Segmenting cells and checking both membranes…"):
            try:
                masks = segment(model(), color)
                analysis = assess(gray, masks, name, scale)
            except Exception as err:
                st.error(f"Analysis unavailable. {err}")
                st.stop()
        st.session_state.update(key=key, seconds=round(perf_counter()-started, 2), analysis=(gray, masks, analysis))
    gray, masks, (status, cells, events, skipped) = st.session_state.analysis
    accepted = [e for e in events if e["accepted"]]

    analyzed = sum(bool(c["measurements"]["layers"]) for c in cells)
    both = sum(len(c["measurements"]["layers"]) == 2 for c in cells)
    detected = len(cells) + skipped
    coverage = dict(detected_im_components=detected, analyzed=analyzed,
                    excluded=detected-analyzed, both_layers=both,
                    definition="One cell per connected IM mask. Analyzed means at least one membrane was assessed.")
    n = len(accepted)
    if n:
        st.warning(f"{n} membrane gap{'s' if n != 1 else ''} detected")
    elif status == "Inconclusive":
        st.info("Inconclusive · Insufficient coverage or rejected signals.")
    else:
        st.success("No gaps detected in the assessed regions")
    inner = sum(e["membrane"] == "IM" for e in accepted)
    st.markdown(f'<div class="counts"><span><b>{inner}</b> Inner membrane</span>'
                f'<span><b>{n-inner}</b> Outer membrane</span></div>', unsafe_allow_html=True)
    downloads = st.container()

with viewer:
    st.markdown(f'<div class="counts"><span><b>{detected}</b> Segmented</span>'
                f'<span><b>{analyzed}</b> Analyzed</span>'
                f'<span><b>{detected-analyzed}</b> Excluded</span></div>', unsafe_allow_html=True)
    st.caption(f"Both membranes assessed in {both} of {detected}. "
               "Unmarked bacteria may have been missed. Their condition is unknown.")
    view = st.radio("Image view", ["Overlay", "Grayscale input"],
                                horizontal=True, label_visibility="collapsed")
    rgb = overlay(gray, masks, accepted)
    items = legend_items()
    if view != "Grayscale input":
        st.markdown(legend_html(items), unsafe_allow_html=True)
    st.image(gray if view == "Grayscale input" else rgb, width="stretch")
    if view == "Grayscale input":
        st.caption("Grayscale input at analysis resolution")
if accepted:
    st.subheader("Detected gaps")
    st.caption("Grayscale image on the left · Membrane overlay with one gap highlighted on the right")
    boundaries = overlay(gray, masks, [])
    for offset in range(0, n, 2):
        for slot, gap in zip(st.columns(2), accepted[offset:offset+2]):
            with slot:
                st.markdown(f"**{gap['membrane']} detected gap {gap['gap_id']}** · Cell {gap['cell_id']} · {gap['zone']}")
                st.image(gap_detail(gray, boundaries, gap), width="stretch")
                st.caption(f"Arc length {gap['gap_length_px']:.1f} px · {gap['gap_length_nm']:.1f} nm")

with downloads:
    st.caption(f"YOLOv11-1024 · CPU · {st.session_state.seconds:.2f} s · {scale:g} nm/px")
    png = io.BytesIO()
    Image.fromarray(with_legend(rgb, items)).save(png, format="PNG")
    records = [{k:v for k,v in e.items() if k not in ("arc_xs","arc_ys")} for e in events]
    report = dict(image=name, status=status, cells=cells, events=records,
                  skipped_components=skipped, working_size_px=1024, nm_per_px=scale,
                  coverage=coverage, model="YOLOv11-1024", processing_seconds=st.session_state.seconds,
                  continuity_note="100% means no detected gaps on the reference contour. Damage cannot be ruled out.",
                  interpretation="Gap detection uses IM signal intensity and OM mask support.")

    payload = json.dumps(report, indent=2, default=lambda x:x.item(), allow_nan=False)
    a, b = st.columns(2)
    a.download_button("Save overlay", png.getvalue(), "tilebac-overlay.png", "image/png",
                      type="primary", width="stretch")
    with b.popover("View JSON", use_container_width=True):
        st.caption("Preview of the full analysis report")
        with st.container(height=400):
            st.json(json.loads(payload), expanded=1)
    st.download_button("Download JSON", payload, "tilebac-analysis.json", "application/json",
                       width="stretch")

st.subheader("Measurements")
st.caption("IM = inner membrane · OM = outer membrane · Blank values indicate unavailable measurements.")
details = [(c["Cell"], c["measurements"]) for c in cells]
layers = [{"Cell": i, **row} for i, m in details for row in m["layers"]]
if layers:
    st.dataframe(layers, hide_index=True, width="stretch")
    st.caption("100% estimated continuity means no detected gaps along the reference contour. It cannot confirm an intact membrane. "
               "IM uses the assessed perimeter and OM uses the full inner reference contour.")
else:
    st.info("No membrane measurements available for this tile.")

with st.expander("Detected gap locations and IM–OM co-localization"):
    if accepted:
        st.dataframe([{"Cell":e["cell_id"], "Membrane":e["membrane"], "Gap ID":e["gap_id"],
                      "Location":e["zone"], "X (px)":e["gap_x"], "Y (px)":e["gap_y"],
                      "Arc length (px)":e["gap_length_px"], "Arc length (nm)":e["gap_length_nm"]}
                      for e in accepted], hide_index=True, width="stretch")
    eligible = [(i, m["pairs_10px"]) for i,m in details if m["pairs_10px"] is not None]
    pairs = [{"Cell":i, **pair} for i,rows in eligible for pair in rows]
    if eligible:
        st.write(f"{len(pairs)} IM–OM pairs across {len(eligible)} eligible cells.")
        if pairs:
            st.dataframe(pairs, hide_index=True, width="stretch")
    else:
        st.write("No cells with both membranes assessed.")
    st.caption("One-to-one matches within the same cell use a center distance of at most 10 px. "
               "Proximity does not establish a shared biological cause.")

with st.expander("Membrane separation and curvature"):
    profiles = {i:m["profile"] for i,m in details if m["profile"]}
    if profiles:
        st.dataframe([{"Cell":i, **m["morphology"]} for i,m in details if m["morphology"]],
                     hide_index=True, width="stretch")
        st.caption("Separation estimates the distance to the outermost mask support. SD and CV describe its variation. "
                   "Curvature measures bending of the inner contour. Tile edges can distort both measurements.")
        idx = st.radio("Cell profile", list(profiles), horizontal=True)
        import pandas as pd
        frame = pd.DataFrame(profiles[idx])
        for column, slot in zip(["Separation (nm)", "Curvature (1/nm)"], st.columns(2)):
            slot.write(column)
            slot.line_chart(frame[[column]], height=190, x_label="Contour segment")
        st.caption("Segments follow the contour in order. Unsupported and out-of-bounds rays are omitted from the separation profile.")
    else:
        st.caption("Insufficient OM mask support to estimate a separation profile.")

with st.expander("Coverage and filtering"):
    st.caption(f"{len(cells)} cell records · {len(events)-n} rejected signals · {skipped} small components skipped")
    if cells:
        st.dataframe([{k:v for k,v in c.items() if k != "measurements"} for c in cells],
                     hide_index=True, width="stretch")
    if len(events)>n:
        st.dataframe([{"Cell":e["cell_id"], "Membrane":e["membrane"], "X":e["gap_x"], "Y":e["gap_y"],
                       "Reason": {"Tiling_Border_Artifact":"Tile boundary",
                                  "Low_Contrast_Noise_Artifact":"Low contrast"}.get(e["classification"], "Insufficient mask support")}
                      for e in events if not e["accepted"]], hide_index=True, width="stretch")
    st.caption("Rejected signals are omitted from the overlay and gap counts.")
