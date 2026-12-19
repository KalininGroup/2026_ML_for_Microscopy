"""Guided data setup: get data -> inspect layout -> map layout -> analyse."""
from pathlib import Path
import pandas as pd
import streamlit as st
from src.data_loader import (DATASETS, list_files, download_record, summarise_tree, scan_folder_layout,
                             load_manifest, specs_from_patterns, DEFAULT_ROI_REGEX, DEFAULT_VARIANT_REGEX)
from src.pipeline import analyse_dataset
from src.reporting import write_outputs

ss = st.session_state


def _download_ui(root: Path):
    c1, c2 = st.columns([1, 2])
    ds = c1.selectbox("Challenge dataset", list(DATASETS), help="fibsem (2D) is the easiest place to start")
    if c1.button("List files and sizes"):
        try:
            items, title = list_files(DATASETS[ds])
            ss["dl_listing"] = (title, [{"file": i["key"], "MB": round(i["size"] / 1e6, 1)} for i in items])
        except Exception as e:
            ss["dl_listing"] = None
            c2.error(f"Could not reach Zenodo: {e}")
    if ss.get("dl_listing"):
        title, rows = ss["dl_listing"]
        c2.caption(f"{title} - {len(rows)} files, {sum(r['MB'] for r in rows) / 1000:.2f} GB")
        c2.dataframe(pd.DataFrame(rows), hide_index=True, height=200)
    if c1.button("Download", type="primary"):
        bar = c2.progress(0.0, text="Starting...")
        def prog(key, done, total):
            bar.progress(min(done / total, 1.0) if total else 0.0, text=key[:60])
        try:
            res = download_record(DATASETS[ds], root / "data" / ds, progress=prog)
            ss["dl_dir"] = str(root / "data" / ds)
            c2.success(f"Downloaded {len(res['files'])} files to {ss['dl_dir']}")
        except Exception as e:
            c2.error(f"Download failed: {e}")


def _layout_ui(data_dir: Path):
    mode = st.radio("How are your files organised?",
                    ["Custom patterns (any layout)", "Standard folders", "Manifest CSV"], horizontal=True)
    specs, report = [], None
    try:
        if mode.startswith("Standard"):
            st.caption("Expected: `<roi>/image.*`, `<roi>/pred_<variant>.*`, optional `<roi>/gt.*`")
            specs = scan_folder_layout(data_dir)
        elif mode.startswith("Manifest"):
            st.caption("CSV columns: roi_id, image, variant, prediction[, gt] (paths relative to the CSV)")
            mp = st.text_input("Manifest path", str(data_dir / "manifest.csv"))
            specs = load_manifest(mp)
        else:
            st.caption("Paths are relative to the data folder; `**` matches subfolders. Use the layout above to fill these in.")
            a, b, c = st.columns(3)
            ig = a.text_input("Image files", "images/*.tif", help="e.g. images/*.tif or **/raw/*.mrc")
            pg = b.text_input("Prediction files", "predictions/*/*.tif", help="all segmentation files of all variants")
            gg = c.text_input("Ground truth files (optional)", "", help="leave empty if none; used only for evaluation")
            d, e = st.columns(2)
            rr = d.text_input("ROI id regex (group 1)", DEFAULT_ROI_REGEX, help="applied to each relative path; default = file name without extension")
            vr = e.text_input("Variant regex (group 1)", r"predictions/([^/]+)/",
                              help=f"default = parent folder name ({DEFAULT_VARIANT_REGEX})")
            specs, report = specs_from_patterns(data_dir, ig, pg, gg, rr, vr)
    except Exception as ex:
        st.error(f"Could not map the layout: {ex}")
    return specs, report


def data_wizard(cfg, root: Path):
    done = "my_result" in ss
    with st.expander("Data setup", expanded=not done):
        st.markdown('<span class="step">Step 1 - Get your data</span>', unsafe_allow_html=True)
        src = st.radio("Source", ["Download from Zenodo", "A folder already on this computer"], horizontal=True)
        if src.startswith("Download"):
            _download_ui(root)
        default = ss.get("dl_dir", "")
        folder = st.text_input("Data folder", default, key=f"folder_{default}", placeholder=r"C:\Users\you\data\fibsem")
        if not folder or not Path(folder).is_dir():
            st.info("Choose or download a data folder to continue.")
            return
        data_dir = Path(folder)

        st.markdown('<span class="step">Step 2 - Inspect what is in it</span>', unsafe_allow_html=True)
        if st.button("Show folder layout"):
            ss["tree"] = summarise_tree(data_dir)
        if ss.get("tree"):
            st.code(ss["tree"], language="text")

        st.markdown('<span class="step">Step 3 - Map the layout</span>', unsafe_allow_html=True)
        specs, report = _layout_ui(data_dir)
        if report:
            st.json(report, expanded=False)
        if not specs:
            st.warning("No ROIs found yet. Adjust the patterns until 'rois_ready' is greater than 0.")
            return
        st.success(f"{len(specs)} ROIs ready, {sum(len(s.pred_paths) for s in specs)} prediction files, "
                   f"{sum(s.has_gt for s in specs)} with ground truth.")
        st.dataframe(pd.DataFrame([{"roi": s.roi_id, "variants": ", ".join(s.pred_paths), "has_gt": s.has_gt}
                                   for s in specs[:50]]), hide_index=True, height=180)

        st.markdown('<span class="step">Step 4 - Analyse</span>', unsafe_allow_html=True)
        n = st.number_input("Analyse first N ROIs (use a small N to test)", 1, len(specs), min(len(specs), 10))
        if st.button("Analyse", type="primary"):
            use = specs[: int(n)]
            bar = st.progress(0.0, text="Analysing (no ground truth is used)...")
            try:
                res = analyse_dataset(use, cfg, progress=lambda i, k: bar.progress(i / k, text=f"ROI {i}/{k}"))
                out = root / "outputs" / "my_run"
                write_outputs(res, cfg, use, out)
                ss["my_result"], ss["my_specs"] = res, use
                st.rerun()
            except Exception as ex:
                st.error(f"Analysis failed: {ex}")
