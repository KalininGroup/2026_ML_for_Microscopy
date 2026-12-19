"""MicroScan AI - Streamlit application. Run: streamlit run app/main.py"""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, streamlit as st, plotly.express as px
from src.config import load_config
from src.data_loader import scan_folder_layout, generate_dataset
from src.pipeline import analyse_dataset, get_maps
from src.ranking import GROUPS, METRICS
from src.reporting import ranking_csv, pdf_report, run_info
from src.visualisation import overlay, blend_heat, to_rgb
from src import evaluation as ev
from app.components.style import inject_css, hero, pill, kpi
from app.components.data_wizard import data_wizard

st.set_page_config(page_title="MicroScan AI", page_icon="🔬", layout="wide")
inject_css()
CFG = load_config(str(ROOT / "configs" / "default.yaml"))
ss = st.session_state

hero("MicroScan AI", "Segmentation quality assessment without ground truth - rank predictions, locate uncertain regions, decide what to inspect first.")

st.sidebar.title("🔬 MicroScan AI")
mode = st.sidebar.radio("Data", ["Demo: synthetic 2D", "Demo: synthetic 3D", "My data"])
st.sidebar.caption("Scores are estimated quality indicators, not probabilities of correctness. "
                   "Agreement means prediction-to-prediction agreement, not accuracy.")
is_syn = mode.startswith("Demo")


@st.cache_resource(show_spinner=False)
def demo_specs(nd):
    d = ROOT / "outputs" / f"synthetic_demo_{nd}d"
    if not (d / "manifest.csv").exists():
        generate_dataset(d, n_rois=8 if nd == 2 else 5, ndim=nd)
    return scan_folder_layout(d)


if is_syn:
    nd = 2 if "2D" in mode else 3
    key, specs = f"demo{nd}", demo_specs(nd)
    store = ss.setdefault("results", {})
    if key not in store:
        bar = st.progress(0.0, text="Analysing demo data...")
        store[key] = analyse_dataset(specs, CFG, progress=lambda i, n: bar.progress(i / n, text=f"ROI {i}/{n}"))
        bar.empty()
    R = store[key]
    pill("SYNTHETIC DATA - demonstrates the software, not challenge results", "warn")
else:
    data_wizard(CFG, ROOT)
    if "my_result" not in ss:
        st.stop()
    key, specs, R = "mydata", ss["my_specs"], ss["my_result"]
    pill(f"{len(specs)} ROIs analysed from your data", "ok")
    if st.button("Start over with different data"):
        for k in ("my_result", "my_specs"):
            ss.pop(k, None)
        st.rerun()

S, PRI = R["scores"], R["priority"]
spec_by_id = {s.roi_id: s for s in specs}
for rid, w in R["warnings"].items():
    st.sidebar.warning(f"{rid}: {'; '.join(w)}")


@st.cache_data(show_spinner="Computing maps...", max_entries=8)
def roi_maps(key, rid, _spec):
    roi = _spec.load(CFG)
    return roi, get_maps(roi, CFG)


def pick_roi(k):
    return st.selectbox("ROI", list(spec_by_id), key=k)


def slice_of(a, z):
    return a if a.ndim == 2 else a[z]


def slicer(shape, k):
    return 0 if len(shape) == 2 else st.slider("Slice (axis 0)", 0, shape[0] - 1, shape[0] // 2, key=k)


tabs = st.tabs(["Dashboard", "Microscopy explorer", "Quality inspector", "Uncertainty explorer",
                "Comparative analysis", "Reports & review"])


# ---------------------------------------------------------------- dashboard
with tabs[0]:
    st.header("Overview")
    c = st.columns(5)
    kpi(c[0], "ROIs analysed", S.roi_id.nunique())
    kpi(c[1], "Segmentation variants", S.variant.nunique())
    kpi(c[2], "Predictions scored", len(S))
    kpi(c[3], "Median composite", f"{S.composite.median():.1f}")
    kpi(c[4], "Mean disagreement", f"{S.groupby('roi_id').disagree_frac.first().mean():.2f}",
        "Share of foreground voxels where variants disagree")
    st.download_button("Download ranking.csv (challenge format)", ranking_csv(S).to_csv(index=False), "ranking.csv", type="primary")
    st.caption("Composite = estimated quality indicator (0-100, 50 = dataset median). It is not a probability of correctness.")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(S, x="composite", nbins=25, title="Composite quality indicator"), width="stretch")
    cat = S.category.value_counts().reset_index()
    b.plotly_chart(px.bar(cat, x="category", y="count", title="Triage categories (heuristic)"), width="stretch")
    st.subheader("ROIs to inspect first")
    st.dataframe(PRI.round(2), width="stretch", hide_index=True)
    if any(s.has_gt for s in specs):
        with st.expander("Validation on permitted ground truth (evaluation only)"):
            if st.button("Run validation"):
                gt = ev.gt_table(specs, CFG)
                st.dataframe(ev.run_validation(S, gt, CFG).round(3), hide_index=True)
                st.json(ev.weight_sensitivity(S, gt))

# ---------------------------------------------------------------- explorer
with tabs[1]:
    rid = pick_roi("exp_roi")
    roi, maps = roi_maps(key, rid, spec_by_id[rid])
    z = slicer(roi.image.shape, "exp_z")
    vs = st.multiselect("Variants", list(roi.predictions), default=list(roi.predictions)[:3], key="exp_v")
    mode = st.radio("Display", ["Filled", "Contour"], horizontal=True)
    cols = st.columns(len(vs) + 1)
    cols[0].image(to_rgb(slice_of(maps["image_norm"], z)), caption="Image", width="stretch")
    for col, v in zip(cols[1:], vs):
        col.image(overlay(slice_of(maps["image_norm"], z), slice_of(roi.predictions[v], z), contour=mode == "Contour"),
                  caption=v, width="stretch")
    if roi.meta["stride"] > 1:
        st.caption(f"Array strided by {roi.meta['stride']} for display/analysis (max_voxels).")

# ---------------------------------------------------------------- inspector
with tabs[2]:
    rid = pick_roi("ins_roi")
    d = S[S.roi_id == rid].sort_values("rank")
    st.subheader("Ranked variants (best first)")
    st.dataframe(d[["rank", "variant", "composite", "rank_lo", "rank_hi", "p_best", "category", "explanation"]].round(2),
                 hide_index=True, width="stretch")
    st.caption("rank_lo/rank_hi: 5th-95th percentile of rank under perturbed group weights. "
               "p_best: share of perturbations in which the variant ranks first.")
    gcols = [f"g_{g}" for g in GROUPS]
    st.plotly_chart(px.imshow(d.set_index("variant")[gcols].rename(columns=lambda c: c[2:]), text_auto=".0f",
                              color_continuous_scale="RdYlGn", zmin=0, zmax=100, title="Group scores (50 = dataset median)"),
                    width="stretch")
    v = st.selectbox("Inspect variant", d.variant.tolist())
    roi, maps = roi_maps(key, rid, spec_by_id[rid])
    z = slicer(roi.image.shape, "ins_z")
    a, b = st.columns(2)
    a.image(blend_heat(slice_of(maps["image_norm"], z), slice_of(maps["anomaly"][v], z).astype(float), vmax=1.0),
            caption="Region anomaly (patch-level, unsupervised)", width="stretch")
    bs = overlay(slice_of(maps["image_norm"], z), slice_of(maps["boundary_support"][v], z), (1, 0.8, 0), 0.9)
    b.image(bs, caption="Boundary on weak image gradient (yellow)", width="stretch")

# ---------------------------------------------------------------- uncertainty
with tabs[3]:
    rid = pick_roi("unc_roi")
    roi, maps = roi_maps(key, rid, spec_by_id[rid])
    z = slicer(roi.image.shape, "unc_z")
    if len(roi.predictions) < 2:
        st.info("Only one variant: no ensemble disagreement available; see boundary-support map in the inspector.")
    a, b = st.columns(2)
    a.image(blend_heat(slice_of(maps["image_norm"], z), slice_of(maps["disagreement"], z), vmax=1.0),
            caption="Disagreement (1 = 50/50 split between variants)", width="stretch")
    v = b.selectbox("Variant deviation from consensus", list(roi.predictions))
    b.image(overlay(slice_of(maps["image_norm"], z), slice_of(maps["deviation"][v], z), (0.2, 0.6, 1), 0.8),
            caption=f"{v}: voxels differing from majority of other variants", width="stretch")
    st.subheader("Uncertainty regions, ranked for manual inspection")
    st.dataframe(maps["regions"].head(25), hide_index=True, width="stretch")
    st.caption("High uncertainty marks where to look first; it does not by itself prove an error. "
               "High agreement can also hide a systematic error shared by all variants.")

# ---------------------------------------------------------------- comparative
with tabs[4]:
    a, b = st.columns(2)
    a.plotly_chart(px.box(S, x="variant", y="composite", points="all", title="Composite by variant"), width="stretch")
    m = b.selectbox("Metric distribution", list(METRICS), index=0)
    b.plotly_chart(px.box(S, x="variant", y=m, points="all", title=m), width="stretch")
    corr = S[list(METRICS)].corr(method="spearman")
    st.plotly_chart(px.imshow(corr, color_continuous_scale="RdBu", zmin=-1, zmax=1, title="Metric correlations (Spearman)"),
                    width="stretch")
    st.subheader("Failure patterns")
    st.dataframe(pd.crosstab(S.variant, S.category), width="stretch")
    r1, r2 = st.columns(2)
    ra, rb = r1.selectbox("ROI A", list(spec_by_id), key="ca"), r2.selectbox("ROI B", list(spec_by_id), index=min(1, len(spec_by_id) - 1), key="cb")
    st.dataframe(S[S.roi_id.isin([ra, rb])][["roi_id", "variant", "composite", "rank"]].round(1), hide_index=True)

# ---------------------------------------------------------------- reports & review
with tabs[5]:
    st.subheader("Downloads")
    st.download_button("Ranking CSV (challenge format: 'file' column only)", ranking_csv(S).to_csv(index=False), "ranking.csv")
    st.download_button("Detailed scores CSV", S.to_csv(index=False), "scores_detailed.csv")
    st.download_button("Review priority CSV", PRI.to_csv(index=False), "review_priority.csv")
    st.download_button("Reproducibility info (JSON)", json.dumps(run_info(CFG, specs), indent=2, default=str), "run_info.json")
    if st.button("Build PDF report"):
        p = ROOT / "outputs" / "report.pdf"
        pdf_report(R, CFG, p, synthetic=is_syn)
        st.download_button("Download PDF", p.read_bytes(), "report.pdf")
    st.subheader("Human-in-the-loop review log")
    with st.form("review"):
        r = st.selectbox("ROI", list(spec_by_id)); vv = st.text_input("Variant"); reg = st.text_input("Region id / note location")
        verdict = st.selectbox("Verdict", ["confirmed error", "acceptable", "unsure"]); note = st.text_area("Notes")
        who = st.text_input("Reviewer")
        if st.form_submit_button("Record review"):
            f = ROOT / "outputs" / "reviews.csv"
            row = pd.DataFrame([{"roi_id": r, "variant": vv, "region": reg, "verdict": verdict, "note": note, "reviewer": who}])
            row.to_csv(f, mode="a", header=not f.exists(), index=False)
            st.success("Recorded")
    f = ROOT / "outputs" / "reviews.csv"
    if f.exists():
        st.dataframe(pd.read_csv(f), hide_index=True)
