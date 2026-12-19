from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ctf_analysis import correct_ctf, MODEL, FIT_SCORE_MIN
from tem_metrics import paired_validation
from visual_diagnostics import (
    render_shared_input,
    render_visual_diagnostics,
    json_safe,
)

APP_DIR = Path(__file__).parent

# Defocus range (nm) covered by the calibration set, e.g. (-150.0, -20.0).
# Set this from your calibration CSV. While it is None, no range check is done.
CAL_DEFOCUS_RANGE = None

# Provisional screening thresholds. They rest on one failed validation group
# and should be re-derived from the calibration set.
ASTIG_RATIO_WARN = 0.75


@st.cache_data
def load_csv(name):
    return pd.read_csv(APP_DIR / name)


def bootstrap_ci(values, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(values, size=(n, len(values))).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


st.set_page_config(
    page_title="TEM-Insight",
    page_icon="🔬",
    layout="wide"
)

st.sidebar.title("🔬 TEM-Insight")

st.sidebar.caption(
    "Bias-Corrected Physics-Informed TEM Analysis"
)

section = st.sidebar.radio(
    "Navigation",
    ["Automatic Analysis", "Advanced Tools", "Validation & Methodology", "AI Scientific Assistant"],
    index=0,
    key="teminsight_section_v2"
)
if section == "Automatic Analysis":
    page = "AI Visual Diagnostics"
elif section == "Advanced Tools":
    page = st.sidebar.radio(
        "Analysis tools",
        ["CTF Correction", "Diffraction Analysis", "Advanced Lattice Analysis", "Batch Predictions"],
        key="teminsight_tools_v2"
    )
elif section == "Validation & Methodology":
    page = st.sidebar.radio(
        "Research evidence",
        ["Validation", "Methodology", "Home"],
        format_func=lambda item: "Project Overview" if item == "Home" else item,
        key="teminsight_evidence_v2"
    )
else:
    page = "AI Scientific Assistant"

# Render the upload widget on every page so Streamlit never discards it
# merely because the user switches tools.
shared_input = render_shared_input()

if page == "Home":

    st.header("Automated Electron Microscopy Analysis")

    st.write(
        "Physics-informed analysis of TEM parameters "
        "and electron diffraction patterns."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("TEM cases", 60)
    c2.metric("Diffraction cases", 32)
    c3.metric("Total predictions", 92)

    st.info(
        "Median defocus bias correction tested on held-out "
        "simulated groups, and training-free crystallographic analysis."
    )

elif page == "CTF Correction":
    if shared_input is not None:
        render_visual_diagnostics(preferred_mode="ctf", shared_input=shared_input)
    else:
        st.header("Defocus and Astigmatism Correction")
        st.caption("Upload once in the sidebar for automatic TEM diagnostics, or supply existing fit values below.")

    with st.expander("Manual correction for existing TEM-view fit parameters", expanded=shared_input is None):
        st.caption("Supply parameters from your original calibrated CTF estimator, not exploratory estimates.")

        # A form plus session_state keeps the result on screen after the
        # download button triggers a rerun.
        with st.form("ctf_manual_form"):
            defocus_in = st.number_input(
                "Estimated defocus (nm)", value=-80.0
            )

            ast_in = st.number_input(
                "Estimated astigmatism (nm)", value=20.0, min_value=0.0
            )

            angle_in = st.number_input(
                "Estimated orientation (degrees)", value=45.0
            )

            score_in = st.number_input("Original TEM-view fit score (optional)", 
                min_value=0.0, max_value=1.0, value=None, step=0.01,
                help="Use only the original estimator's score, not a new exploratory fit.")
            legacy_clip = st.checkbox("Apply historical hackathon clipping", value=False,
                help="For submission reproduction only; general measurements remain unclipped.")
            submitted = st.form_submit_button("Correct parameters")

        if submitted:
            try:
                st.session_state["ctf_manual_result"] = json_safe(
                    correct_ctf(defocus_in, ast_in, angle_in,
                                clip=legacy_clip, fit_score=score_in)
                )
                st.session_state["ctf_manual_input"] = (defocus_in, ast_in)
            except ValueError as exc:
                st.session_state.pop("ctf_manual_result", None)
                st.error(str(exc))

        if "ctf_manual_result" in st.session_state:
            result = st.session_state["ctf_manual_result"]
            used_defocus, used_ast = st.session_state["ctf_manual_input"]

            if CAL_DEFOCUS_RANGE is not None:
                lo, hi = CAL_DEFOCUS_RANGE
                if not (lo <= used_defocus <= hi):
                    st.warning(
                        f"Defocus {used_defocus:.1f} nm is outside the calibrated "
                        f"range ({lo:.0f} to {hi:.0f} nm). The correction is not "
                        "validated here."
                    )

            if result.get("defocus_clipped") or result.get("astigmatism_clipped"):
                st.warning("Historical challenge clipping was applied. Unclipped values remain in the technical output.")
            if result.get("requires_review", True):
                for reason in result.get("review_reasons", ["Recalculate the original fit and supply its score."]):
                    st.warning(reason)
            else:
                st.success("Passes provisional screening; not independently validated.")
            if used_ast > ASTIG_RATIO_WARN * abs(used_defocus):
                st.caption("Caution: astigmatism is comparable to defocus. This ratio alone is not a failure detector.")

            c1, c2, c3 = st.columns(3)
            c1.metric("Corrected defocus", f"{float(result['defocus_nm']):.1f} nm")
            c2.metric("Astigmatism", f"{float(result['astigmatism_nm']):.1f} nm")
            c3.metric("Astigmatism axis", f"{float(result['astigmatism_deg']):.1f}°")
            st.caption("Correction from supplied fit parameters; not an independent image fit.")
            st.download_button(
                "Download corrected parameters",
                pd.DataFrame([result]).to_csv(index=False),
                "ctf_correction.csv",
                "text/csv"
            )
            st.caption("Technical output")
            st.json(result, expanded=False)

        st.caption("Only use this correction with supplied parameters from the original calibrated estimator. It is not a correction for the exploratory CTF fit above.")

elif page == "Diffraction Analysis":
    render_visual_diagnostics(preferred_mode="diffraction", shared_input=shared_input)

elif page == "Batch Predictions":

    st.header("Hackathon Predictions")

    predictions = load_csv("predictions.csv")

    st.dataframe(predictions)

    st.download_button(
        "Download predictions.csv",
        predictions.to_csv(index=False),
        "predictions.csv",
        "text/csv"
    )

elif page == "Validation":

    st.header("Held-out Simulation Validation")

    val = load_csv("independent_validation.csv")

    # Same paired, group-aware calculation used in every analysis view.
    try:
        stats, groups, val = paired_validation(val, FIT_SCORE_MIN)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    n_groups = stats["independent_groups"]
    n_improved = stats["groups_improved"]
    ci_lo, ci_hi = stats["group_bootstrap_ci95_nm"]
    g1,g2,g3,g4=st.columns(4)
    g1.metric("Independent groups", n_groups)
    g2.metric("Group-mean MAE (nm)", f'{stats["corrected_group_mean_AE_nm"]:.3f}')
    g3.metric("Groups improved", f"{n_improved}/{n_groups}")
    g4.metric("Groups flagged", stats["groups_flagged"])
    st.caption(f"Mean paired group improvement: {stats['group_mean_improvement_nm']:.3f} nm; exploratory 95% bootstrap interval [{ci_lo:.3f}, {ci_hi:.3f}] nm.")
    st.warning(stats["screening_scope"])
    st.dataframe(groups.round(3))
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Accepted images", stats["accepted_images"])
    c2.metric("Coverage", f'{stats["coverage_percent"]:.1f}%')
    accepted=stats["accepted_mae_nm"]
    c3.metric("Conditional accepted MAE", f"{accepted:.3f} nm" if accepted is not None else "Unavailable")
    c4.metric("Missed large-error rows", stats["false_negatives"])
    st.caption("Coverage and accepted-image error summarize this same simulation set. They are not experimental accuracy guarantees.")
    if stats["excluded_unpaired_rows"]:
        st.warning(f'{stats["excluded_unpaired_rows"]} rows lacked valid paired errors and were excluded.')

    # ---- Image-level summary (original view) ----
    st.subheader("Image-level summary")

    baseline_mae = val["defocus_AE"].mean()
    corrected_mae = val["corrected_AE"].mean()

    score_pairs = val[["benchmark_score","corrected_score"]].apply(pd.to_numeric, errors="coerce")
    score_pairs = score_pairs.loc[np.isfinite(score_pairs).all(axis=1)]
    baseline_score = score_pairs["benchmark_score"].mean()
    corrected_score = score_pairs["corrected_score"].mean()

    reduction = 100 * (
        1 - corrected_mae / baseline_mae if baseline_mae > 0 else 0.0
    )

    improvement = corrected_score - baseline_score

    c1, c2 = st.columns(2)

    c1.metric(
        "Defocus MAE reduction",
        f"{reduction:.1f}%"
    )

    c2.metric(
        "Benchmark score change",
        f"{improvement:+.2f} points"
    )

    comparison = pd.DataFrame({
        "Baseline": [
            baseline_mae,
            baseline_score
        ],
        "Corrected": [
            corrected_mae,
            corrected_score
        ]
    }, index=[
        "Defocus MAE (nm)",
        "Benchmark score"
    ])

    st.dataframe(comparison.round(4))

    fig, axes = plt.subplots(
        1, 2, figsize=(11, 4)
    )

    labels = ["Baseline", "Corrected"]

    for i, ax in enumerate(axes):

        bars = ax.bar(
            labels,
            comparison.iloc[i].values,
            color=["steelblue", "seagreen"]
        )

        ax.bar_label(bars, fmt="%.3f")
        ax.set_title(comparison.index[i])
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)

    axes[0].set_ylim(
        0, max(baseline_mae, corrected_mae) * 1.2
    )

    axes[1].set_ylim(0, max(1.0, 1.15 * max(baseline_score, corrected_score)) if len(score_pairs) else 1.0)

    plt.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Scientific interpretation")

    st.write(
        f"Median bias correction reduced the defocus error in {n_improved} "
        f"of {n_groups} held-out simulated groups ({len(val)} images)."
    )

    st.info(
        "These are held-out results from the same simulator used for "
        "calibration, not official hackathon ground-truth scores and "
        "not a test on experimental data."
    )

    st.download_button(
        "Download validation results",
        val.to_csv(index=False),
        "independent_validation.csv",
        "text/csv"
    )

elif page == "AI Scientific Assistant":
    if shared_input is not None:
        render_visual_diagnostics(preferred_mode="ai", shared_input=shared_input)
    else:
        from ai_science import render_ai_science
        render_ai_science()

elif page == "Advanced Lattice Analysis":
    render_visual_diagnostics(preferred_mode="lattice", shared_input=shared_input)

elif page == "AI Visual Diagnostics":
    render_visual_diagnostics(shared_input=shared_input)

elif page == "Methodology":

    st.header("Research Methodology")

    st.subheader("Research gap")

    st.write(
        "Systematic defocus bias, occasional CTF fitting "
        "failures, and reliable crystallographic analysis "
        "without large training datasets."
    )

    st.subheader("Part A: Bias correction")

    st.latex(
        r"f_{corrected}=f_{estimated}-\hat{b}"
    )

    st.latex(r"\hat{b}=" + f'{MODEL["defocus_bias_nm"]:.2f}' + r"\,nm")

    st.write(
        "The correction was estimated using 64 calibration "
        "images (16 groups) and evaluated on 32 held-out "
        "images (8 groups)."
    )

    st.subheader("Part B: Diffraction analysis")

    st.latex(
        r"q_{hkl}=\frac{\sqrt{h^2+k^2+l^2}}{a}"
    )

    st.write(
        "Calibration-aware peak detection, subpixel "
        "localization, reflection matching, and robust "
        "multi-peak lattice estimation."
    )

    st.subheader("Scientific limitations")

    st.write(
        "Gaussian adaptive refitting did not outperform "
        "bias correction alone. Official challenge accuracy "
        "is unknown. The raw-image CTF fit in the diagnostics "
        "view is exploratory and has not been validated; the "
        "bias correction applies only to the original calibrated "
        "estimator. One held-out group with astigmatism larger "
        "than its defocus was fitted incorrectly, and the bias "
        "correction does not repair such failures. Diffraction "
        "accuracy has not yet been validated against ground truth."
    )

    st.subheader("Research references")

    st.markdown("""
- [FASTDEF — Vargas et al. (2013)](https://pubmed.ncbi.nlm.nih.gov/23261401/)
- [CTER — Penczek et al. (2014)](https://pubmed.ncbi.nlm.nih.gov/24562077/)
- [ACE — Mallick et al. (2005)](https://pubmed.ncbi.nlm.nih.gov/15935913/)
- [TEM-view Hackathon 2026](https://github.com/Advanced-EM/TEM-view-hackathon-2026)
    """)
