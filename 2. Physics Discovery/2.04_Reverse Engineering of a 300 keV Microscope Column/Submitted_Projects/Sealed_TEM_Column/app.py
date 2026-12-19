"""
TEM Digital Twin & Calibration dashboard (Streamlit).

Graded solve.py paths stay CLI-clean with no UI imports.
Launch:  streamlit run app.py

Read-only on Streamlit Cloud / HF Spaces (no mlm3) or when READ_ONLY=1 —
hides the Run calibration tab so the hosted demo stays fast and self-contained.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
LOGS = ROOT / "adaption_logs.csv"
TWIN = ROOT / "microscope_digital_twin.png"
FIG1 = ROOT / "fig1_seed3_trajectory.png"
BUDGET = 3000.0


def _read_only() -> bool:
    """Hide Run calibration on public deploys; keep it for local practice."""
    flag = os.environ.get("READ_ONLY", "").strip().lower()
    if flag in {"1", "true", "yes"}:
        return True
    if flag in {"0", "false", "no"}:
        return False
    # HF Spaces / Streamlit Cloud markers
    if os.environ.get("SPACE_ID") or os.environ.get("STREAMLIT_SHARING_MODE"):
        return True
    # Thin clone without the local mlm3 package → cannot run solve safely
    if not (ROOT / "mlm3").is_dir():
        try:
            import mlm3  # noqa: F401
        except ImportError:
            return True
    return False


READ_ONLY = _read_only()

st.set_page_config(page_title="TEM Column Calibration — SahanaDil", layout="wide")


@st.cache_data
def load_logs() -> pd.DataFrame:
    if not LOGS.is_file():
        return pd.DataFrame()
    df = pd.read_csv(LOGS)
    for col in ("total_score", "accuracy_score", "interval_score", "acq_used", "max_z", "stage2_cost"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def submission_path(level: str, seed: int) -> Path:
    return ROOT / f"{level}_{seed}.json"


def load_estimates(path: Path) -> pd.DataFrame | None:
    if not path.is_file():
        return None
    sub = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for el, params in sub.get("estimates", {}).items():
        for key, pair in params.items():
            val, sig = pair[0], pair[1]
            rows.append({"parameter": f"{el}.{key}", "value": float(val), "sigma": float(sig)})
    return pd.DataFrame(rows)


def main() -> None:
    st.title("300 keV TEM Column — Digital Twin & Calibration")
    st.caption("Team SahanaDil · Challenge 2.4 · Levels L1 / L2 / L3  ·  solve.py stays CLI-only for grading")

    df = load_logs()
    if df.empty:
        st.error(f"Missing {LOGS.name}. Run `py -3.12 export_adaption_logs.py` first.")
        return

    # Prefer verified Seed-3 rows (first 3) when duplicates exist
    levels = sorted(df["level"].dropna().unique().tolist())
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        level = st.selectbox("Level", levels, index=levels.index("L1") if "L1" in levels else 0)
    with c2:
        seeds = sorted(df.loc[df["level"] == level, "seed"].dropna().astype(int).unique().tolist())
        default_seed = 3 if 3 in seeds else seeds[0]
        seed = st.selectbox("Seed", seeds, index=seeds.index(default_seed))

    # Pick best row for this level/seed: prefer ACCEPT, then verified notes
    sub = df[(df["level"] == level) & (df["seed"].astype(int) == int(seed))].copy()
    if sub.empty:
        st.warning("No log row for that level/seed.")
        return
    if (sub["gate_outcome"] == "ACCEPT").any():
        # Prefer higher total among ACCEPT (verified L1-3 is 0.415; avoid 0.308 regression if both present)
        row = sub[sub["gate_outcome"] == "ACCEPT"].sort_values("total_score", ascending=False).iloc[0]
    else:
        row = sub.iloc[0]

    total = float(row["total_score"]) if pd.notna(row["total_score"]) else float("nan")
    acc = float(row["accuracy_score"]) if pd.notna(row["accuracy_score"]) else float("nan")
    inter = float(row["interval_score"]) if pd.notna(row["interval_score"]) else float("nan")
    acq = float(row["acq_used"]) if pd.notna(row["acq_used"]) else 0.0
    gate = str(row.get("gate_outcome", ""))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total score", f"{total:.3f}" if total == total else "—")
    m2.metric("Accuracy", f"{acc:.3f}" if acc == acc else "—")
    m3.metric("Interval", f"{inter:.3f}" if inter == inter else "—")
    m4.metric("Gate", gate)

    st.progress(min(max(acq / BUDGET, 0.0), 1.0), text=f"Acquisitions used: {acq:.1f} / {BUDGET:.0f}")

    with st.expander("Run details", expanded=True):
        st.write(
            {
                "usable_settings": row.get("usable_settings"),
                "mag_locked": row.get("mag_locked"),
                "stage2_cost": row.get("stage2_cost"),
                "max_z": row.get("max_z"),
                "wall_s": row.get("wall_s"),
                "note": row.get("note"),
            }
        )

    if READ_ONLY:
        st.info("Read-only demo — Run calibration is disabled on hosted deploys. Scores/JSON/figures ship with the app.")
        tabs = st.tabs(["Scores & budget", "Digital twin"])
        tab1, tab2 = tabs[0], tabs[1]
        tab3 = None
    else:
        tabs = st.tabs(["Scores & budget", "Digital twin", "Run calibration"])
        tab1, tab2, tab3 = tabs[0], tabs[1], tabs[2]

    with tab1:
        left, right = st.columns(2)
        with left:
            st.subheader("Score breakdown")
            chart_df = pd.DataFrame(
                {"component": ["Accuracy", "Interval", "Total"], "score": [acc, inter, total]}
            ).dropna()
            st.bar_chart(chart_df.set_index("component"))
            st.caption("Reference: naive LS ~0.203 · public nominal ~0.412 · our L1 accept 0.415")
        with right:
            st.subheader("All logged runs (this level)")
            show = df[df["level"] == level][
                ["seed", "total_score", "accuracy_score", "interval_score", "gate_outcome", "acq_used"]
            ]
            st.dataframe(show, use_container_width=True, hide_index=True)

    with tab2:
        if TWIN.is_file():
            st.image(str(TWIN), caption="microscope_digital_twin.png (Seed 3 L1)", use_container_width=True)
        else:
            st.info("Run `py -3.12 viz_microscope.py` to generate microscope_digital_twin.png")
        if FIG1.is_file():
            st.image(str(FIG1), caption="Seed 3 trajectory", use_container_width=True)

        est_path = submission_path(level, seed)
        est = load_estimates(est_path)
        if est is not None:
            st.subheader(f"Parameters from {est_path.name}")
            st.dataframe(est, use_container_width=True, hide_index=True)
            # simple ±2σ error-bar style chart via value & sigma columns
            plot = est.copy()
            plot["lo"] = plot["value"] - 2 * plot["sigma"]
            plot["hi"] = plot["value"] + 2 * plot["sigma"]
            st.caption("Reported value (σ shown in table). Offline truth overlay is in the PNG above.")
        else:
            st.warning(f"No submission JSON at {est_path.name}")

    if tab3 is not None:
        with tab3:
            st.subheader("Run solve.py (local practice)")
            st.caption("Calls the level’s graded CLI entrypoint via subprocess — does not import Streamlit into solve.py.")
            run_level = st.selectbox("Solve level", ["L1", "L2", "L3"], key="run_level")
            run_seed = st.number_input("Solve seed", min_value=1, max_value=999, value=int(seed), step=1)
            out_name = f"{run_level}_{int(run_seed)}.json"
            if st.button("Run calibration", type="primary"):
                solve_py = ROOT / f"titan_column_{run_level}" / "solve.py"
                if not solve_py.is_file():
                    st.error(f"Missing {solve_py}")
                else:
                    cmd = [
                        sys.executable, "-u", str(solve_py),
                        "--level", run_level, "--seed", str(int(run_seed)),
                        "--local", "--out", str(ROOT / out_name), "--team", "SahanaDil",
                    ]
                    st.code(" ".join(cmd))
                    with st.spinner("Running solve.py (can take minutes–tens of minutes)…"):
                        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
                    st.text(proc.stdout[-8000:] if proc.stdout else "(no stdout)")
                    if proc.stderr:
                        st.text(proc.stderr[-4000:])
                    if proc.returncode == 0:
                        st.success(f"Finished → {out_name}")
                        score_cmd = [sys.executable, "-u", "-m", "mlm3.column_oracle.score", str(ROOT / out_name)]
                        sc = subprocess.run(score_cmd, cwd=str(ROOT), capture_output=True, text=True)
                        st.text(sc.stdout or sc.stderr)
                    else:
                        st.error(f"solve.py exited {proc.returncode}")

    st.divider()
    st.markdown(
        "**Hackathon note:** Keep `titan_column_L*/solve.py` free of Streamlit imports so the "
        "organizers’ CLI grading path stays clean. This app is a presentation wrapper only"
        + (" (read-only deploy)." if READ_ONLY else ".")
    )


if __name__ == "__main__":
    main()
