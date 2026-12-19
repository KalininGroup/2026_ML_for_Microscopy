"""streamlit run app.py"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from afm_trust import load_nhf, picture, row, score

st.set_page_config(page_title="AFM Trust Score", layout="wide")
st.title("AFM Trust Score")
st.write("Upload Nanosurf `.nhf` scans. The score says how much of each image is surface and how much is noise.")
files = st.file_uploader("Scans", type="nhf", accept_multiple_files=True)
results = {}
for up in files or []:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / Path(up.name).name
        p.write_bytes(up.getvalue())
        try:
            s = load_nhf(p)
            results[s["name"]] = (score(s["forward"], s["backward"]), s["unit"])
        except Exception as e:
            st.error(f"{up.name}: {e}")
if results:
    table = pd.DataFrame([row(k, r) for k, (r, _) in results.items()]).sort_values("score", ascending=False)
    st.dataframe(table, hide_index=True)
    st.download_button("Download the table", table.to_csv(index=False), "scores.csv")
    name = st.selectbox("Scan", table.name)
    r, unit = results[name]
    a, b, c = st.columns(3)
    a.metric("Trust score", f"{r['score']:.0f} / 100")
    b.metric("Roughness as measured", f"{r['raw_rms']:.3g} {unit}")
    c.metric("Roughness without noise", f"{r['signal_rms']:.3g} {unit}")
    st.write("**Findings:** " + "; ".join(r["flags"]))
    st.pyplot(picture(r))
