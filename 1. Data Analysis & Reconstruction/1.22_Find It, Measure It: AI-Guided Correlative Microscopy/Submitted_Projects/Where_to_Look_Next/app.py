from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st
from matplotlib.patches import Rectangle

from pipeline import run

st.set_page_config(page_title="Where to look next", layout="wide")
st.title("Where to look next")

samples = sorted(p.name for p in Path("data").iterdir() if p.is_dir())
if not samples:
    st.info("Put a sample folder inside data/, or run: python make_demo.py")
    st.stop()

name = st.selectbox("Sample", samples)
if name == "demo":
    st.warning("This is made-up test data, not a real measurement.")

try:
    r = st.cache_data(run)(f"data/{name}")
except SystemExit as e:
    st.error(str(e))
    st.stop()


def show(img, caption, boxes=None):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(img, cmap="gray")
    ax.axis("off")
    if boxes is not None:
        for row in boxes.itertuples():
            ax.add_patch(Rectangle((row.x, row.y), row.w, row.h, fill=False, ec="orange", lw=1.5))
            ax.text(row.x, row.y - 3, str(row.rank), color="orange", fontsize=11)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(caption)


a, b, c = st.columns(3)
with a:
    show(r["bsd"], "BSD sum with top spots", r["table"])
with b:
    show(r["afm"], "AFM height (measured)")
with c:
    show(r["height"], "Height from BSD (estimated)")

st.write(f"On the half not used for fitting: correlation {r['corr']:.2f}, "
         f"error {r['rmse']:.3g} (a flat guess gives {r['flat']:.3g}).")
if r["rmse"] >= r["flat"]:
    st.write("The BSD height is no better than a flat surface here, so trust AFM.")

if r["table"].empty:
    st.write("No clear features found.")
else:
    st.dataframe(r["table"][["rank", "type", "next_step", "evidence", "score"]], hide_index=True)
