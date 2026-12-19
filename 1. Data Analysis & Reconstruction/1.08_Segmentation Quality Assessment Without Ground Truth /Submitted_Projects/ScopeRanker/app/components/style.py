import streamlit as st

CSS = """
<style>
.block-container{padding-top:1.2rem;max-width:1400px}
.hero{background:linear-gradient(120deg,#0b3c49 0%,#0f766e 100%);padding:1.3rem 1.6rem;border-radius:14px;color:#fff;margin-bottom:1rem}
.hero h1{margin:0;font-size:1.8rem;color:#fff;letter-spacing:-.01em}
.hero p{margin:.3rem 0 0;opacity:.92;font-size:.98rem}
.pill{display:inline-block;padding:2px 10px;border-radius:999px;font-size:.74rem;font-weight:600;margin-right:6px}
.pill.warn{background:#fef3c7;color:#92400e}.pill.ok{background:#d1fae5;color:#065f46}.pill.info{background:#dbeafe;color:#1e40af}
.step{font-weight:700;color:#0f766e}
div[data-testid="stTabs"] button[role="tab"]{font-weight:600}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title, subtitle):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def pill(text, kind="info"):
    st.markdown(f'<span class="pill {kind}">{text}</span>', unsafe_allow_html=True)


def kpi(col, label, value, help=None):
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help)
