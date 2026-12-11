"""HyperScope — Clinical Hypertension Intelligence.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(page_title="HyperScope · Hypertension Intelligence", page_icon="🩺", layout="wide")

with st.sidebar:
    st.markdown("## HyperScope")
    st.caption("Population-level hypertension patterns for primary-care teams. Educational decision support, not diagnosis.")

pages = st.navigation([
    st.Page(ROOT / "views" / "overview.py", title="Data Overview", icon=":material/groups:", default=True),
    st.Page(ROOT / "views" / "explore.py", title="Interactive Visualisation", icon=":material/insights:"),
    st.Page(ROOT / "views" / "methods.py", title="Methods & Limitations", icon=":material/menu_book:"),
])
pages.run()
