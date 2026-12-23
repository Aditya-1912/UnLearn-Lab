"""Read-only dashboard. No training dependencies are imported."""

import os
from pathlib import Path
import streamlit as st
from pages.views import render

st.set_page_config(page_title="UnlearnLab · Deletion audit", page_icon="🔬", layout="wide")
render(Path(os.getenv("UNLEARN_RESULTS", Path(__file__).parent / "results")))
