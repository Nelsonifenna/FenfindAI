"""FenfindAI dashboard entry point.

    streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="FenfindAI · Autonomous research agent", page_icon="🛰️", layout="wide")

from ui.dashboard import build_navigation  # noqa: E402  (set_page_config must run first)

build_navigation()
