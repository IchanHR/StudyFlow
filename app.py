"""Streamlit entry point for StudyFlow, an academic summarization app."""

import logging

import streamlit as st

from study_ui import study

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
st.set_page_config(page_title="StudyFlow", page_icon="📚", layout="wide")

PAGES = {
    "Document Upload": study.upload,
    "Summarization": study.summarization,
}

st.sidebar.title("StudyFlow")
page = st.sidebar.radio("Page", list(PAGES))
if document := st.session_state.get("document"):
    st.sidebar.caption(f"Active document · {document.name}")
PAGES[page]()
