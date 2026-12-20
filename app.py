"""Streamlit entry point for StudyFlow, an academic summarization app."""

import logging

import streamlit as st

from study_ui import study

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
st.set_page_config(page_title="StudyFlow", page_icon="📚", layout="wide")

page = st.navigation([
    st.Page(study.upload, title="Document Upload", icon=":material/upload_file:", default=True),
    st.Page(study.summarization, title="Summarization", icon=":material/summarize:"),
])
st.sidebar.title("StudyFlow")
if document := st.session_state.get("document"):
    st.sidebar.caption(f"Active document · {document.name} · {document.words:,} words")
st.sidebar.caption("About: StudyFlow summarizes academic papers, textbooks and lecture notes. "
                   "[Source on GitHub](https://github.com/IchanHR/StudyFlow)")
page.run()
