"""Streamlit entry point for the NLP study project."""

import logging

import streamlit as st

from study_ui import research, study

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
st.set_page_config(page_title="Academic NLP Study Lab", page_icon="📚", layout="wide")

PAGES = {
    "Dashboard": study.dashboard,
    "Document Upload": study.upload,
    "Summarization": study.summarization,
    "Question Generation": study.questions,
    "Flashcard Study": study.flashcards,
    "Short Answer Quiz": study.quiz,
    "Model Comparison": research.comparison,
    "Evaluation Results": research.evaluation,
    "Project Methodology": research.methodology,
}

st.sidebar.title("Academic NLP Study Lab")
area = st.sidebar.radio("Workspace", ["Study", "Research"], horizontal=True)
choices = list(PAGES)[:6] if area == "Study" else list(PAGES)[6:]
page = st.sidebar.radio("Page", choices, key=f"navigation_{area}")
if document := st.session_state.get("document"):
    st.sidebar.caption(f"Active document · {document.name}")
PAGES[page]()
