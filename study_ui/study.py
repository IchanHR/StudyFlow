import logging
import math
import os
from pathlib import Path

import streamlit as st

from src.models import ROOT, device_name, load_generator, model_path, model_status
from src.preprocessing import Chunk, DocumentError, extract
from src.summarization import MODELS, summarize

LOG = logging.getLogger(__name__)

DOCUMENT_STATE = ("document", "summaries", "demo")
# T5 stays in MODELS for the benchmark; the deployed app loads at most one neural model.
APP_MODELS = {key: MODELS[key] for key in ("lead", "textrank", "bart")}
# shortcut: a fixed word cap keeps BART from tying up a shared CPU server; raise it if the app gets a GPU.
MAX_NEURAL_WORDS = 20_000
# Hugging Face commit of the benchmarked checkpoint (best_validation_loss 2.9524946).
BART_REVISION = "b640caf5369b136220658c5f1f6baab1be8f67cc"
# Measured on Streamlit Cloud CPU: a 4,290-word paper made 7 chunks and took about 170 s (about 24 s a chunk).
WORDS_PER_CHUNK = 600
CPU_SECONDS_PER_CHUNK = 25
MODEL_HELP = ("Lead-k takes the first sentences of the document until the word budget is reached. "
              "TextRank picks the most central sentences of the whole document. "
              "BART-base writes a new summary in its own words; it is slower and can make mistakes.")
# Each document type runs the model that scored best on that kind of text (docs/RESULTS_REPORT.md).
DOCUMENT_TYPES = {"Research paper": "bart", "Textbook or lecture notes": "textrank"}
TYPE_HELP = {"Research paper": "Trained on research papers. Best for papers with an abstract and sections.",
             "Textbook or lecture notes": "Picks the most important sentences. In our tests it was the most "
                                          "accurate on textbook sections."}


def neural_estimate(words):
    """Rough CPU seconds for BART on a document of this length."""
    return math.ceil(words / WORDS_PER_CHUNK) * CPU_SECONDS_PER_CHUNK


def clear_document():
    for key in DOCUMENT_STATE:
        st.session_state.pop(key, None)


def install_document(filename, data, demo=False):
    document = extract(filename, data)
    clear_document()
    st.session_state.document = document
    st.session_state.demo = demo


def current_document():
    doc = st.session_state.get("document")
    if doc is None:
        st.info("No document loaded yet. Upload a file, or load the sample notes, on the Document Upload page.")
    elif st.session_state.get("demo"):
        st.caption("Demo source · example course notes")
    return doc


def upload():
    st.title("Document Upload")
    st.caption("PDF, PPTX, or TXT · up to 25 MB · processed by the app server and kept only for this session")
    uploader_key = f"upload_{st.session_state.get('upload_generation', 0)}"
    file = st.file_uploader("Academic material", type=["pdf", "pptx", "txt"], key=uploader_key)
    load, demo, clear = st.columns(3)
    if load.button("Extract document", disabled=file is None, type="primary"):
        try:
            with st.spinner("Extracting and cleaning source text…", show_time=True):
                install_document(file.name, file.getvalue())
            st.rerun()  # so the sidebar shows the new document
        except DocumentError as exc:
            st.error(str(exc))
    if demo.button("Load sample notes"):
        sample = ROOT / "fixtures" / "study_sample.txt"
        install_document(sample.name, sample.read_bytes(), demo=True)
        st.rerun()
    if clear.button("Clear document"):
        clear_document()
        st.session_state.upload_generation = st.session_state.get("upload_generation", 0) + 1
        st.rerun()
    document = current_document()
    if document:
        if st.button("Continue to Summarization", type="primary"):
            st.switch_page(st.Page(summarization))
        st.subheader("Extracted text")
        st.caption(f"{document.name} · {len(document.units)} readable source units (pages, slides "
                   f"or paragraphs) · {document.words:,} words")
        for warning in document.warnings:
            st.warning(warning)
        unit = st.selectbox("Source unit", document.units, format_func=lambda item: item.reference)
        st.text(unit.text)
        export = "\n\n".join(f"[{item.reference}]\n{item.text}" for item in document.units)
        st.download_button("Download extracted text", export, "extracted-text.txt", "text/plain")


@st.cache_resource(show_spinner="Downloading the fine-tuned BART model. This happens once per server.")
def download_bart(repository):
    if repository and not model_status("bart")[0]:
        from huggingface_hub import snapshot_download

        snapshot_download(repository, revision=BART_REVISION, local_dir=model_path("bart"),
                          token=os.getenv("HF_TOKEN") or None)


@st.cache_resource(show_spinner=False)
def cached_generator(key):
    return load_generator(key)


def select_available(selected, options, by_type=False):
    if selected == "bart":
        try:
            st.secrets.load_if_toml_exists()  # Root-level secrets become environment variables.
            # The repo is the cache key, so secrets added after the first visit still take effect.
            download_bart(os.getenv("STUDY_BART_REPO"))
        except Exception as exc:
            report_failure("Downloading BART", exc)
    available, detail = model_status(selected)
    if available:
        st.caption(detail)
    else:
        switch = " You can switch to Textbook or lecture notes, which uses TextRank." if by_type else ""
        st.warning(f"{options[selected]} is not available. {detail}{switch}")
    return available


def progress_bar():
    bar = st.progress(0, "Preparing")

    def update(done, total, label):
        bar.progress(done / max(1, total), label)

    return update


def report_failure(action, exc):
    LOG.warning("%s failed (%s)", action, type(exc).__name__)
    if "out of memory" in str(exc).lower():
        st.error(f"{action} ran out of memory. Restart with STUDY_DEVICE=cpu or close other GPU applications.")
    else:
        st.error(f"{action} failed. {exc}")


def summary_text(result):
    return " ".join(part.text for part in result.parts) if result.extractive else result.text


def display_summary(result, document):
    cols = st.columns(4)
    cols[0].metric("Source words", result.original_words)
    cols[1].metric("Summary words", result.summary_words)
    cols[2].metric("Source to summary", f"{result.compression:.2f}×" if result.compression else "n/a")
    device = "CPU" if result.extractive else device_name().upper()
    cols[3].metric(f"Time ({device})", f"{result.seconds:.2f} s")
    if not result.extractive:
        st.caption("Source ranges identify the input to each draft. Check generated claims against those passages.")
    if result.merged:
        st.caption("The chunk summaries were merged into one summary.")
    source_map = {unit.reference: unit.text for unit in document.units}
    parts = result.parts
    if result.extractive:  # picked sentences read as one paragraph, with their sources together below
        parts = [Chunk(summary_text(result), tuple(dict.fromkeys(r for p in parts for r in p.references)))]
    for part in parts:
        st.text(part.text or "The model returned empty text for this chunk.")
        with st.expander(f"Source · {', '.join(part.references)}"):
            for ref in part.references:
                st.caption(ref)
                st.text(source_map[ref])


def summarization():
    st.title("Summarization")
    document = current_document()
    if document is None:
        return
    # DistilBART is a research model: offered only where its local checkpoint exists, never downloaded.
    options = {**APP_MODELS, **({"distilbart": MODELS["distilbart"]} if model_status("distilbart")[0] else {})}
    kind = st.segmented_control("Document type", list(DOCUMENT_TYPES), default="Research paper", required=True,
                                key="document_type")
    st.caption(TYPE_HELP[kind])
    model_line = st.empty()  # filled below, once the advanced choice is known
    with st.expander("Advanced: choose the model yourself"):
        manual = st.checkbox("Choose the model myself", key="choose_model")
        if manual:
            selected = st.selectbox("Summary model", options, format_func=options.get, key="summary_model",
                                    help=MODEL_HELP)
    if not manual:
        selected = DOCUMENT_TYPES[kind]
    model_line.caption(f"Model: {options[selected]}")
    ready = select_available(selected, options, by_type=not manual)
    neural = selected not in {"lead", "textrank"}
    # Same 120-word budget as the benchmark (scripts/benchmark.py --budget-words).
    budget = None if neural else st.slider("Summary length (words)", 40, 400, 120, 20,
                                           key=f"summary_length_{selected}",
                                           help="120 words is the length we tested.")
    second_stage = neural and st.checkbox("Merge the chunk summaries into one", value=False,
                                           help="Long documents are summarized in parts. When ticked, the "
                                                "part summaries are combined into one short summary.")
    too_long = neural and document.words > MAX_NEURAL_WORDS
    if too_long:
        st.warning(f"This document is longer than {MAX_NEURAL_WORDS:,} words, which would take too long on the "
                   "shared server. Use TextRank or Lead-k, or upload a shorter part.")
    if neural and not too_long:
        seconds = neural_estimate(document.words)
        if device_name() != "cpu" or seconds <= 60:
            st.caption("Estimated time: under a minute.")
        else:
            st.caption(f"Estimated time: about {round(seconds / 60)} minutes on the free server.")
            st.info("Long papers take a few minutes on the free server. Keep this tab open and do not change "
                    "settings while it runs, because that restarts the summary.")
    if st.button("Generate summary", type="primary", disabled=not ready or too_long):
        try:
            with st.status("Generating summary", expanded=True) as status:
                engine = None
                if neural:
                    st.write(f"Loading {MODELS[selected]} on {device_name()}.")
                    engine = cached_generator(selected)
                with st.spinner("Working", show_time=True):
                    result = summarize(document, selected, engine=engine, second_stage=second_stage,
                                       progress=progress_bar(), budget_words=budget)
                st.session_state.setdefault("summaries", {})[selected] = result
                status.update(label="Summary complete", state="complete", expanded=False)
        except Exception as exc:
            report_failure("Summarization", exc)
    if result := st.session_state.get("summaries", {}).get(selected):
        st.subheader(MODELS[selected])
        display_summary(result, document)
        st.download_button("Download summary", summary_text(result), f"{Path(document.name).stem}-summary.txt",
                           "text/plain")
