import logging
import random

import streamlit as st

from src.concepts import METHODS, extract_concepts
from src.models import ROOT, device_name, load_generator, load_keybert, load_qa, model_status
from src.preprocessing import DocumentError, extract, word_count
from src.questions import QUESTION_METHODS, generate_questions
from src.summarization import MODELS, summarize
from src.verification import MatchRules, answer_match, verification_counts, verify

LOG = logging.getLogger(__name__)

DOCUMENT_STATE = ("document", "summaries", "concepts", "questions", "verification", "rules",
                  "study_order", "study_index", "study_reveal", "study_marks",
                  "quiz_index", "quiz_answers", "quiz_round", "demo")


def clear_document():
    for key in DOCUMENT_STATE:
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith("response_"):
            st.session_state.pop(key)


def install_document(filename, data, demo=False):
    document = extract(filename, data)
    clear_document()
    st.session_state.document = document
    st.session_state.demo = demo


def dashboard():
    st.title("Automated Summarization and Study-Question Generation")
    st.write("Summarize academic material, trace the output to its source, and study questions screened by an extractive QA model.")
    document = st.session_state.get("document")
    summaries = st.session_state.get("summaries", {})
    counts = verification_counts(st.session_state.get("questions", []), st.session_state.get("verification", {}))
    cols = st.columns(3)
    cols[0].metric("Source words", f"{word_count(document.text):,}" if document else "—")
    cols[1].metric("Summaries this session", len(summaries))
    cols[2].metric("Verified questions", counts["verified"])
    st.subheader("Study workflow")
    st.write("Upload and inspect the source, generate a summary and concepts, then generate and verify questions before studying.")
    st.subheader("Model availability")
    st.dataframe([{"Model": label, "Status": model_status(key)[1]}
                  for key, label in {**MODELS, "questions": QUESTION_METHODS["questions"],
                                     "qa": "Extractive QA verifier"}.items()], hide_index=True)


def current_document():
    doc = st.session_state.get("document")
    if doc is None:
        st.info("Load a document in Document Upload.")
    elif st.session_state.get("demo"):
        st.caption("Demo source · example course notes")
    return doc


def upload():
    st.title("Document Upload")
    st.caption("PDF, PPTX, or TXT · up to 25 MB · processed on this machine")
    uploader_key = f"upload_{st.session_state.get('upload_generation', 0)}"
    file = st.file_uploader("Academic material", type=["pdf", "pptx", "txt"], key=uploader_key)
    load, demo, clear = st.columns(3)
    if load.button("Extract document", disabled=file is None, type="primary"):
        try:
            with st.spinner("Extracting and cleaning source text…", show_time=True):
                install_document(file.name, file.getvalue())
        except DocumentError as exc:
            st.error(str(exc))
    if demo.button("Load sample notes"):
        sample = ROOT / "fixtures" / "study_sample.txt"
        install_document(sample.name, sample.read_bytes(), demo=True)
    if clear.button("Clear document and study data"):
        clear_document()
        st.session_state.upload_generation = st.session_state.get("upload_generation", 0) + 1
        st.rerun()
    document = current_document()
    if document:
        st.subheader("Extracted text")
        st.caption(f"{document.name} · {len(document.units)} readable source units · "
                   f"{word_count(document.text):,} words · {document.seconds:.2f} seconds")
        for warning in document.warnings:
            st.warning(warning)
        unit = st.selectbox("Source unit", document.units, format_func=lambda item: item.reference)
        st.text(unit.text)
        export = "\n\n".join(f"[{item.reference}]\n{item.text}" for item in document.units)
        st.download_button("Download extracted text", export, "extracted-text.txt", "text/plain")


def select_available(label, options, key):
    status = {option: model_status(option) for option in options}
    selected = st.selectbox(label, options, format_func=options.get, key=key)
    available, detail = status[selected]
    st.caption(detail)
    return selected, available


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


def display_summary(result, document):
    cols = st.columns(4)
    cols[0].metric("Source words", result.original_words)
    cols[1].metric("Summary words", result.summary_words)
    cols[2].metric("Source to summary", f"{result.compression:.2f}×" if result.compression else "—")
    cols[3].metric("Processing time", f"{result.seconds:.2f} s")
    if not result.extractive:
        st.caption("Source ranges identify the input to each draft. Check generated claims against those passages.")
    if result.merged:
        st.caption("A second generation pass condensed the merged draft.")
    source_map = {unit.reference: unit.text for unit in document.units}
    for part in result.parts:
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
    selected, ready = select_available("Summary model", MODELS, "summary_model")
    k = (st.slider("Sentences per source unit" if selected == "lead" else "Sentences per document",
                   1, 20, 2 if selected == "lead" else 3, key=f"summary_length_{selected}")
         if selected in {"lead", "textrank"} else 3)
    second_stage = (st.checkbox("Condense the merged draft if it fits the model")
                    if selected not in {"lead", "textrank"} else False)
    if st.button("Generate summary", type="primary", disabled=not ready):
        try:
            with st.status("Generating summary", expanded=True) as status:
                engine = None
                if selected not in {"lead", "textrank"}:
                    st.write(f"Loading {MODELS[selected]} on {device_name()}.")
                    engine = load_generator(selected)
                result = summarize(document, selected, k, engine, second_stage, progress_bar())
                st.session_state.setdefault("summaries", {})[selected] = result
                status.update(label="Summary complete", state="complete", expanded=False)
        except Exception as exc:
            report_failure("Summarization", exc)
    if result := st.session_state.get("summaries", {}).get(selected):
        st.subheader(MODELS[selected])
        display_summary(result, document)
        st.download_button("Download summary", result.text, "summary.txt", "text/plain")
    st.subheader("Key concepts")
    method, concept_ready = select_available("Concept method", METHODS, "concept_method")
    limit = st.slider("Maximum concepts", 3, 30, 10)
    if st.button("Extract concepts", disabled=not concept_ready):
        try:
            with st.spinner(f"Running {METHODS[method]}…", show_time=True):
                encoder = load_keybert() if method == "keybert" else None
                concepts = extract_concepts(document, method, limit, encoder)
                st.session_state.setdefault("concepts", {})[method] = concepts
        except Exception as exc:
            report_failure("Concept extraction", exc)
    for key, concepts in st.session_state.get("concepts", {}).items():
        with st.expander(METHODS[key], expanded=(key == method)):
            if not concepts:
                st.info("This method found no eligible concepts.")
            st.dataframe([{"Concept": c.text, "Rank score": round(c.score, 3),
                           "Source units": ", ".join(dict.fromkeys(u.reference for u in c.sources))}
                          for c in concepts], hide_index=True)
            if concepts:
                concept = st.selectbox("Inspect concept evidence", concepts, format_func=lambda c: c.text,
                                       key=f"concept_evidence_{key}")
                for source in concept.sources:
                    st.caption(source.reference)
                    st.text(source.text)


def _reset_study():
    for key in ("study_order", "study_index", "study_reveal", "study_marks", "quiz_index",
                "quiz_answers", "quiz_round"):
        st.session_state.pop(key, None)
    for key in list(st.session_state):
        if key.startswith("response_"):
            st.session_state.pop(key)


def questions():
    st.title("Question Generation")
    document = current_document()
    if document is None:
        return
    method, ready = select_available("Generation method", QUESTION_METHODS, "generation_method")
    methods = st.session_state.get("concepts", {})
    options = [key for key in methods if methods[key]]
    source_method = st.selectbox("Concept candidates", [None, *options],
                                 format_func=lambda key: METHODS[key] if key else "Extract TF-IDF keyphrases")
    limit = st.slider("Maximum questions", 1, 30, 10)
    if st.button("Generate candidate questions", disabled=not ready, type="primary"):
        try:
            with st.status("Generating candidates", expanded=True) as status:
                concepts = methods[source_method] if source_method else extract_concepts(document, limit=limit * 3)
                engine = None
                if method == "questions":
                    st.write(f"Loading {QUESTION_METHODS[method]} on {device_name()}.")
                    engine = load_generator(method)
                batch = generate_questions(document, concepts, method, limit, engine, progress_bar())
                st.session_state.questions = batch
                st.session_state.verification = {}
                _reset_study()
                status.update(label="Generation complete", state="complete", expanded=False)
        except Exception as exc:
            report_failure("Question generation", exc)
    batch = st.session_state.get("questions")
    if batch is None:
        return
    if not batch:
        st.info("No eligible questions were generated. Try material with longer sentences or another concept method.")
        return
    st.subheader("Verify against the original source")
    available, detail = model_status("qa")
    st.caption(f"{detail} Automatic verification can miss valid answers or accept incorrect ones.")
    with st.form("verification_rules"):
        columns = st.columns(3)
        mode = columns[0].selectbox("Match rule", ["exact_or_f1", "exact"],
                                    format_func=lambda value: "Exact match or token F1" if value == "exact_or_f1" else "Exact match")
        f1 = columns[1].slider("Minimum token F1", 0.0, 1.0, 0.8, 0.05)
        confidence = columns[2].slider("Minimum QA score", 0.0, 1.0, 0.0, 0.05)
        remove_articles = st.checkbox("Ignore English articles", value=True)
        submit = st.form_submit_button("Run independent verification", disabled=not available)
    if submit:
        rules = MatchRules(mode, f1, confidence, remove_articles)
        try:
            with st.status("Loading extractive QA", expanded=True) as status:
                qa = load_qa()
                progress = progress_bar()
                checked = {}
                for i, question in enumerate(batch):
                    progress(i, len(batch), f"Verifying question {i + 1} of {len(batch)}")
                    checked[question.identity] = verify(question, qa, rules)
                progress(1, 1, "Verification complete")
                st.session_state.verification = checked
                st.session_state.rules = rules
                _reset_study()
                status.update(label="Verification complete", state="complete", expanded=False)
        except Exception as exc:
            report_failure("Verification", exc)
    checked = st.session_state.get("verification", {})
    counts = verification_counts(batch, checked)
    if previous := st.session_state.get("rules"):
        match_label = ("exact match" if previous.mode == "exact" else
                       f"exact match or token F1 ≥ {previous.min_f1:.2f}")
        st.caption(f"Last verification used {match_label} and a QA score floor of {previous.min_confidence:.2f}.")
    columns = st.columns(4)
    for column, field in zip(columns, ("generated", "verified", "rejected", "answerability_rate")):
        value = counts[field]
        column.metric(field.replace("_", " ").capitalize(),
                      f"{value:.1%}" if field == "answerability_rate" and value is not None else
                      (value if value is not None else "—"))
    filter_status = st.selectbox("Inspect candidates", ["All", "Verified", "Rejected", "Pending"])
    for i, question in enumerate(batch, 1):
        check = checked.get(question.identity)
        status = check.status if check else "Pending"
        if filter_status not in {"All", status}:
            continue
        with st.expander(f"Question {i} · {status} · {question.source.reference}"):
            st.caption(QUESTION_METHODS[question.method])
            st.text(question.text)
            show_answer(question, surrounding=False)
            st.caption("Surrounding source passage")
            st.text(question.passage)
            if check:
                st.caption(f"{check.reason} Token F1 {check.f1:.2f}.")
                if check.predicted:
                    st.text(f"Extracted answer\n{check.predicted}")


def verified_questions():
    current_document()
    checked = st.session_state.get("verification", {})
    verified = [q for q in st.session_state.get("questions", [])
                if q.identity in checked and checked[q.identity].status == "Verified"]
    if not verified:
        st.info("There are no verified questions in this session. Verify candidates in Question Generation.")
    return verified


def show_answer(question, surrounding=True):
    st.markdown("**Expected answer**")
    st.text(question.expected)
    st.caption(f"Supporting sentence · {question.source.reference}")
    st.text(question.source.text)
    if surrounding:
        with st.expander("Read the surrounding source passage"):
            st.text(question.passage)


def flashcards():
    st.title("Flashcard Study")
    cards = verified_questions()
    if not cards:
        return
    state = st.session_state
    order = state.setdefault("study_order", list(range(len(cards))))
    index = state.setdefault("study_index", 0)
    marks = state.setdefault("study_marks", {})
    nav = st.columns(3)
    if nav[0].button("Previous", disabled=index == 0):
        index -= 1
    if nav[1].button("Next", disabled=index == len(order) - 1):
        index += 1
    shuffled = nav[2].button("Shuffle")
    if shuffled:
        random.shuffle(order)
        index = 0
    if index != state.study_index or shuffled:
        state.study_reveal = False
    state.study_index = index
    question = cards[order[index]]
    st.caption(f"Card {index + 1} of {len(cards)} · {question.source.reference}")
    st.text(question.text)
    if st.button("Reveal answer", type="primary"):
        state.study_reveal = True
    if state.get("study_reveal"):
        show_answer(question)
        first, second = st.columns(2)
        if first.button("Mark correct"):
            marks[question.identity] = True
        if second.button("Mark incorrect"):
            marks[question.identity] = False
        if question.identity in marks:
            st.caption(f"This card is marked {'correct' if marks[question.identity] else 'incorrect'}.")
    st.progress(len(marks) / len(cards), f"{len(marks)} of {len(cards)} reviewed · {sum(marks.values())} correct")


def quiz():
    st.title("Short Answer Quiz")
    cards = verified_questions()
    if not cards:
        return
    st.caption("Grading uses normalized exact match and token overlap. Check the source for equivalent answers.")
    state = st.session_state
    answers = state.setdefault("quiz_answers", {})
    index = state.setdefault("quiz_index", 0)
    round_id = state.setdefault("quiz_round", 0)
    st.progress(len(answers) / len(cards), f"{len(answers)} of {len(cards)} answered · "
                f"{sum(item[0] for item in answers.values())} matched")
    if index == len(cards):
        st.success(f"Quiz complete. {sum(item[0] for item in answers.values())} of {len(cards)} matched.")
        if st.button("Start again"):
            state.quiz_index, state.quiz_answers, state.quiz_round = 0, {}, round_id + 1
            st.rerun()
        return
    question = cards[index]
    st.caption(f"Question {index + 1} of {len(cards)} · {question.source.reference}")
    st.text(question.text)
    rules = state.get("rules", MatchRules())
    if question.identity not in answers:
        with st.form("quiz_answer"):
            value = st.text_input("Your answer", key=f"response_{round_id}_{index}")
            submit = st.form_submit_button("Check answer", type="primary")
        if submit and value.strip():
            exact, f1 = answer_match(value, question.expected, rules.remove_articles)
            answers[question.identity] = (rules.accepts(exact, f1), f1)
            st.rerun()
        elif submit:
            st.warning("Type an answer before checking.")
    else:
        correct, f1 = answers[question.identity]
        (st.success if correct else st.info)(f"{'Answer matched.' if correct else 'Answer differed.'} Token F1 {f1:.2f}.")
        show_answer(question)
        if st.button("See results" if index + 1 == len(cards) else "Next question"):
            state.quiz_index += 1
            st.rerun()
