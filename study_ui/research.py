import csv
import json

import plotly.express as px
import streamlit as st

from src.evaluation import RATING_SCALE, aggregate_ratings, csv_content, read_ratings
from src.models import configured_path
from src.summarization import MODELS
from study_ui.study import display_summary


def available_runs():
    directory = configured_path("STUDY_RESULTS_DIR", "results")
    return sorted(directory.glob("*/run.json"), key=lambda path: path.stat().st_mtime, reverse=True)


def pick_run():
    runs = available_runs()
    if not runs:
        st.info("No benchmark run is available. Run scripts.benchmark to produce measurements.")
        return None
    selected = st.selectbox("Benchmark run", runs, format_func=lambda path: path.parent.name)
    try:
        run = json.loads(selected.read_text(encoding="utf-8"))
        if not isinstance(run.get("metrics"), list) or not isinstance(run.get("outputs"), list):
            raise ValueError("The run file has an unexpected schema.")
    except (ValueError, OSError) as exc:
        st.error(f"Could not load this run. {exc}")
        return None
    return selected.parent, run


def comparison():
    st.title("Model Comparison")
    summaries = st.session_state.get("summaries", {})
    document = st.session_state.get("document")
    st.subheader("Current document")
    if summaries and document:
        labels = st.multiselect("Summaries to inspect", list(summaries), default=list(summaries),
                                format_func=MODELS.get)
        st.dataframe([{"Model": MODELS[m], "Summary words": summaries[m].summary_words,
                       "Compression": summaries[m].compression, "Processing seconds": summaries[m].seconds}
                      for m in labels], hide_index=True)
        if labels:
            for tab, key in zip(st.tabs([MODELS[m] for m in labels]), labels):
                with tab:
                    display_summary(summaries[key], document)
    else:
        st.info("Generate summaries in the Study workspace to compare them on the same document.")
    st.subheader("Benchmark comparison")
    selected = pick_run()
    if selected is None:
        return
    folder, run = selected
    rows = run["metrics"]
    if not rows:
        st.info("This run contains no measured comparisons.")
        return
    cohort = st.selectbox("Evaluation cohort", sorted({(r["task"], r["dataset"]) for r in rows}),
                          format_func=lambda x: f"{x[0].title()} · {x[1]}")
    rows = [r for r in rows if (r["task"], r["dataset"]) == cohort]
    st.dataframe(rows, hide_index=True)
    fields = [key for key in dict.fromkeys(key for row in rows for key in row)
              if key not in {"task", "dataset", "model", "examples"}]
    if fields:
        field = st.selectbox("Chart metric", fields)
        chart = px.bar([row for row in rows if row.get(field) is not None], x="model", y=field,
                       labels={"model": "Model", field: field.replace("_", " ").title()})
        chart.update_traces(marker_color="#165A5A")
        st.plotly_chart(chart)
    display_saved_ratings(folder)


def display_saved_ratings(folder):
    path = folder / "human_scores.csv"
    if path.is_file():
        try:
            with path.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            with st.expander("Measured human ratings"):
                st.dataframe(rows, hide_index=True)
                st.download_button("Export saved human scores", path.read_bytes(), "human_scores.csv", "text/csv")
        except (OSError, ValueError) as exc:
            st.warning(f"Could not read the saved human ratings. {exc}")


def evaluation():
    st.title("Evaluation Results")
    selected = pick_run()
    if selected is None:
        return
    folder, run = selected
    st.caption(f"Run {folder.name} · {run.get('created_at', 'time unavailable')} · "
               f"{run.get('device', 'device unavailable')}")
    if run.get("skipped"):
        with st.expander("Unavailable measurements"):
            for detail in run["skipped"]:
                st.text(detail)
    st.dataframe(run["metrics"], hide_index=True)
    if run["metrics"]:
        st.download_button("Export measured metrics", csv_content(run["metrics"]), "metrics.csv", "text/csv")
    if rows := run["outputs"]:
        st.subheader("Inspect outputs and references")
        model = st.selectbox("Model", sorted({row["model"] for row in rows}))
        options = [i for i, row in enumerate(rows) if row["model"] == model]
        active = st.selectbox("Example", options, format_func=lambda i: f"{rows[i]['dataset']} · {rows[i]['id']}")
        row = rows[active]
        if attribution := row.get("attribution"):
            st.caption(attribution)
        for heading, field in (("Model output", "output"), ("Reference", "reference"), ("Source", "source")):
            with st.expander(heading, expanded=field != "source"):
                st.text(row[field] if isinstance(row[field], str) else ", ".join(row[field]))
        if row.get("verification_status"):
            st.caption(f"{row['verification_status']} · {row.get('verification_reason', '')}")
        if row.get("expected_answer"):
            st.text(f"Expected: {row['expected_answer']}\nExtracted: {row.get('qa_answer', '')}")
        if row.get("source_ranges"):
            st.text(f"Source ranges: {row['source_ranges']}")
        st.download_button("Export individual outputs", csv_content(rows), "outputs.csv", "text/csv")
    st.subheader("Human evaluation")
    st.caption(RATING_SCALE)
    display_saved_ratings(folder)
    form = folder / "human_forms.csv"
    key = folder / "human_key.json"
    if form.is_file() and key.is_file():
        st.download_button("Download blind rating form", form.read_bytes(), "human_forms.csv", "text/csv")
        completed = st.file_uploader("Completed ratings CSV", type="csv")
        if completed:
            try:
                ratings = read_ratings(completed.getvalue().decode("utf-8-sig"),
                                       json.loads(key.read_text(encoding="utf-8")))
                if not ratings:
                    st.info("The uploaded file contains no rating rows.")
                    return
                scores = aggregate_ratings(ratings)
                st.dataframe(scores, hide_index=True)
                st.download_button("Export aggregate human scores", csv_content(scores),
                                   "human_scores.csv", "text/csv")
            except (OSError, ValueError, UnicodeError) as exc:
                st.error(str(exc))
    else:
        st.info("Run scripts.human_eval for this benchmark to generate an exportable scoring form.")


def methodology():
    st.title("Project Methodology")
    st.subheader("Document summarization")
    st.write("Lead-k selects the first k sentences in each source unit. TextRank ranks sentences "
             "with PageRank over a sparse cosine-similarity graph of TF-IDF vectors, then restores source order. "
             "BART-base and T5-base learn from arXiv articles and abstracts. A local instruction model provides the zero-shot comparison.")
    st.write("Neural generation starts with token-budgeted chunks. Drafts are merged in order, and an optional second pass "
             "can condense a merged draft that fits the model. Source ranges identify input provenance.")
    st.subheader("Concept extraction and study questions")
    st.write("spaCy extracts named entities and noun phrases. TF-IDF ranks noun phrases across sentences. "
             "KeyBERT ranks keyphrases against local document embeddings. The lightweight TF-IDF keyphrase method is available independently.")
    st.write("Cloze generation blanks a source span. T5 generates a question from an explicitly marked answer in context. "
             "Independent extractive QA predicts a span from the original source. Normalized exact match, token F1, and an optional "
             "QA score threshold control the study filter.")
    st.subheader("Evaluation design")
    st.write("The arXiv benchmark uses the official test split. OpenStax sections test transfer to textbooks, with publisher "
             "summaries and chapter glossary terms. SQuAD follows the published Du article lists. The research QA checkpoint is "
             "trained on the QG training articles and checked for supervised article overlap with the benchmark.")
    st.write("Glossaries omit some valid concepts, and SQuAD spans reflect the questions annotators asked. "
             "ROUGE, BLEU, and BERTScore measure reference agreement. Human reviewers rate faithfulness, coverage, readability, "
             "fluency, answerability, and educational usefulness.")
    st.subheader("Research targets")
    st.write("Compare ROUGE-L and BERTScore to both extractive methods on both summary corpora. Target mean human "
             "faithfulness of at least 4.0 and usefulness of at least 4 for 70% of verified flashcards. Compare question scores "
             "against the cloze baseline, answerability ratings across verification groups, and latency and memory against the zero-shot model.")
