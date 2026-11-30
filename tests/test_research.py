import pytest

from scripts.human_eval import form_rows, sample_for_review
from scripts.prepare_data import article_key, parse_module, squad_rows
from src.evaluation import aggregate_ratings, csv_content, read_ratings
from src.records import assert_disjoint


def test_openstax_parser_excludes_reference_text_and_review():
    module = b"""<document xmlns="http://cnx.rice.edu/cnxml">
      <title>Sampling</title>
      <content>
        <para>A random sample estimates the population mean.</para>
        <section class="summary"><title>Summary</title><para>Reference words.</para></section>
        <section class="review-questions"><title>Review Questions</title><para>Review words.</para></section>
      </content>
      <glossary><definition><term>random sample</term><meaning>Definition.</meaning></definition></glossary>
    </document>"""
    assert parse_module(module) == ("Sampling", "A random sample estimates the population mean.",
                                    "Reference words.", ["random sample"])


def test_squad_article_split_and_offsets_are_preserved():
    groups = {"train": {"data science"}, "test": {"another article"}}
    rows = []
    for i, title in enumerate(("Data_Science", "Another Article")):
        rows.append({"id": str(i), "title": title, "context": "A linear model works.",
                     "question": "What works?", "answers": {"text": ["linear model"], "answer_start": [2]}})
    result = squad_rows(rows, groups)
    assert result["train"][0]["answer_start"] == 2 and result["test"][0]["article"] == "another article"
    assert article_key("Data%20Science") == "data science"
    with pytest.raises(ValueError, match="both"):
        assert_disjoint({"train": {"data science"}, "test": {"data science"}})


def test_human_review_is_blinded_and_aggregates_per_item():
    item = {"task": "question", "dataset": "squad", "id": "q1", "model": "test model",
            "verification_status": "Verified", "output": "What describes the data?",
            "source": "A regression describes the data.", "expected_answer": "regression"}
    selected, sections, questions = sample_for_review([item], 30, 100, 42)
    assert (sections, questions) == (0, 1)
    rows, key = form_rows(selected, 42)
    assert "model" not in rows[0] and "verification_status" not in rows[0]
    rows[0].update(reviewer_code="r1", fluency=3, answerability=4, usefulness=4)
    records = read_ratings(csv_content([rows[0], {**rows[0], "reviewer_code": "r2", "fluency": 5}]), key)
    result = aggregate_ratings(records)[0]
    assert result["fluency"] == 4 and result["usefulness_at_least_4"] == 1
