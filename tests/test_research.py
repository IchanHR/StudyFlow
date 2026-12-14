import pytest

from scripts.benchmark import checked_manifest
from scripts.human_eval import form_rows, sample_for_review
from scripts.prepare_data import clean_arxiv, parse_module
from src.evaluation import aggregate_ratings, csv_content, read_ratings
from src.records import assert_disjoint, write_json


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


def test_arxiv_cleaning_removes_markers_and_token_spaces():
    text = "the mass @xmath12 of layers@xcite , see ( @xcite ; @xcite ) .\n the model 's fig . 2 ( right ) [ a ] ."
    assert clean_arxiv(text) == "the mass [math] of layers, see.\nthe model's fig. 2 (right) [a]."
    assert clean_arxiv(" @xcite \n ") == ""


def test_overlapping_splits_are_rejected():
    with pytest.raises(ValueError, match="both"):
        assert_disjoint({"train": {"data science"}, "test": {"data science"}})


def test_human_review_is_blinded_and_aggregates_per_item():
    item = {"task": "summary", "dataset": "openstax", "id": "s1", "model": "test model",
            "output": "A regression describes the data.", "source": "A regression describes the data well.",
            "reference": "Regression describes data."}
    selected, sections = sample_for_review([item], 30, 42)
    assert sections == 1
    rows, key = form_rows(selected, 42)
    assert "model" not in rows[0]
    rows[0].update(reviewer_code="r1", faithfulness=3, coverage=4, readability=4)
    records = read_ratings(csv_content([rows[0], {**rows[0], "reviewer_code": "r2", "faithfulness": 5}]), key)
    result = aggregate_ratings(records)[0]
    assert result["faithfulness"] == 4 and result["ratings"] == 2


def test_benchmark_refuses_models_trained_on_test_articles(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDY_MODEL_DIR", str(tmp_path))
    write_json(tmp_path / "bart-summary" / "study_checkpoint.json",
               {"article_ids": {"train": ["a", "b"], "validation": ["c"]}})
    assert checked_manifest("bart", {"x", "y"})["article_ids"]["train"] == ["a", "b"]
    with pytest.raises(ValueError, match="overlaps with 1 held-out"):
        checked_manifest("bart", {"c", "y"})


def test_training_targets_end_at_a_sentence_boundary():
    from training.runner import sentence_target

    words = lambda text_target: {"input_ids": text_target.split()}  # one token per word
    assert sentence_target("One two three. Four five six. Seven", words, 6) == "One two three. Four five six."
    assert sentence_target("Short enough.", words, 7) == "Short enough."
    assert sentence_target("One very long first sentence here.", words, 3) == "One very long first sentence here."
