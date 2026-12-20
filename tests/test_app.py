from pathlib import Path

from streamlit.testing.v1 import AppTest
from study_ui import study


def press(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_upload_and_summarization_pages():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    press(app, "Load sample notes")
    assert any("readable source units" in item.value for item in app.caption)
    press(app, "Continue to Summarization")
    app.segmented_control(key="document_type").set_value("Textbook or lecture notes").run()
    press(app, "Generate summary")
    assert any(metric.label == "Summary words" for metric in app.metric)


def test_app_offers_three_summarizers_and_flags_missing_bart(monkeypatch):
    monkeypatch.delenv("STUDY_BART_REPO", raising=False)
    real_status = study.model_status
    monkeypatch.setattr(study, "model_status", lambda key: (False, "Local checkpoint missing.")
                        if key in {"bart", "distilbart"} else real_status(key))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    press(app, "Load sample notes")
    press(app, "Continue to Summarization")
    assert "is not available" in app.warning[0].value and "TextRank" in app.warning[0].value
    assert next(button for button in app.button if button.label == "Generate summary").disabled
    app.checkbox[0].check().run()
    assert app.selectbox[0].options == ["Lead-k", "TextRank", "BART-base · academic"]
    app.selectbox[0].set_value("bart").run()
    assert "is not available" in app.warning[0].value and "TextRank" not in app.warning[0].value
    assert next(button for button in app.button if button.label == "Generate summary").disabled


def test_bart_download_runs_once_per_repo_and_only_when_missing(tmp_path, monkeypatch):
    import huggingface_hub

    calls = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo, **kwargs: calls.append((repo, kwargs)))
    monkeypatch.setenv("STUDY_MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(study, "model_status", lambda key: (False, "missing"))
    study.download_bart.clear()
    study.download_bart(None)
    study.download_bart("team/bart")
    study.download_bart("team/bart")
    assert calls == [("team/bart", {"revision": study.BART_REVISION, "local_dir": tmp_path / "bart-summary",
                                      "token": "hf_test"})]
    monkeypatch.setattr(study, "model_status", lambda key: (True, "ready"))
    study.download_bart("team/other")
    assert len(calls) == 1
    study.download_bart.clear()


def test_long_documents_are_not_sent_to_bart(monkeypatch):
    monkeypatch.setattr(study, "model_status", lambda key: (True, "ready"))
    monkeypatch.setattr(study, "MAX_NEURAL_WORDS", 10)
    monkeypatch.delenv("STUDY_BART_REPO", raising=False)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    press(app, "Load sample notes")
    press(app, "Continue to Summarization")
    app.checkbox[0].check().run()
    assert app.selectbox[0].options[-1] == "DistilBART · academic"  # offered once its checkpoint is ready
    app.selectbox[0].set_value("bart").run()
    assert "longer than 10 words" in app.warning[0].value
    assert next(button for button in app.button if button.label == "Generate summary").disabled


def test_document_type_picks_the_model_and_the_advanced_choice_wins(monkeypatch):
    monkeypatch.setattr(study, "model_status", lambda key: (True, "ready"))
    monkeypatch.delenv("STUDY_BART_REPO", raising=False)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    press(app, "Load sample notes")
    press(app, "Continue to Summarization")
    model = lambda: next(item.value for item in app.caption if item.value.startswith("Model: "))
    assert app.segmented_control(key="document_type").value == "Research paper" and model() == "Model: BART-base · academic"
    app.segmented_control(key="document_type").set_value("Textbook or lecture notes").run()
    assert model() == "Model: TextRank"
    app.checkbox[0].check().run()
    app.selectbox[0].set_value("lead").run()
    assert model() == "Model: Lead-k"


def test_app_extractive_summaries_use_the_benchmark_budget(monkeypatch):
    calls = []
    real = study.summarize
    monkeypatch.setattr(study, "summarize", lambda *args, **kwargs: calls.append(kwargs) or real(*args, **kwargs))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    press(app, "Load sample notes")
    press(app, "Continue to Summarization")
    app.segmented_control(key="document_type").set_value("Textbook or lecture notes").run()
    press(app, "Generate summary")
    assert calls[-1]["budget_words"] == 120


def test_neural_time_estimate():
    assert [study.neural_estimate(words) for words in (0, 600, 4290)] == [0, 25, 200]
