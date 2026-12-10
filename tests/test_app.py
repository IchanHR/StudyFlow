from pathlib import Path

from streamlit.testing.v1 import AppTest
from study_ui import study


def press(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_upload_and_summarization_pages():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.radio[0].set_value("Document Upload").run()
    press(app, "Load sample notes")
    assert any("readable source units" in item.value for item in app.caption)
    app.radio[0].set_value("Summarization").run()
    press(app, "Generate summary")
    assert any(metric.label == "Summary words" for metric in app.metric)


def test_app_offers_three_summarizers_and_flags_missing_bart(monkeypatch):
    monkeypatch.delenv("STUDY_BART_REPO", raising=False)
    real_status = study.model_status
    monkeypatch.setattr(study, "model_status", lambda key: (False, "Local checkpoint missing at bart-summary.")
                        if key == "bart" else real_status(key))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    press(app, "Load sample notes")
    app.radio[0].set_value("Summarization").run()
    assert app.selectbox[0].options == ["Lead-k", "TextRank", "BART-base · academic"]
    app.selectbox[0].set_value("bart").run()
    assert "is not available" in app.warning[0].value
    assert next(button for button in app.button if button.label == "Generate summary").disabled
