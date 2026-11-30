from pathlib import Path

from streamlit.testing.v1 import AppTest
from study_ui import study


def press(app, label):
    next(button for button in app.button if button.label == label).click().run()
    assert not app.exception


def test_study_ui_and_research_pages():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    assert not app.exception
    app.radio[1].set_value("Document Upload").run()
    press(app, "Load sample notes")
    assert any("readable source units" in item.value for item in app.caption)
    app.radio[1].set_value("Summarization").run()
    press(app, "Generate summary")
    press(app, "Extract concepts")
    assert any(metric.label == "Summary words" for metric in app.metric)
    app.radio[1].set_value("Question Generation").run()
    press(app, "Generate candidate questions")
    assert int(next(metric.value for metric in app.metric if metric.label == "Generated")) > 0
    for page in ["Flashcard Study", "Short Answer Quiz"]:
        app.radio[1].set_value(page).run()
        assert not app.exception
        assert any("no verified questions" in item.value for item in app.info)
    app.radio[0].set_value("Research").run()
    for page in ["Model Comparison", "Evaluation Results", "Project Methodology"]:
        app.radio[1].set_value(page).run()
        assert not app.exception


def test_verified_cards_and_quiz_use_pipeline_state(monkeypatch):
    real_status = study.model_status
    monkeypatch.setattr(study, "model_status",
                        lambda key: (True, "Test verifier") if key == "qa" else real_status(key))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    app.radio[1].set_value("Document Upload").run()
    press(app, "Load sample notes")
    app.radio[1].set_value("Question Generation").run()
    app.slider[0].set_value(1)
    press(app, "Generate candidate questions")
    question = app.session_state["questions"][0]
    start = question.passage.index(question.expected)

    def qa(**kwargs):
        assert kwargs["context"] == question.passage
        return {"start": start, "end": start + len(question.expected), "score": 0.9}

    monkeypatch.setattr(study, "load_qa", lambda: qa)
    press(app, "Run independent verification")
    app.radio[1].set_value("Flashcard Study").run()
    press(app, "Reveal answer")
    press(app, "Mark correct")
    assert any("marked correct" in item.value for item in app.caption)
    app.radio[1].set_value("Short Answer Quiz").run()
    app.text_input[0].set_value(question.expected)
    press(app, "Check answer")
    press(app, "See results")
    assert "1 of 1 matched" in app.success[0].value
