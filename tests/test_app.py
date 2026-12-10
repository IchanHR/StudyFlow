from pathlib import Path

from streamlit.testing.v1 import AppTest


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
