import io
from pathlib import Path

import pymupdf
import pytest
from pptx import Presentation
from pptx.util import Inches

from src.concepts import extract_concepts
from src.evaluation import aggregate_outputs, bleu4, concept_scores, overlap_scores
from src.preprocessing import DocumentError, SourceUnit, chunk_sentences, extract, sentences
from src.questions import Question, generate_questions, question_input
from src.summarization import lead_k, summarize, textrank
from src.verification import MatchRules, answer_match, verification_counts, verify


def test_txt_extraction_preserves_paragraphs_and_bullets():
    doc = extract("notes.txt", "• Alpha is useful.\r\n\r\nBeta is useful.".encode())
    assert [(u.text, u.reference) for u in sentences(doc)] == [
        ("Alpha is useful.", "Paragraph 1"), ("Beta is useful.", "Paragraph 2")]
    assert doc.seconds >= 0
    for name, data in [("bad.txt", b""), ("bad.txt", b"\x00"), ("bad.pdf", b"fake"), ("bad.zip", b"file")]:
        with pytest.raises(DocumentError):
            extract(name, data)


def test_pdf_reference_headers_and_missing_text():
    with pymupdf.open() as pdf:
        for i in range(1, 4):
            page = pdf.new_page()
            for y, line in [(32, "Course notes"), (72, f"Meaningful paragraph {i}."), (740, str(i))]:
                page.insert_text((40, y), line)
        pdf.new_page()
        doc = extract("notes.pdf", pdf.tobytes())
    assert [u.reference for u in doc.units] == ["Page 1", "Page 2", "Page 3"]
    assert doc.units[1].text == "Meaningful paragraph 2."
    assert any("Page 4" in warning for warning in doc.warnings)


def test_pptx_shapes_tables_and_empty_slides():
    file = io.BytesIO()
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "Flashcards support retrieval practice."
    table = slide.shapes.add_table(1, 2, Inches(1), Inches(2), Inches(4), Inches(1)).table
    table.cell(0, 0).text = "Learning"
    table.cell(0, 1).text = "Memory"
    deck.slides.add_slide(deck.slide_layouts[6])
    deck.save(file)
    doc = extract("notes.pptx", file.getvalue())
    assert doc.units[0].reference == "Slide 1"
    assert "Learning | Memory" in doc.text
    assert any("Slide 2" in warning for warning in doc.warnings)


def test_chunk_packing_retains_oversized_sentence_and_references():
    units = [SourceUnit("one two.", "Page 1"), SourceUnit("three.", "Page 2"),
             SourceUnit("superlongtoken and more words.", "Page 3")]
    chunks = chunk_sentences(units, lambda text: len(text) + len("prefix") + 2 <= 23)
    assert [c.references for c in chunks] == [("Page 1", "Page 2"), ("Page 3",), ("Page 3",)]
    assert "".join(c.text.replace(" ", "") for c in chunks) == "".join(u.text.replace(" ", "") for u in units)
    assert all(len(c.text) <= 15 for c in chunks)


def test_lead_and_textrank_use_the_expected_source_order():
    units = [SourceUnit("Unrelated introduction.", "A"),
             SourceUnit("Gradient descent minimizes loss.", "A"),
             SourceUnit("Gradient descent works with a learning rate.", "B"),
             SourceUnit("Gradient descent reduces training loss.", "B")]
    assert lead_k(units, 1) == [units[0], units[2]]
    assert textrank(units, 2) == [units[1], units[3]]
    assert textrank([SourceUnit("a", "A"), SourceUnit("the", "B")], 1)[0].reference == "A"


def test_answer_aware_input_preserves_exact_annotated_occurrence():
    context = "word " * 100 + "target" + " tail" * 100
    marked = question_input(context, 500, "target", lambda text: len(text) < 81)
    assert "<hl> target <hl>" in marked and len(marked) < 81
    with pytest.raises(ValueError):
        question_input(context, 20, "target", lambda text: True)


def test_normalization_verification_and_rejection():
    assert answer_match("The Gradient–Descent.", "gradient descent") == (True, 1.0)
    assert answer_match("gradient", "gradient descent") == (False, 2 / 3)
    source = SourceUnit("The gradient points uphill from the current parameters.", "Page 1")
    q = Question("Fill in the blank: The ____ points uphill from the current parameters.",
                 "gradient", source, source.text, "cloze")

    def independent_stub(**kwargs):
        assert kwargs["context"] == source.text and "gradient" not in kwargs["question"]
        return {"start": 4, "end": 12, "score": 0.7}

    passed = verify(q, independent_stub, MatchRules(mode="exact"))
    failed = verify(q, independent_stub, MatchRules(min_confidence=0.8))
    assert passed.status == "Verified" and passed.predicted == "gradient"
    assert failed.status == "Rejected"
    assert verification_counts([q], {q.identity: passed})["answerability_rate"] == 1
    assert verification_counts([q], {})["answerability_rate"] is None


def test_metrics_compute_real_reference_agreement():
    text = "Gradient descent reduces the loss function."
    assert overlap_scores(text, text) == {"rouge1": 1, "rouge2": 1, "rougeL": 1}
    assert bleu4([text], [text]) == pytest.approx(100)
    assert concept_scores(["Gradient", "Loss"], ["gradient", "update"]) == {
        "precision": 0.5, "recall": 0.5, "f1": 0.5}
    rows = [{"task": "question", "dataset": "fixture", "model": "cloze",
             "output": text, "reference": text, "verification_status": "Verified"}]
    assert aggregate_outputs(rows)[0]["answerability_rate"] == 1


def test_small_academic_workflow_without_model_weights():
    sample = Path(__file__).resolve().parents[1] / "fixtures" / "study_sample.txt"
    doc = extract(sample.name, sample.read_bytes())
    for model in ["lead", "textrank"]:
        summary = summarize(doc, model, 1)
        assert summary.summary_words < summary.original_words
        assert all(part.text in doc.text for part in summary.parts)
    concepts = extract_concepts(doc, limit=20)
    assert concepts and all(c.sources and c.text.casefold() in c.sources[0].text.casefold() for c in concepts)
    questions = generate_questions(doc, concepts, "cloze", 5)
    assert len(questions) == 5
    assert all("____" in q.text and q.source.text in q.passage for q in questions)
    assert verification_counts(questions, {})["pending"] == 5
