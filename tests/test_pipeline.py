import io
from pathlib import Path

import pymupdf
import pytest
from pptx import Presentation
from pptx.util import Inches

from src.evaluation import aggregate_outputs, overlap_scores, paired_bootstrap
from src.models import Generator, tidy
from src.preprocessing import Document, DocumentError, SourceUnit, chunk_sentences, extract, sentences
from src.summarization import lead_k, summarize, textrank, within_budget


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


def test_pdf_table_rows_read_in_order_and_headings_stand_alone():
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((40, 60), "1. Project topic and problem")
        page.insert_text((40, 80), "Bangka Belitung is a tin province.")
        for row, cells in enumerate([("Region", "Loss"), ("Bangka", "12 ha"), ("Belitung", "7 ha")]):
            for col, cell in enumerate(cells):
                rect = pymupdf.Rect(40 + 150 * col, 120 + 25 * row, 190 + 150 * col, 145 + 25 * row)
                page.draw_rect(rect, color=(0, 0, 0), width=1)
                page.insert_text((rect.x0 + 5, rect.y0 + 17), cell)
        page.insert_text((40, 240), "The table ends here.")
        doc = extract("update.pdf", pdf.tobytes())
    paragraphs = doc.text.split("\n\n")
    assert paragraphs == ["1. Project topic and problem", "Bangka Belitung is a tin province.",
                          "Region | Loss", "Bangka | 12 ha", "Belitung | 7 ha", "The table ends here."]


def test_headings_split_but_wrapped_lines_stay_together():
    doc = extract("notes.txt", ("Intro ends here.\nMethods\nWe trained a model on\npapers and on books.\n"
                                "Short line Without stop\nends the paragraph.").encode())
    assert doc.text.split("\n\n") == ["Intro ends here.", "Methods",
                                      "We trained a model on papers and on books. Short line Without stop ends the paragraph."]


def test_reference_list_is_dropped_only_in_the_second_half():
    body = "\n\n".join(f"Finding {i} is described in detail here." for i in range(10))
    doc = extract("paper.txt", f"References\n\n{body}\n\n7. REFERENCES\n\nSmith 2020.\n\nJones 2021.".encode())
    assert doc.text.startswith("References") and "Finding 9" in doc.text and "Smith" not in doc.text
    assert any("reference list" in warning for warning in doc.warnings)


def test_generated_text_drops_math_and_half_sentences():
    assert tidy("The gap is [math] wide. It grows with e.g. 3.5 K and in") == "The gap is wide."
    assert tidy("No full stop here") == "No full stop here"
    assert tidy('He said "done." Then') == 'He said "done."'


def test_generate_uses_the_same_length_rules_for_every_model():
    seen = {}

    class Model:
        generation_config = object()

        def generate(self, **kwargs):
            seen.update(kwargs)
            return [[0]]

    class Tokenizer:
        def __call__(self, text, **kwargs):
            return type("Inputs", (dict,), {"input_ids": type("Ids", (), {"shape": [1, 3]})(),
                                            "to": lambda self, device: self})()

        decode = staticmethod(lambda ids, skip_special_tokens: "A summary.")

    generator = Generator.__new__(Generator)
    generator.model, generator.tokenizer, generator.prefix = Model(), Tokenizer(), ""
    generator.device, generator.limit, generator.max_new = "cpu", 10, 5
    assert generator.generate("Some text.") == "A summary."
    assert seen["min_length"] == 0 and seen["length_penalty"] == 1.0


def test_pptx_shapes_tables_and_empty_slides():
    file = io.BytesIO()
    deck = Presentation()
    slide = deck.slides.add_slide(deck.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "Summaries support retrieval practice."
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


def test_word_budget_stops_before_passing_and_keeps_source_order():
    units = [SourceUnit("Alpha beta gamma.", "A"), SourceUnit("Delta epsilon.", "A"),
             SourceUnit("Zeta eta theta iota kappa.", "A")]
    assert within_budget(units, range(3), 5) == units[:2]
    assert within_budget(units, [2, 0, 1], 5) == [units[2]]
    assert within_budget(units, [2, 1, 0], 7) == [units[1], units[2]]
    doc = Document("doc", (SourceUnit(" ".join(u.text for u in units), "Article"),))
    for model in ["lead", "textrank"]:
        assert summarize(doc, model, budget_words=6).summary_words <= 6


def test_merge_runs_in_rounds_until_one_summary_is_left():
    class Engine:  # fits 12 words; every summary is the first 4 words of its input
        fits = staticmethod(lambda text: len(text.split()) <= 12)
        generate = staticmethod(lambda text, truncate=False: " ".join(text.split()[:4]))

    units = [SourceUnit(f"Sentence {i} has exactly six words.", f"Page {i}") for i in range(12)]
    doc = Document("doc", tuple(units))
    one_pass = summarize(doc, "t5", engine=Engine())
    assert len(one_pass.parts) == 6 and not one_pass.merged
    result = summarize(doc, "t5", engine=Engine(), second_stage=True)
    assert len(result.parts) == 1 and result.merged
    assert result.parts[0].references == tuple(u.reference for u in units)


def test_metrics_compute_real_reference_agreement():
    text = "Gradient descent reduces the loss function."
    assert overlap_scores(text, text) == {"rouge1": 1, "rouge2": 1, "rougeL": 1, "rouge1_p": 1, "rouge1_r": 1}
    rows = [{"task": "summary", "dataset": "fixture", "model": "lead", "device": "cpu", "rouge1": 1.0, "seconds": 0.5},
            {"task": "summary", "dataset": "fixture", "model": "lead", "device": "cpu", "rouge1": 0.5, "seconds": 1.5},
            {"task": "summary", "dataset": "fixture", "model": "lead", "device": "cuda", "seconds": 0.1}]
    assert aggregate_outputs(rows) == [
        {"task": "summary", "dataset": "fixture", "model": "lead", "device": "cpu", "examples": 2,
         "rouge1": 0.75, "seconds": 1.0},
        {"task": "summary", "dataset": "fixture", "model": "lead", "device": "cuda", "examples": 1, "seconds": 0.1}]


def test_small_academic_workflow_without_model_weights():
    sample = Path(__file__).resolve().parents[1] / "fixtures" / "study_sample.txt"
    doc = extract(sample.name, sample.read_bytes())
    for model in ["lead", "textrank"]:
        summary = summarize(doc, model, 1)
        assert summary.summary_words < summary.original_words
        assert all(part.text in doc.text for part in summary.parts)


def test_paired_bootstrap_pairs_by_id():
    a = {"x": 0.2, "y": 0.5, "z": 0.9}
    assert paired_bootstrap(a, a) == (0.0, 0.0, 0.0, 3)
    diff, low, high, n = paired_bootstrap({**{k: v + 0.1 for k, v in a.items()}, "only_a": 1.0}, a)
    assert n == 3 and all(abs(value - 0.1) < 1e-9 for value in (diff, low, high))
    with pytest.raises(ValueError):
        paired_bootstrap({"x": 1.0}, {"y": 1.0})
