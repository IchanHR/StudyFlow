"""Ground question generation in explicit spans of the extracted original material."""

import hashlib
from dataclasses import dataclass

from src.concepts import Concept, phrase_pattern
from src.preprocessing import Document, SourceUnit, word_count

QUESTION_METHODS = {"cloze": "Rule-based cloze", "questions": "T5-base · answer-aware"}


@dataclass(frozen=True)
class Question:
    text: str
    expected: str
    source: SourceUnit
    passage: str
    method: str

    @property
    def identity(self):
        return hashlib.sha256(repr(self).encode()).hexdigest()[:20]


def question_input(context: str, answer_start: int, answer: str, fits) -> str:
    """Build the same answer-centered, budgeted input for training and inference."""
    end = answer_start + len(answer)
    if not answer or answer_start < 0 or context[answer_start:end] != answer:
        raise ValueError("The annotated answer must be a literal span in its context.")

    def render(radius):
        left = context[max(0, answer_start - radius):answer_start]
        right = context[end:end + radius]
        return f"generate question: {left}<hl> {answer} <hl>{right}"

    hi = max(answer_start, len(context) - end)
    if fits(render(hi)):
        return render(hi)
    if not fits(render(0)):
        raise ValueError("The target answer alone exceeds the question model's token budget.")
    lo = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if fits(render(mid)):
            lo = mid
        else:
            hi = mid
    return render(lo)


def cloze_text(sentence: str, answer: str) -> str:
    return "Fill in the blank: " + phrase_pattern(answer).sub("____", sentence)


def make_question(method: str, source: SourceUnit, context: str, answer: str,
                  engine=None, answer_start: int | None = None) -> Question:
    if method == "cloze":
        text = cloze_text(source.text, answer)
    elif method == "questions" and engine is not None:
        if answer_start is None:
            match = phrase_pattern(answer).search(context)
            if not match:
                raise ValueError("The target answer is missing from the original passage.")
            answer, answer_start = match.group(), match.start()
        text = engine.generate(question_input(context, answer_start, answer, engine.fits))
    else:
        raise ValueError("The answer-aware T5 method requires its question-generation checkpoint.")
    return Question(text, answer, source, context, method)


def generate_questions(document: Document, concepts: list[Concept], method: str,
                       limit: int = 10, engine=None, progress=None) -> list[Question]:
    by_reference = {unit.reference: unit.text for unit in document.units}
    generated = {}
    for position, concept in enumerate(concepts, 1):
        if progress:
            progress(position - 1, len(concepts), f"Generating questions · concept {position}")
        for source in concept.sources:
            match = phrase_pattern(concept.text).search(source.text)
            if not match or word_count(source.text) < max(5, word_count(concept.text) + 3):
                continue
            reference_text = by_reference[source.reference]
            start = reference_text.find(source.text)
            if start < 0:
                raise ValueError("The selected sentence could not be located in the original passage.")
            left = max(0, start - 650)
            right = min(len(reference_text), start + len(source.text) + 650)
            passage = reference_text[left:right]
            question = make_question(method, source, passage, match.group(), engine,
                                     start + match.start() - left)
            if question.text:
                generated.setdefault(question.identity, question)
                break
        if len(generated) >= limit:
            break
    if progress:
        progress(1, 1, "Question generation complete")
    return list(generated.values())
