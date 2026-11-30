"""Independent extractive QA and transparent answer comparison rules."""

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from src.concepts import phrase_pattern
from src.questions import Question

QA_INPUT_LIMIT = 384
QA_QUERY_LIMIT = 96


def normalize(text: str, remove_articles: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    if remove_articles:
        text = re.sub(r"\b(?:a|an|the)\b", " ", text)
    return " ".join(text.split())


def answer_match(predicted: str, expected: str, remove_articles: bool = True) -> tuple[bool, float]:
    first = normalize(predicted, remove_articles)
    second = normalize(expected, remove_articles)
    if not first or not second:
        return False, 0.0
    common = sum((Counter(first.split()) & Counter(second.split())).values())
    return first == second, 2 * common / (len(first.split()) + len(second.split()))


@dataclass(frozen=True)
class MatchRules:
    mode: str = "exact_or_f1"
    min_f1: float = 0.8
    min_confidence: float = 0.0
    remove_articles: bool = True

    def __post_init__(self):
        if (self.mode not in {"exact", "exact_or_f1"} or not 0 <= self.min_f1 <= 1
                or not 0 <= self.min_confidence <= 1):
            raise ValueError("Use a supported match rule and thresholds from 0 to 1.")

    def accepts(self, exact: bool, f1: float) -> bool:
        return exact or (self.mode == "exact_or_f1" and f1 > 0 and f1 >= self.min_f1)


@dataclass(frozen=True)
class Verification:
    question_id: str
    status: str
    predicted: str
    exact: bool
    f1: float
    confidence: float | None
    reason: str


def verify(question: Question, qa, rules: MatchRules) -> Verification:
    if not question.text.strip():
        return Verification(question.identity, "Rejected", "", False, 0, None,
                            "The generator returned an empty question.")
    if not phrase_pattern(question.expected).search(question.passage):
        return Verification(question.identity, "Rejected", "", False, 0, None,
                            "The intended answer is missing from the original passage.")
    if phrase_pattern(question.expected).search(question.text):
        return Verification(question.identity, "Rejected", "", False, 0, None,
                            "The question exposes its intended answer.")
    query = question.text
    if question.method == "cloze":
        incomplete = query.removeprefix("Fill in the blank: ")
        query = f'Which word or phrase completes this statement: "{incomplete}"?'
    tokenizer = getattr(qa, "tokenizer", None)
    if tokenizer is not None and len(tokenizer.encode(query, add_special_tokens=False,
                                                       verbose=False)) > QA_QUERY_LIMIT:
        return Verification(question.identity, "Rejected", "", False, 0, None,
                            f"The question exceeds the verifier's {QA_QUERY_LIMIT}-token query budget.")
    result = qa(question=query, context=question.passage, max_seq_len=QA_INPUT_LIMIT, doc_stride=96,
                max_answer_len=30, handle_impossible_answer=True)
    start, end = int(result["start"]), int(result["end"])
    predicted = question.passage[start:end] if 0 <= start < end <= len(question.passage) else ""
    confidence = float(result["score"])
    exact, f1 = answer_match(predicted, question.expected, rules.remove_articles)
    if not predicted:
        reason = "The verifier returned no extractive span."
    elif confidence < rules.min_confidence:
        reason = "The extractive model score is below the configured threshold."
    elif not rules.accepts(exact, f1):
        reason = "The extracted span failed the answer-match rule."
    else:
        return Verification(question.identity, "Verified", predicted, exact, f1, confidence,
                            "The extractive span passed the configured answer-match rule.")
    return Verification(question.identity, "Rejected", predicted, exact, f1, confidence, reason)


def verification_counts(questions: list[Question], results: dict[str, Verification]) -> dict:
    statuses = [results[q.identity].status for q in questions if q.identity in results]
    verified, rejected = statuses.count("Verified"), statuses.count("Rejected")
    checked = verified + rejected
    return {"generated": len(questions), "verified": verified, "rejected": rejected,
            "pending": len(questions) - checked, "answerability_rate": verified / checked if checked else None}
