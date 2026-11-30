"""Candidate extraction, ranking, and source mapping."""

import re
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import spacy
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.preprocessing import Document, SourceUnit, sentence_pipeline, sentences

METHODS = {
    "lexical": "TF-IDF keyphrases",
    "entities": "spaCy named entities",
    "nouns": "TF-IDF noun phrases",
    "keybert": "KeyBERT",
}
ENTITY_TYPES = {"PERSON", "ORG", "GPE", "LOC", "FAC", "NORP", "PRODUCT", "EVENT",
                "WORK_OF_ART", "LAW", "LANGUAGE"}


@dataclass(frozen=True)
class Concept:
    text: str
    score: float
    method: str
    sources: tuple[SourceUnit, ...]


@lru_cache(maxsize=1)
def linguistic_pipeline():
    try:
        return spacy.load("en_core_web_sm")
    except OSError as exc:
        raise RuntimeError("Install the spaCy English pipeline with python -m spacy download en_core_web_sm.") from exc


def phrase_pattern(phrase: str):
    return re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, phrase.split())) + r"(?!\w)", re.I)


def _valid(text: str) -> bool:
    tokens = [token for token in sentence_pipeline().make_doc(text) if token.is_alpha]
    return 1 <= len(tokens) <= 8 and any(not token.is_stop and len(token.text) >= 2 for token in tokens)


def _rank_tfidf(candidates: list[list[str]]) -> dict[str, float]:
    if not any(candidates):
        return {}
    vectorizer = TfidfVectorizer(analyzer=lambda phrases: phrases, sublinear_tf=True)
    matrix = vectorizer.fit_transform(candidates)
    # Summing sentence-level weights rewards recurrence while retaining IDF.
    scores = np.asarray(matrix.sum(axis=0)).ravel()
    return dict(zip(vectorizer.get_feature_names_out(), scores))


def extract_concepts(document: Document, method: str = "lexical", limit: int = 10,
                     keybert=None) -> list[Concept]:
    if method not in METHODS or limit < 1:
        raise ValueError("Select a known concept method and a positive concept count.")
    units = sentences(document)
    forms = {}
    locations = defaultdict(list)
    candidates = []
    if method in {"entities", "nouns"}:
        nlp = linguistic_pipeline()
        parsed = nlp.pipe((u.text for u in units), batch_size=32)
        for doc in parsed:
            spans = ([ent for ent in doc.ents if ent.label_ in ENTITY_TYPES] if method == "entities"
                     else list(doc.noun_chunks))
            row = []
            for span in spans:
                tokens = list(span)
                while len(tokens) > 1 and (tokens[0].is_stop or tokens[0].is_punct):
                    tokens.pop(0)
                if not tokens:
                    continue
                text = doc[tokens[0].i:tokens[-1].i + 1].text.strip()
                if _valid(text):
                    key = text.casefold()
                    forms.setdefault(key, text)
                    row.append(key)
            candidates.append(row)
    elif method == "lexical":
        for unit in units:
            tokens = list(sentence_pipeline().make_doc(unit.text))
            row = []
            for i, token in enumerate(tokens):
                if token.is_alpha and not token.is_stop and len(token.text) >= 3:
                    forms.setdefault(token.lower_, token.text)
                    row.append(token.lower_)
                    if i + 1 < len(tokens) and tokens[i + 1].is_alpha and not tokens[i + 1].is_stop:
                        phrase = unit.text[token.idx:tokens[i + 1].idx + len(tokens[i + 1])]
                        forms.setdefault(phrase.casefold(), phrase)
                        row.append(phrase.casefold())
            candidates.append(row)
    if method == "entities":
        scores = defaultdict(float)
        for row in candidates:
            for key in row:
                scores[key] += 1
    elif method == "keybert":
        if keybert is None:
            raise ValueError("KeyBERT requires its local sentence-embedding model.")
        scores = {}
        # Short windows keep the document embedding within the encoder's token limit.
        tokenizer = keybert.model.embedding_model.tokenizer
        from src.preprocessing import chunk_sentences

        budget = keybert.model.embedding_model.max_seq_length
        chunks = chunk_sentences(units, lambda text: len(tokenizer.encode(text, verbose=False)) <= budget)
        for start in range(0, len(chunks), 8):
            batch = [chunk.text for chunk in chunks[start:start + 8]]
            # Share candidate embeddings across windows and bound the vocabulary on CPU.
            vectorizer = CountVectorizer(ngram_range=(1, 3), stop_words="english", max_features=192)
            ranked = keybert.extract_keywords(batch, vectorizer=vectorizer, top_n=max(limit * 2, 10))
            if len(batch) == 1:
                ranked = [ranked]
            for window in ranked:
                for text, score in window:
                    if _valid(text):
                        key = text.casefold()
                        scores[key] = max(scores.get(key, -1), score)
                        forms.setdefault(key, text)
        for key in scores:
            pattern = phrase_pattern(forms[key])
            for unit in units:
                if match := pattern.search(unit.text):
                    locations[key].append(unit)
                    forms[key] = match.group()
    else:
        scores = _rank_tfidf(candidates)
    for unit, row in zip(units, candidates):
        for key in dict.fromkeys(row):
            locations[key].append(unit)
    keys = sorted(scores, key=lambda key: (-scores[key], key))
    return [Concept(forms[key], float(scores[key]), method, tuple(dict.fromkeys(locations[key])))
            for key in keys if locations[key]][:limit]
