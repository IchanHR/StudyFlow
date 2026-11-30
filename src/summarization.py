"""Extractive algorithms and document-level summary orchestration."""

import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocessing import Chunk, Document, SourceUnit, chunk_sentences, sentences, word_count

Progress = Callable[[int, int, str], None]
MODELS = {
    "lead": "Lead-k",
    "textrank": "TextRank",
    "bart": "BART-base · academic",
    "t5": "T5-base · academic",
    "zero": "Zero-shot instruction model",
}


@dataclass(frozen=True)
class Summary:
    model: str
    parts: tuple[Chunk, ...]
    original_words: int
    seconds: float
    extractive: bool
    merged: bool = False

    @property
    def text(self):
        return "\n\n".join(part.text for part in self.parts)

    @property
    def summary_words(self):
        return word_count(self.text)

    @property
    def compression(self):
        return self.original_words / self.summary_words if self.summary_words else None


def lead_k(units: list[SourceUnit], k: int) -> list[SourceUnit]:
    counts = {}
    output = []
    for unit in units:
        count = counts.get(unit.reference, 0)
        if count < k:
            output.append(unit)
            counts[unit.reference] = count + 1
    return output


def textrank(units: list[SourceUnit], k: int, neighbors: int = 12,
             progress: Progress | None = None) -> list[SourceUnit]:
    n = len(units)
    if k <= 0:
        return []
    if n <= k:
        return units
    try:
        vectors = TfidfVectorizer(stop_words="english").fit_transform([u.text for u in units])
    except ValueError:
        return units[:k]  # An edgeless graph ties in source order.
    indices, weights, offsets = [], [], [0]
    # TF-IDF rows are L2-normalized, so their dot products are cosine similarities.
    for start in range(0, n, 128):
        if progress:
            progress(start, n, f"Comparing sentence similarities · {start:,} of {n:,}")
        block = (vectors[start:start + 128] @ vectors.T).tocsr()
        for row in range(block.shape[0]):
            begin, end = block.indptr[row:row + 2]
            cols, values = block.indices[begin:end], block.data[begin:end]
            keep = (cols != start + row) & (values > 0)
            cols, values = cols[keep], values[keep]
            order = np.lexsort((cols, -values))[:neighbors]
            indices.extend(cols[order])
            weights.extend(values[order])
            offsets.append(len(indices))
    graph = csr_matrix((weights, indices, offsets), shape=(n, n))
    graph = graph.maximum(graph.T)
    totals = np.asarray(graph.sum(axis=1)).ravel()
    dangling = totals == 0
    matrix = diags(np.divide(1, totals, out=np.zeros(n), where=~dangling)) @ graph
    rank = np.full(n, 1 / n)
    for _ in range(100):
        next_rank = 0.85 * (matrix.T @ rank + rank[dangling].sum() / n) + 0.15 / n
        if np.abs(next_rank - rank).sum() < 1e-9:
            rank = next_rank
            break
        rank = next_rank
    best = sorted(sorted(range(n), key=lambda i: (-rank[i], i))[:k])
    return [units[i] for i in best]


def summarize(document: Document, model: str, k: int = 3, engine=None,
              second_stage: bool = False, progress: Progress | None = None) -> Summary:
    if model not in MODELS or k < 1:
        raise ValueError("Select a known model and a positive sentence count.")
    started = time.perf_counter()
    if progress:
        progress(0, 1, "Segmenting the document")
    units = sentences(document)
    extractive = model in {"lead", "textrank"}
    merged = False
    if extractive:
        selected = lead_k(units, k) if model == "lead" else textrank(units, k, progress=progress)
        parts = [Chunk(u.text, (u.reference,)) for u in selected]
    else:
        if engine is None:
            raise ValueError(f"{MODELS[model]} requires its own local checkpoint.")
        chunks = chunk_sentences(units, engine.fits)
        parts = []
        for index, chunk in enumerate(chunks, 1):
            if progress:
                progress(index - 1, len(chunks), f"Summarizing chunk {index} of {len(chunks)}")
            parts.append(Chunk(engine.generate(chunk.text), chunk.references))
        if second_stage and len(parts) > 1:
            combined = " ".join(part.text for part in parts)
            if engine.fits(combined):
                if progress:
                    progress(len(chunks), len(chunks), "Summarizing the merged draft")
                refs = tuple(dict.fromkeys(ref for part in parts for ref in part.references))
                parts = [Chunk(engine.generate(combined), refs)]
                merged = True
    if progress:
        progress(1, 1, "Summary ready")
    return Summary(model, tuple(parts), word_count(document.text), time.perf_counter() - started,
                   extractive, merged)
