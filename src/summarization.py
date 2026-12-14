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
    "distilbart": "DistilBART · academic",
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


def within_budget(units: list[SourceUnit], order, budget_words: int) -> list[SourceUnit]:
    """Take units in priority order until the next would pass the budget (at least one), in source order."""
    chosen, total = [], 0
    for i in order:
        words = word_count(units[i].text)
        if chosen and total + words > budget_words:
            break
        chosen.append(i)
        total += words
    return [units[i] for i in sorted(chosen)]


def textrank(units: list[SourceUnit], k: int, neighbors: int = 12,
             progress: Progress | None = None) -> list[SourceUnit]:
    if k <= 0:
        return []
    if len(units) <= k:
        return units
    return [units[i] for i in sorted(textrank_order(units, neighbors, progress)[:k])]


def textrank_order(units: list[SourceUnit], neighbors: int = 12,
                   progress: Progress | None = None) -> list[int]:
    """Sentence indices from highest to lowest TextRank score."""
    n = len(units)
    try:
        vectors = TfidfVectorizer(stop_words="english").fit_transform([u.text for u in units])
    except ValueError:
        return list(range(n))  # An edgeless graph ties in source order.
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
    return sorted(range(n), key=lambda i: (-rank[i], i))


def summarize(document: Document, model: str, k: int = 3, engine=None,
              second_stage: bool = False, progress: Progress | None = None,
              budget_words: int | None = None, truncate: bool = False) -> Summary:
    """budget_words replaces k for Lead-k and TextRank; truncate sends one input cut to the model's budget."""
    if model not in MODELS or k < 1:
        raise ValueError("Select a known model and a positive sentence count.")
    started = time.perf_counter()
    if progress:
        progress(0, 1, "Segmenting the document")
    units = sentences(document)
    extractive = model in {"lead", "textrank"}
    merged = False
    if extractive and budget_words:
        order = range(len(units)) if model == "lead" else textrank_order(units, progress=progress)
        parts = [Chunk(u.text, (u.reference,)) for u in within_budget(units, order, budget_words)]
    elif extractive:
        selected = lead_k(units, k) if model == "lead" else textrank(units, k, progress=progress)
        parts = [Chunk(u.text, (u.reference,)) for u in selected]
    else:
        if engine is None:
            raise ValueError(f"{MODELS[model]} requires its own local checkpoint.")
        chunks = ([Chunk(document.text, tuple(u.reference for u in document.units))] if truncate
                  else chunk_sentences(units, engine.fits))
        parts = []
        for index, chunk in enumerate(chunks, 1):
            if progress:
                progress(index - 1, len(chunks), f"Summarizing chunk {index} of {len(chunks)}")
            parts.append(Chunk(engine.generate(chunk.text, truncate), chunk.references))
        # Merge in rounds: pack the summaries into inputs that fit, summarize each, repeat until one is left.
        rounds = 0
        while second_stage and len(parts) > 1:
            groups = [[]]
            for part in parts:
                if groups[-1] and not engine.fits(" ".join(p.text for p in [*groups[-1], part])):
                    groups.append([])
                groups[-1].append(part)
            if len(groups) == len(parts):
                break  # no two summaries fit together, so another round cannot shrink anything
            rounds += 1
            if progress:
                progress(len(chunks), len(chunks), f"Merging the summaries, round {rounds}")
            parts = [group[0] if len(group) == 1 else Chunk(
                engine.generate(" ".join(p.text for p in group)),
                tuple(dict.fromkeys(ref for p in group for ref in p.references))) for group in groups]
            merged = True
    if progress:
        progress(1, 1, "Summary ready")
    return Summary(model, tuple(parts), document.words, time.perf_counter() - started,
                   extractive, merged)
