"""Reference-based metrics, result aggregation, and human rating validation."""

import csv
import io
from collections import defaultdict
from functools import lru_cache
from statistics import mean

import numpy as np
from rouge_score import rouge_scorer

RUBRICS = {
    "summary": ("faithfulness", "coverage", "readability"),
}
METRICS = {
    "summary": ("rouge1", "rouge2", "rougeL", "rouge1_p", "rouge1_r", "bertscore_f1", "seconds", "cpu_rss_delta_mib",
                "cuda_peak_mib"),
}
RATING_SCALE = "1 = unacceptable · 2 = major problems · 3 = adequate · 4 = good · 5 = excellent"


@lru_cache(maxsize=1)
def rouge():
    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def overlap_scores(prediction: str, reference: str) -> dict[str, float]:
    scores = rouge().score(reference, prediction)
    return {**{key: score.fmeasure for key, score in scores.items()},
            "rouge1_p": scores["rouge1"].precision, "rouge1_r": scores["rouge1"].recall}


def contextual_scores(predictions: list[str], references: list[str], path) -> list[float]:
    from bert_score import BERTScorer

    scorer = BERTScorer(model_type=str(path), num_layers=5, device="cpu", lang="en",
                        rescale_with_baseline=False)
    scores = []
    for start in range(0, len(predictions), 128):
        _, _, f1 = scorer.score(predictions[start:start + 128], references[start:start + 128],
                                batch_size=8)
        scores.extend(f1.tolist())
    return scores


def aggregate_outputs(rows: list[dict]) -> list[dict]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["task"], row["dataset"], row["model"], row.get("device", ""))].append(row)
    output = []
    for (task, dataset, model, device), group in sorted(grouped.items()):
        metrics = {"task": task, "dataset": dataset, "model": model, "device": device, "examples": len(group)}
        for field in METRICS[task]:
            if observed := [row[field] for row in group if row.get(field) is not None]:
                metrics[field] = mean(observed)
        output.append(metrics)
    return output


def paired_bootstrap(a: dict, b: dict, resamples: int = 10_000, seed: int = 42):
    """Mean of a - b over shared ids, with a 95% percentile interval: (mean, low, high, n)."""
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise ValueError("The two runs share no item ids.")
    diffs = np.array([a[i] - b[i] for i in ids])
    means = diffs[np.random.default_rng(seed).integers(0, len(diffs), (resamples, len(diffs)))].mean(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diffs.mean()), float(low), float(high), len(ids)


def csv_content(rows: list[dict], fields=None) -> str:
    fields = fields or list(dict.fromkeys(key for item in rows for key in item))
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({
            key: "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@"))
            else value for key, value in row.items()
        })
    return output.getvalue()


def read_ratings(text: str, manifest: dict) -> list[dict]:
    records = []
    seen = set()
    for line, row in enumerate(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))), 2):
        identifier = (row.get("rating_id") or "").strip()
        item = manifest.get(identifier)
        if item is None:
            raise ValueError(f"Row {line} has an unknown rating ID.")
        reviewer = (row.get("reviewer_code") or "").strip()
        if not reviewer or (identifier, reviewer) in seen:
            raise ValueError(f"Row {line} needs an anonymous reviewer code and a unique item/reviewer pair.")
        seen.add((identifier, reviewer))
        ratings = {}
        for criterion in RUBRICS[item["task"]]:
            try:
                score = int(row.get(criterion, ""))
            except (TypeError, ValueError):
                raise ValueError(f"Row {line} needs an integer rating for {criterion}.") from None
            if not 1 <= score <= 5:
                raise ValueError(f"Row {line} has a {criterion} rating outside 1 to 5.")
            ratings[criterion] = score
        records.append({**item, **ratings, "rating_id": identifier})
    return records


def aggregate_ratings(records: list[dict]) -> list[dict]:
    by_item = defaultdict(list)
    for record in records:
        by_item[record["rating_id"]].append(record)
    items = [
        {**group[0], **{key: mean(row[key] for row in group) for key in RUBRICS[group[0]["task"]]},
         "review_count": len(group)}
        for group in by_item.values()
    ]
    grouped = defaultdict(list)
    for item in items:
        grouped[(item["task"], item["model"])].append(item)
    return [
        {"task": task, "model": model,
         "rated_items": len(group), "ratings": sum(item["review_count"] for item in group),
         **{key: mean(item[key] for item in group) for key in RUBRICS[task]}}
        for (task, model), group in sorted(grouped.items())
    ]
