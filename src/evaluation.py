"""Reference-based metrics, result aggregation, and human rating validation."""

import csv
import io
import re
import unicodedata
from collections import defaultdict
from functools import lru_cache
from statistics import mean

from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU


def normalize(text: str, remove_articles: bool = True) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    if remove_articles:
        text = re.sub(r"\b(?:a|an|the)\b", " ", text)
    return " ".join(text.split())

RUBRICS = {
    "summary": ("faithfulness", "coverage", "readability"),
    "question": ("fluency", "answerability", "usefulness"),
}
METRICS = {
    "summary": ("rouge1", "rouge2", "rougeL", "bertscore_f1", "seconds", "cpu_rss_mib",
                "cuda_peak_mib"),
    "concept": ("precision", "recall", "f1", "seconds", "cpu_rss_mib"),
    "question": ("rougeL", "bertscore_f1", "seconds", "cpu_rss_mib", "cuda_peak_mib"),
}
RATING_SCALE = "1 = unacceptable · 2 = major problems · 3 = adequate · 4 = good · 5 = excellent"


@lru_cache(maxsize=1)
def rouge():
    return rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def overlap_scores(prediction: str, reference: str) -> dict[str, float]:
    return {key: score.fmeasure for key, score in rouge().score(reference, prediction).items()}


def concept_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    proposed = {n for text in predictions if (n := normalize(text, remove_articles=False))}
    expected = {n for text in references if (n := normalize(text, remove_articles=False))}
    shared = len(proposed & expected)
    precision = shared / len(proposed) if proposed else 0.0
    recall = shared / len(expected) if expected else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if shared else 0.0}


def bleu4(predictions: list[str], references: list[str]) -> float:
    return BLEU(tokenize="13a", smooth_method="exp", effective_order=False).corpus_score(
        predictions, [references]).score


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
        grouped[(row["task"], row["dataset"], row["model"])].append(row)
    output = []
    for (task, dataset, model), group in sorted(grouped.items()):
        metrics = {"task": task, "dataset": dataset, "model": model, "examples": len(group)}
        for field in METRICS[task]:
            if observed := [row[field] for row in group if row.get(field) is not None]:
                metrics[field] = mean(observed)
        if task == "question":
            metrics["bleu4"] = bleu4([row["output"] for row in group],
                                     [row["reference"] for row in group])
            checked = [row for row in group if row.get("verification_status") in {"Verified", "Rejected"}]
            if checked:
                verified = sum(row["verification_status"] == "Verified" for row in checked)
                metrics.update(verified=verified, rejected=len(checked) - verified,
                               answerability_rate=verified / len(checked))
        output.append(metrics)
    return output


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
                raise ValueError(f"Row {line} has a {criterion} rating outside 1–5.")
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
        grouped[(item["task"], item["model"], item.get("verification_status") or "")].append(item)
        if item["task"] == "question":
            grouped[(item["task"], "All question methods", item.get("verification_status") or "")].append(item)
    return [
        {"task": task, "model": model, "verification_status": status,
         "rated_items": len(group), "ratings": sum(item["review_count"] for item in group),
         **{key: mean(item[key] for item in group) for key in RUBRICS[task]},
         **({"usefulness_at_least_4": sum(item["usefulness"] >= 4 for item in group) / len(group)}
            if task == "question" else {})}
        for (task, model, status), group in sorted(grouped.items())
    ]
