"""Measure local models on held-out datasets and write inspectable results."""

import argparse
import gc
import hashlib
import importlib.metadata
import logging
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from src.concepts import METHODS, extract_concepts
from src.evaluation import aggregate_outputs, concept_scores, contextual_scores, csv_content, overlap_scores
from src.models import checkpoint_metadata, configured_path, device_name, load_generator, load_keybert, load_qa, model_path, model_status
from src.preprocessing import Document, SourceUnit, sentence_pipeline
from src.questions import QUESTION_METHODS, make_question
from src.records import digest, read_jsonl, write_json, write_text
from src.summarization import MODELS, summarize
from src.verification import MatchRules, verify

LOG = logging.getLogger(__name__)
KINDS = {"arxiv": {"summary"}, "openstax": {"summary", "concept"},
         "squad": {"concept", "question"}, "team": {"summary", "concept"}}


def measure(function, device="cpu", warmup=False):
    if warmup:
        function()
    if device == "cuda":
        import torch

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = function()
    if device == "cuda":
        torch.cuda.synchronize()
    outcome = {"seconds": time.perf_counter() - started, "device": device,
               "cpu_rss_mib": psutil.Process().memory_info().rss / (1024 ** 2)}
    if device == "cuda":
        outcome["cuda_peak_mib"] = torch.cuda.max_memory_allocated() / (1024 ** 2)
    return result, outcome


def checked_manifest(key, test_items):
    path = model_path(key)
    metadata = checkpoint_metadata(path)
    split_ids = metadata.get("article_ids", {})
    if not all(split_ids.get(split) for split in ("train", "validation")):
        raise ValueError(f"{key} has no complete training article provenance.")
    training = set(split_ids["train"]) | set(split_ids["validation"])
    overlap = training & test_items
    if overlap:
        raise ValueError(f"{key} overlaps with {len(overlap)} held-out articles.")
    return metadata


def as_document(row):
    if row.get("units"):
        return Document(row["id"], tuple(SourceUnit(**unit) for unit in row["units"]))
    reference = row.get("section") or row.get("title") or "Article"
    return Document(row["id"], (SourceUnit(row["source"], reference),))


def qa_source(row):
    context = row["context"]
    start, end = row["answer_start"], row["answer_start"] + len(row["answer"])
    spans = [s for s in sentence_pipeline()(context).sents if s.start_char < end and s.end_char > start]
    return SourceUnit(context[spans[0].start_char:spans[-1].end_char] if spans else context,
                      f"SQuAD · {row['title']}")


def squad_concept_documents(rows):
    passages = {}
    for row in rows:
        passage = passages.setdefault((row["title"], row["context"]),
                                      {"answers": [], "attribution": row.get("attribution")})
        passage["answers"].extend(row["answers"])
    return [{"id": hashlib.sha256((title + "\n" + source).encode()).hexdigest(), "title": title,
             "source": source, "concepts": list(dict.fromkeys(passage["answers"])),
             "attribution": passage["attribution"]}
            for (title, source), passage in passages.items()]


def add_contextual_scores(rows, skipped):
    eligible = [row for row in rows if row["task"] in {"summary", "question"} and row["reference"]]
    if not eligible:
        return
    available, detail = model_status("bertscore")
    if not available:
        skipped.append(f"BERTScore · {detail}")
        return
    try:
        print(f"BERTScore · {len(eligible)} outputs on CPU", flush=True)
        scores = contextual_scores([row["output"] for row in eligible], [row["reference"] for row in eligible],
                                    model_path("bertscore"))
    except Exception as exc:
        skipped.append(f"BERTScore · {type(exc).__name__}: {exc}")
        return
    for row, score in zip(eligible, scores):
        row["bertscore_f1"] = score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=KINDS, default=["arxiv", "openstax", "squad"])
    parser.add_argument("--tasks", nargs="+", choices=["summary", "concept", "question"],
                        default=["summary", "concept", "question"])
    parser.add_argument("--summary-models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--concept-methods", nargs="+", choices=METHODS, default=["entities", "nouns", "keybert"])
    parser.add_argument("--question-models", nargs="+", choices=QUESTION_METHODS, default=list(QUESTION_METHODS))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Random sample per available task and corpus. Zero uses all.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--concept-limit", type=int, default=10)
    parser.add_argument("--second-stage", action="store_true")
    parser.add_argument("--match", choices=["exact", "exact_or_f1"], default="exact_or_f1")
    parser.add_argument("--f1", type=float, default=0.8)
    parser.add_argument("--qa-confidence", type=float, default=0.0)
    parser.add_argument("--keep-articles", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.k < 1 or args.concept_limit < 1:
        parser.error("Use a nonnegative limit and positive k and concept limit.")
    rules = MatchRules(args.match, args.f1, args.qa_confidence, not args.keep_articles)
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    now = datetime.now(timezone.utc)
    output = args.output or configured_path("STUDY_RESULTS_DIR", "results") / now.strftime("%Y%m%dT%H%M%S.%fZ")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Use an empty output folder: {output}")
    active_device = device_name()
    outputs, skipped, data_hashes, used_models, loads = [], [], {}, {}, {}
    task_options = {"summary": (args.summary_models, MODELS), "concept": (args.concept_methods, METHODS),
                    "question": (args.question_models, QUESTION_METHODS)}
    for dataset in dict.fromkeys(args.datasets):
        path = args.data / dataset / "test.jsonl"
        try:
            data = read_jsonl(path)
        except (OSError, ValueError) as exc:
            skipped.append(f"{dataset} · {exc}")
            continue
        data_hashes[dataset] = digest(path)
        test_ids = {row.get("article", row["id"]) for row in data}
        for task in dict.fromkeys(args.tasks):
            if task not in KINDS[dataset]:
                continue
            pool = squad_concept_documents(data) if task == "concept" and dataset == "squad" else data
            if task == "concept":
                pool = [row for row in pool if row.get("concepts")]
            if not pool:
                skipped.append(f"{dataset} · {task} · no eligible records with concept references")
                continue
            sampled = random.Random(args.seed).sample(pool, min(args.limit, len(pool))) if args.limit else pool
            keys, names = task_options[task]
            for key in dict.fromkeys(keys):
                label = names[key]
                description = f"{dataset} · {task} · {label}"
                ready, detail = model_status(key)
                if not ready:
                    skipped.append(f"{description} · {detail}")
                    continue
                engine = qa = None
                device = active_device if key in {"bart", "t5", "zero", "questions"} else "cpu"
                current = []
                try:
                    if (key in {"bart", "t5"} and dataset == "arxiv") or key == "questions":
                        used_models[key] = checked_manifest(key, test_ids)
                    elif key in {"bart", "t5"}:
                        used_models[key] = checkpoint_metadata(model_path(key))
                    if key in {"zero", "keybert"}:
                        download_record = model_path(key) / "study_download.json"
                        if download_record.is_file():
                            used_models[key] = {"path": str(model_path(key)), "download_record_sha256": digest(download_record)}
                    if key in {"bart", "t5", "zero", "questions", "keybert"}:
                        loader = load_keybert if key == "keybert" else lambda: load_generator(key, device)
                        engine, loads[description] = measure(loader, device)
                    if task == "question":
                        verifier_ready, qa_detail = model_status("qa-research")
                        if verifier_ready:
                            try:
                                used_models["qa-research"] = checked_manifest("qa-research", test_ids)
                                qa, loads[f"{description} · verifier"] = measure(
                                    lambda: load_qa("qa-research", "cpu"))
                            except Exception as exc:
                                skipped.append(f"{description} · answerability unavailable · {exc}")
                        else:
                            skipped.append(f"{description} · answerability unavailable · {qa_detail}")
                    print(f"{description} · {len(sampled)} examples", flush=True)
                    for index, row in enumerate(sampled, 1):
                        warmup = index == 1
                        item = {"task": task, "dataset": dataset, "model": label, "id": row["id"],
                                "attribution": row.get("attribution")}
                        if task == "summary":
                            result, stats = measure(lambda: summarize(as_document(row), key, args.k, engine,
                                                                       args.second_stage), device, warmup)
                            reference = row.get("reference") or ""
                            item.update(output=result.text, source=row["source"], reference=reference,
                                        source_ranges=[part.references for part in result.parts],
                                        source_words=result.original_words, summary_words=result.summary_words,
                                        compression=result.compression, **stats)
                            if reference:
                                item.update(overlap_scores(result.text, reference))
                        elif task == "concept":
                            candidates, stats = measure(lambda: extract_concepts(as_document(row), key,
                                                                                 args.concept_limit, engine),
                                                        warmup=warmup)
                            phrases = [concept.text for concept in candidates]
                            item.update(output=phrases, reference=row["concepts"], source=row["source"],
                                        **concept_scores(phrases, row["concepts"]), **stats)
                        else:
                            source = qa_source(row)
                            candidate, stats = measure(lambda: make_question(
                                key, source, row["context"], row["answer"], engine, row["answer_start"]),
                                                       device, warmup)
                            item.update(output=candidate.text, reference=row["question"], source=candidate.passage,
                                        expected_answer=candidate.expected, source_sentence=source.text,
                                        verification_status="Pending", rougeL=overlap_scores(
                                            candidate.text, row["question"])["rougeL"], **stats)
                            if qa is not None:
                                check, qa_stats = measure(lambda: verify(candidate, qa, rules), warmup=warmup)
                                item.update(verification_status=check.status, verification_reason=check.reason,
                                            qa_answer=check.predicted, qa_confidence=check.confidence,
                                            qa_exact=check.exact, qa_f1=check.f1,
                                            verification_seconds=qa_stats["seconds"])
                        current.append(item)
                        if index == len(sampled) or index % 25 == 0:
                            print(f"  {index}/{len(sampled)}", flush=True)
                    outputs.extend(current)
                except Exception as exc:
                    skipped.append(f"{description} · incomplete after {len(current)} items · {type(exc).__name__}: {exc}")
                    LOG.warning("%s failed. See the run diagnostics.", description)
                finally:
                    del engine, qa
                    gc.collect()
                    if device == "cuda":
                        import torch

                        torch.cuda.empty_cache()
    add_contextual_scores(outputs, skipped)
    if any("bertscore_f1" in row for row in outputs):
        record = model_path("bertscore") / "study_download.json"
        used_models["bertscore"] = {"encoder": "distilbert-base-uncased", "layers": 5, "idf": False,
                                    "rescaled": False, "download_record_sha256": digest(record) if record.is_file() else None}
    metrics = aggregate_outputs(outputs)
    options = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    packages = {}
    for name in ("torch", "transformers", "spacy", "scikit-learn", "keybert", "bert-score", "sacrebleu", "rouge-score"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    hardware = {"platform": platform.platform(), "cpu": platform.processor(), "cuda_gpu": None}
    if active_device == "cuda":
        import torch

        hardware["cuda_gpu"] = torch.cuda.get_device_name()
    write_json(output / "run.json", {"schema": 1, "created_at": now.isoformat(), "device": active_device,
        "hardware": hardware, "packages": packages, "options": options,
        "dataset_hashes": data_hashes, "models": used_models, "model_loading": loads, "warmup_examples": 1,
        "metrics": metrics, "outputs": outputs, "skipped": skipped})
    if metrics:
        write_text(output / "metrics.csv", csv_content(metrics))
        write_text(output / "outputs.csv", csv_content(outputs))
    print(f"Saved {len(outputs)} measured outputs to {output.resolve()}.", flush=True)
    if not outputs:
        parser.exit(1, "No measurements were produced. See run.json for details.\n")


if __name__ == "__main__":
    main()
