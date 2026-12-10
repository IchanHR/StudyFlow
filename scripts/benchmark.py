"""Measure local models on held-out datasets and write inspectable results."""

import argparse
import gc
import importlib.metadata
import logging
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

from src.evaluation import aggregate_outputs, contextual_scores, csv_content, overlap_scores
from src.models import checkpoint_metadata, configured_path, device_name, load_generator, model_path, model_status
from src.preprocessing import Document, SourceUnit
from src.records import digest, read_jsonl, write_json, write_text
from src.summarization import MODELS, summarize

LOG = logging.getLogger(__name__)
DATASETS = ("arxiv", "openstax", "team")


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


def add_contextual_scores(rows, skipped):
    eligible = [row for row in rows if row["reference"]]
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
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["arxiv", "openstax"])
    parser.add_argument("--summary-models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Random sample per available task and corpus. Zero uses all.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--second-stage", action="store_true")
    args = parser.parse_args()
    if args.limit < 0 or args.k < 1:
        parser.error("Use a nonnegative limit and a positive k.")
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
    for dataset in dict.fromkeys(args.datasets):
        path = args.data / dataset / "test.jsonl"
        try:
            data = read_jsonl(path)
        except (OSError, ValueError) as exc:
            skipped.append(f"{dataset} · {exc}")
            continue
        data_hashes[dataset] = digest(path)
        test_ids = {row.get("article", row["id"]) for row in data}
        task = "summary"
        sampled = random.Random(args.seed).sample(data, min(args.limit, len(data))) if args.limit else data
        for key in dict.fromkeys(args.summary_models):
            label = MODELS[key]
            description = f"{dataset} · {task} · {label}"
            ready, detail = model_status(key)
            if not ready:
                skipped.append(f"{description} · {detail}")
                continue
            engine = None
            device = active_device if key in {"bart", "t5", "zero"} else "cpu"
            current = []
            try:
                if key in {"bart", "t5"} and dataset == "arxiv":
                    used_models[key] = checked_manifest(key, test_ids)
                elif key in {"bart", "t5"}:
                    used_models[key] = checkpoint_metadata(model_path(key))
                if key == "zero":
                    download_record = model_path(key) / "study_download.json"
                    if download_record.is_file():
                        used_models[key] = {"path": str(model_path(key)), "download_record_sha256": digest(download_record)}
                if key in {"bart", "t5", "zero"}:
                    engine, loads[description] = measure(lambda: load_generator(key, device), device)
                print(f"{description} · {len(sampled)} examples", flush=True)
                for index, row in enumerate(sampled, 1):
                    warmup = index == 1
                    item = {"task": task, "dataset": dataset, "model": label, "id": row["id"],
                            "attribution": row.get("attribution")}
                    result, stats = measure(lambda: summarize(as_document(row), key, args.k, engine,
                                                               args.second_stage), device, warmup)
                    reference = row.get("reference") or ""
                    item.update(output=result.text, source=row["source"], reference=reference,
                                source_ranges=[part.references for part in result.parts],
                                source_words=result.original_words, summary_words=result.summary_words,
                                compression=result.compression, **stats)
                    if reference:
                        item.update(overlap_scores(result.text, reference))
                    current.append(item)
                    if index == len(sampled) or index % 25 == 0:
                        print(f"  {index}/{len(sampled)}", flush=True)
                outputs.extend(current)
            except Exception as exc:
                skipped.append(f"{description} · incomplete after {len(current)} items · {type(exc).__name__}: {exc}")
                LOG.warning("%s failed. See the run diagnostics.", description)
            finally:
                del engine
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
    for name in ("torch", "transformers", "spacy", "scikit-learn", "bert-score", "sacrebleu", "rouge-score"):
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
