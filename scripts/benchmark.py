"""Measure local models on held-out datasets and write inspectable results."""

import argparse
import importlib.metadata
import logging
import multiprocessing
import platform
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import psutil

from src.evaluation import aggregate_outputs, contextual_scores, csv_content, overlap_scores
from src.models import checkpoint_metadata, configured_path, device_name, load_generator, model_path, model_status
from src.preprocessing import Document, SourceUnit
from src.records import digest, read_jsonl, write_json, write_text
from src.summarization import MODELS, summarize

LOG = logging.getLogger(__name__)
DATASETS = ("arxiv", "openstax")
NEURAL = {"bart", "t5", "distilbart"}
# Each model runs in a fresh process, so this is that process's memory before any model work.
START_RSS = psutil.Process().memory_info().rss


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
               "cpu_rss_delta_mib": (psutil.Process().memory_info().rss - START_RSS) / (1024 ** 2)}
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
    reference = row.get("section") or row.get("title") or "Article"
    return Document(row["id"], (SourceUnit(row["source"], reference),))


def add_contextual_scores(rows, skipped):
    eligible = [row for row in rows if row["scored"] and row["reference"]]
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


def run_model(dataset, key, device, rows, test_ids, args, scored):
    """Summarize rows with one model on one device. Runs in its own process; returns outputs, skipped, metadata, load."""
    description = f"{dataset} · summary · {MODELS[key]} · {device}"
    engine, metadata, load, outputs = None, None, None, []
    try:
        if key in NEURAL:
            metadata = (checked_manifest(key, test_ids) if dataset == "arxiv"
                        else checkpoint_metadata(model_path(key)))
            engine, load = measure(lambda: load_generator(key, device), device)
        print(f"{description} · {len(rows)} examples", flush=True)
        for index, row in enumerate(rows, 1):
            # arXiv (or --single-pass): one pass over the first trained tokens, like training. OpenStax (or arXiv
            # with --chunk-arxiv, the app's path for long papers): chunks, then a merge.
            chunked = dataset == "openstax" or args.chunk_arxiv
            result, stats = measure(lambda: summarize(
                as_document(row), key, engine=engine, budget_words=args.budget_words,
                truncate=not chunked or args.single_pass,
                second_stage=chunked and not args.no_second_stage), device, index == 1)
            reference = row.get("reference") or ""
            item = {"task": "summary", "dataset": dataset, "model": MODELS[key], "id": row["id"],
                    "attribution": row.get("attribution"), "scored": scored, "output": result.text,
                    "source": row["source"], "reference": reference,
                    "source_ranges": [part.references for part in result.parts],
                    "source_words": result.original_words, "summary_words": result.summary_words,
                    "compression": result.compression, "merged": result.merged, **stats}
            if scored and reference:
                item.update(overlap_scores(result.text, reference))
            outputs.append(item)
            if index == len(rows) or index % 25 == 0:
                print(f"  {index}/{len(rows)}", flush=True)
    except Exception as exc:
        LOG.warning("%s failed. See the run diagnostics.", description)
        return [], [f"{description} · incomplete after {len(outputs)} items · {type(exc).__name__}: {exc}"], \
            metadata, load
    return outputs, [], metadata, load


def in_fresh_process(function, *args):
    with ProcessPoolExecutor(1, mp_context=multiprocessing.get_context("spawn")) as pool:
        return pool.submit(function, *args).result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["arxiv", "openstax"])
    parser.add_argument("--summary-models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--devices", nargs="+", choices=("cuda", "cpu"),
                        help="Default: cuda cpu when CUDA is available, else cpu. Scores come from the first.")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Random sample per dataset. Zero uses all.")
    parser.add_argument("--cpu-limit", type=int, default=30,
                        help="Sample for BART and T5 CPU timing when CPU is not the first device.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--budget-words", type=int, default=120, help="Word budget for Lead-k and TextRank.")
    parser.add_argument("--no-second-stage", action="store_true", help="Skip the OpenStax merge pass.")
    parser.add_argument("--single-pass", action="store_true",
                        help="BART and T5 read only the first tokens on OpenStax too, as on arXiv.")
    parser.add_argument("--chunk-arxiv", action="store_true",
                        help="Summarize arXiv papers chunk by chunk with a merge, as the app does, instead of one pass.")
    args = parser.parse_args()
    if args.limit < 0 or args.cpu_limit < 1 or args.budget_words < 1:
        parser.error("Use a nonnegative limit, a positive CPU limit and a positive word budget.")
    cuda = device_name() == "cuda"
    devices = list(dict.fromkeys(args.devices or (["cuda", "cpu"] if cuda else ["cpu"])))
    if "cuda" in devices and not cuda:
        parser.error("CUDA is not available. Use --devices cpu.")
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    now = datetime.now(timezone.utc)
    output = args.output or configured_path("STUDY_RESULTS_DIR", "results") / now.strftime("%Y%m%dT%H%M%S.%fZ")
    if output.exists() and any(output.iterdir()):
        parser.error(f"Use an empty output folder: {output}")
    outputs, skipped, data_hashes, used_models, loads = [], [], {}, {}, {}
    for dataset in dict.fromkeys(args.datasets):
        path = args.data / dataset / "test.jsonl"
        try:
            data = read_jsonl(path)
        except (OSError, ValueError) as exc:
            skipped.append(f"{dataset} · {exc}")
            continue
        data_hashes[dataset] = digest(path)
        test_ids = {row["id"] for row in data}
        sampled = random.Random(args.seed).sample(data, min(args.limit, len(data))) if args.limit else data
        for key in dict.fromkeys(args.summary_models):
            ready, detail = model_status(key)
            if not ready:
                skipped.append(f"{dataset} · summary · {MODELS[key]} · {detail}")
                continue
            # Lead-k and TextRank always run on CPU; only BART and T5 get a row per device.
            for device in devices if key in NEURAL else ["cpu"]:
                scored = key not in NEURAL or device == devices[0]
                rows = sampled
                if not scored and device == "cpu":
                    rows = random.Random(args.seed).sample(sampled, min(args.cpu_limit, len(sampled)))
                try:
                    current, failed, metadata, load = in_fresh_process(
                        run_model, dataset, key, device, rows, test_ids, args, scored)
                except Exception as exc:  # The worker process itself died, for example out of memory.
                    skipped.append(f"{dataset} · summary · {MODELS[key]} · {device} · {type(exc).__name__}: {exc}")
                    continue
                outputs.extend(current)
                skipped.extend(failed)
                if metadata is not None:
                    used_models[key] = metadata
                if load:
                    loads[f"{dataset} · summary · {MODELS[key]} · {device}"] = load
    add_contextual_scores(outputs, skipped)
    if any("bertscore_f1" in row for row in outputs):
        record = model_path("bertscore") / "study_download.json"
        used_models["bertscore"] = {"encoder": "distilbert-base-uncased", "layers": 5, "idf": False,
                                    "rescaled": False, "download_record_sha256": digest(record) if record.is_file() else None}
    metrics = aggregate_outputs(outputs)
    options = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    packages = {}
    for name in ("torch", "transformers", "spacy", "scikit-learn", "bert-score", "rouge-score"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    hardware = {"platform": platform.platform(), "cpu": platform.processor(), "cuda_gpu": None}
    if "cuda" in devices:
        import torch

        hardware["cuda_gpu"] = torch.cuda.get_device_name()
    write_json(output / "run.json", {"schema": 2, "created_at": now.isoformat(), "devices": devices,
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
