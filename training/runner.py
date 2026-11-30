"""Train and export validated task-specific Transformers checkpoints."""

import argparse
import importlib.metadata
import json
import logging
from pathlib import Path

import yaml

from src.models import ROOT, TASKS, device_name, model_path
from src.questions import question_input
from src.records import assert_disjoint, digest, read_jsonl, write_json


def seq_features(task, rows, tokenizer, settings):
    max_input = settings["max_input"]
    fits = lambda text: len(tokenizer.encode(text, verbose=False)) <= max_input
    prefix = TASKS[task][4]
    for row in rows:
        if task == "questions":
            source = question_input(row["context"], row["answer_start"], row["answer"], fits)
            target = row["question"]
        else:
            # Only the article-level abstract is annotated. Use an article prefix for supervision.
            source, target = prefix + row["source"], row["reference"]
        sample = tokenizer(source, max_length=max_input, truncation=True)
        sample["labels"] = tokenizer(text_target=target, max_length=settings["max_target"],
                                     truncation=True)["input_ids"]
        yield sample


def qa_features(rows, tokenizer, maximum):
    for row in rows:
        question_limit = min(72, maximum // 3)
        question_ids = tokenizer.encode(row["question"], add_special_tokens=False, truncation=True,
                                        max_length=question_limit)
        question = tokenizer.decode(question_ids, skip_special_tokens=True)
        encoded = tokenizer(question, row["context"], truncation="only_second",
                            max_length=maximum, stride=min(96, maximum // 4),
                            return_overflowing_tokens=True, return_offsets_mapping=True)
        char_start = row["answer_start"]
        char_end = char_start + len(row["answer"])
        for i, offsets in enumerate(encoded["offset_mapping"]):
            ids = encoded.sequence_ids(i)
            starts = [j for j, (start, end) in enumerate(offsets)
                      if ids[j] == 1 and start <= char_start < end]
            ends = [j for j, (start, end) in enumerate(offsets)
                    if ids[j] == 1 and start < char_end <= end]
            feature = {name: encoded[name][i] for name in tokenizer.model_input_names if name in encoded}
            cls = feature["input_ids"].index(tokenizer.cls_token_id)
            if starts and ends and starts[0] <= ends[-1]:
                feature["start_positions"], feature["end_positions"] = starts[0], ends[-1]
            else:
                feature["start_positions"] = feature["end_positions"] = cls
            yield feature


def train(task):
    parser = argparse.ArgumentParser(description=f"Fine-tune {TASKS[task][1]} for {task}.")
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "training.yaml")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--validation-limit", type=int, default=0)
    parser.add_argument("--max-input", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--base-revision")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    import torch
    from datasets import Dataset
    from huggingface_hub import HfApi
    from transformers import (AutoModelForQuestionAnswering, AutoModelForSeq2SeqLM, AutoTokenizer,
                              DataCollatorForSeq2Seq, DataCollatorWithPadding, EarlyStoppingCallback,
                              Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed)

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    settings = {**{key: value for key, value in config.items() if key != "tasks"}, **config["tasks"][task]}
    if args.max_input is not None:
        settings["max_input"] = args.max_input
    if args.max_steps is not None:
        settings["max_steps"] = args.max_steps
    if not 64 <= settings["max_input"] <= TASKS[task][3]:
        parser.error(f"--max-input must be between 64 and {TASKS[task][3]}")
    if min(args.train_limit, args.validation_limit) < 0:
        parser.error("Sample limits must be nonnegative")
    data = args.data or ROOT / settings["data"]
    output = args.output or model_path(task)
    work = args.work_dir or ROOT / "training-runs" / task
    if output.exists():
        parser.error(f"Export directory already exists: {output}. Use a fresh folder.")
    if work.exists() and any(work.iterdir()) and args.resume is None:
        parser.error(f"Run directory is in use: {work}. Pass --resume or choose a fresh --work-dir.")
    paths = {split: data / f"{split}.jsonl" for split in ("train", "validation")}
    rows = {split: read_jsonl(path, getattr(args, f"{split}_limit")) for split, path in paths.items()}
    groups = {split: {row.get("article", row["id"]) for row in subset} for split, subset in rows.items()}
    assert_disjoint(groups)
    set_seed(settings["seed"])
    active_device = device_name()
    precision = settings["precision"]
    if precision not in {"auto", "fp32", "bf16", "fp16"}:
        parser.error("precision must be auto, fp32, bf16, or fp16")
    if precision == "bf16" and (active_device != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("Your CUDA device does not support bf16. Use auto or fp32.")
    if precision == "fp16" and active_device != "cuda":
        parser.error("fp16 requires CUDA. Use auto or fp32.")
    bf16 = active_device == "cuda" and (precision == "bf16" or
                                       (precision == "auto" and torch.cuda.is_bf16_supported()))
    fp16 = active_device == "cuda" and not bf16 and (precision == "fp16" or
                                                   (precision == "auto" and task == "bart"))
    base = TASKS[task][1]
    revision = HfApi().model_info(base, revision=args.base_revision).sha
    source_hashes = {split: digest(path) for split, path in paths.items()}
    run_identity = {
        "task": task, "base_model": base, "base_revision": revision, "training_settings": settings,
        "source_sha256": source_hashes, "examples": {split: len(subset) for split, subset in rows.items()},
        "article_ids": {split: sorted(articles) for split, articles in groups.items()},
    }
    provenance = work / "study_training_run.json"
    if args.resume:
        if (not args.resume.resolve().is_relative_to(work.resolve()) or not args.resume.is_dir()
                or not provenance.is_file()
                or json.loads(provenance.read_text(encoding="utf-8")) != run_identity):
            parser.error("Resume from a checkpoint in the original run directory with the same data and settings.")
    else:
        write_json(provenance, run_identity)
    tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, use_fast=True)
    is_qa = task == "qa-research"
    loader = AutoModelForQuestionAnswering if is_qa else AutoModelForSeq2SeqLM
    model = loader.from_pretrained(base, revision=revision)
    if task == "questions":
        tokenizer.add_special_tokens({"additional_special_tokens": ["<hl>"]},
                                     replace_additional_special_tokens=False)
        model.resize_token_embeddings(len(tokenizer))
    if not is_qa:
        model.config.use_cache = False
    sets = {split: Dataset.from_list(list(qa_features(subset, tokenizer, settings["max_input"]) if is_qa
                                        else seq_features(task, subset, tokenizer, settings)))
            for split, subset in rows.items()}
    steps = settings["eval_steps"] if settings["max_steps"] <= 0 else min(
        settings["max_steps"], settings["eval_steps"])
    arguments = Seq2SeqTrainingArguments(
        output_dir=str(work), seed=settings["seed"], data_seed=settings["seed"], use_cpu=active_device == "cpu",
        num_train_epochs=settings["epochs"], max_steps=settings["max_steps"],
        per_device_train_batch_size=settings["batch_size"],
        per_device_eval_batch_size=settings["eval_batch_size"],
        gradient_accumulation_steps=settings["gradient_accumulation"],
        gradient_checkpointing=settings["gradient_checkpointing"], learning_rate=settings["learning_rate"],
        optim=settings["optimizer"], bf16=bf16, fp16=fp16, logging_steps=settings["logging_steps"],
        eval_strategy="epoch" if settings["max_steps"] <= 0 else "steps",
        save_strategy="epoch" if settings["max_steps"] <= 0 else "steps",
        eval_steps=steps, save_steps=steps, save_total_limit=2, load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, prediction_loss_only=True,
        save_safetensors=True, report_to="none", dataloader_num_workers=0,
    )
    collator = (DataCollatorWithPadding(tokenizer) if is_qa
                else DataCollatorForSeq2Seq(tokenizer, model=model))
    trainer = Seq2SeqTrainer(model=model, args=arguments, data_collator=collator,
                             train_dataset=sets["train"], eval_dataset=sets["validation"],
                             processing_class=tokenizer,
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=settings["patience"])])
    trainer.train(resume_from_checkpoint=str(args.resume) if args.resume else None)
    if not trainer.state.global_step:
        raise RuntimeError("No optimizer step completed.")
    if not is_qa:
        model.config.use_cache = True
    trainer.save_model(output)
    tokenizer.save_pretrained(output)
    write_json(output / "study_checkpoint.json", {
        **run_identity, "max_input": settings["max_input"],
        "trained_steps": trainer.state.global_step, "best_validation_loss": trainer.state.best_metric,
        "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "datasets")},
    })
    print(f"Exported {task} checkpoint to {output}.", flush=True)
