"""Adapt the existing NLP objects to the persistent study workspace."""

import os
import re
from dataclasses import asdict
from pathlib import PurePosixPath
from uuid import uuid4

from src.concepts import METHODS, Concept, extract_concepts
from src.models import (DOWNLOADS, TASKS, checkpoint_metadata, device_name, load_generator,
                        load_keybert, load_qa, model_path, model_status)
from src.preprocessing import Document, SourceUnit, extract, word_count
from src.questions import QUESTION_METHODS, Question, generate_questions
from src.summarization import MODELS, summarize
from src.verification import MatchRules, answer_match, verify
from studyflow.library import counts, timestamp

MODEL_LIST = {
    **{key: (name, "Summarization") for key, name in MODELS.items()},
    **{key: (name, "Concept extraction") for key, name in METHODS.items()},
    **{key: (name, "Question generation") for key, name in QUESTION_METHODS.items()},
    "qa": ("DistilBERT study verifier", "Answer verification"),
    "qa-research": ("DistilBERT research verifier", "Research answer verification"),
    "bertscore": ("DistilBERT BERTScore encoder", "Research evaluation"),
}


def configuration():
    try:
        device, device_error = device_name(), None
    except (RuntimeError, ValueError) as error:
        device, device_error = "unavailable", str(error)
    return {
        "name": os.getenv("STUDYFLOW_NAME", "").strip() or "StudyFlow",
        "device": device, "device_error": device_error,
        "models": [model_card(key, name, purpose, device) for key, (name, purpose) in MODEL_LIST.items()],
    }


def model_card(key, name, purpose, device):
    ready, detail = model_status(key)
    kind = ("Fine-tuned" if key in TASKS else "Pretrained" if key in {*DOWNLOADS, "entities", "nouns"}
            else "Algorithm")
    folder = model_path(key) if key in {*TASKS, *DOWNLOADS} else None
    weights = sum(file.stat().st_size for file in folder.glob("*.safetensors")) if folder else 0
    metadata = checkpoint_metadata(folder) if key in TASKS else {}
    status = "Available"
    if not ready:
        if key in TASKS and not metadata.get("trained_steps"):
            status = "Not trained"
        elif key in DOWNLOADS and not weights:
            status = "Not downloaded"
        else:
            status = "Unavailable"
    elif device == "unavailable" and key in {"bart", "t5", "zero", "qa", "questions"}:
        ready, status, detail = False, "Error", "Check the configured PyTorch device."
    return {"key": key, "name": name, "purpose": purpose, "kind": kind, "ready": ready,
            "detail": detail, "status": status, "weight_bytes": weights or None,
            "checkpoint": folder.name if folder else None, "trained_steps": metadata.get("trained_steps"),
            "device": device if key in {"bart", "t5", "zero", "qa", "questions"} else "cpu"}


def as_document(record):
    return Document(record["filename"], tuple(SourceUnit(**unit) for unit in record["units"]))


def as_question(row):
    return Question(row["text"], row["expected"], SourceUnit(**row["source"]), row["passage"], row["method"])


def make_summary(document, settings, stage, progress):
    key = settings["model"]
    engine = None
    if key not in {"lead", "textrank"}:
        stage(f"Loading {MODELS[key]}")
        engine = load_generator(key)
    report = summarize(document, key, settings["k"], engine, settings["second_stage"], progress)
    return {**asdict(report), "text": report.text, "summary_words": report.summary_words,
            "compression": report.compression, "settings": settings}


def ingest(filename, raw, sampled, settings, stage, progress):
    filename = PurePosixPath(filename.replace("\\", "/")).name
    stage("Extracting and cleaning document text")
    document = extract(filename, raw)
    now = timestamp()
    source_numbers = [int(unit.reference.split()[-1]) for unit in document.units]
    missing_numbers = [int(match[1]) for text in document.warnings
                       if (match := re.match(r"(?:Page|Slide) (\d+) has no", text))]
    record = {**asdict(document), "id": uuid4().hex, "filename": filename,
              "name": "Machine learning sample notes" if sampled else filename,
              "file_type": PurePosixPath(filename).suffix[1:].upper(), "file_size": len(raw),
              "sample": sampled, "created_at": now, "updated_at": now, "word_count": word_count(document.text),
              "source_count": max(source_numbers + missing_numbers), "summaries": {}, "concepts": {},
              "questions": [], "verification": {}, "rules": asdict(MatchRules()),
              "activity": {"flashcards": 0, "quiz": 0, "recorded": []}}
    if settings:
        record["summaries"][settings["model"]] = make_summary(document, settings, stage, progress)
    stage("Saving the study material")
    return record


def run_study(library, identifier, operation, settings, stage, progress):
    record = library.get(identifier)
    document = as_document(record)

    def change(current):
        current.update(updates)

    if operation == "summary":
        result = make_summary(document, settings, stage, progress)
        library.update(identifier, lambda current: current["summaries"].update({settings["model"]: result}))
        return identifier
    if operation == "concepts":
        key = settings["method"]
        stage(f"Loading {METHODS[key]}" if key == "keybert" else "Extracting key concepts")
        encoder = load_keybert() if key == "keybert" else None
        stage("Extracting key concepts")
        rows = [asdict(concept) for concept in extract_concepts(document, key, settings["limit"], encoder)]
        library.update(identifier, lambda current: current["concepts"].update({key: rows}))
        return identifier
    if operation == "questions":
        key, source_method, limit = settings["method"], settings["source_method"], settings["limit"]
        stage("Preparing candidate concepts")
        source = record["concepts"].get(source_method)
        if source_method and not source:
            raise ValueError("Extract concepts with the selected method before generating questions.")
        concepts = ([Concept(row["text"], row["score"], row["method"],
                             tuple(SourceUnit(**unit) for unit in row["sources"])) for row in source]
                    if source else extract_concepts(document, limit=limit * 3))
        if key == "questions":
            stage("Loading the T5 question generator")
        engine = load_generator(key) if key == "questions" else None
        rows = generate_questions(document, concepts, key, limit, engine, progress)
        updates = {"questions": [{**asdict(row), "identity": row.identity} for row in rows], "verification": {}}
    else:
        if not record["questions"]:
            raise ValueError("Generate question candidates before running verification.")
        rules = MatchRules(**settings)
        stage("Loading the extractive QA verifier")
        qa = load_qa()
        stage("Verifying answers against the original source", 0)
        checked = {}
        for index, row in enumerate(record["questions"], 1):
            result = verify(as_question(row), qa, rules)
            checked[row["identity"]] = asdict(result)
            progress(index, len(record["questions"]), "Verifying answers against the original source")
        updates = {"verification": checked, "rules": asdict(rules)}
    stage("Saving the study material")
    updates["study_revision"] = uuid4().hex
    library.update(identifier, change)
    return identifier


def grade(record, question_id, value):
    if record["verification"].get(question_id, {}).get("status") != "Verified":
        raise KeyError(question_id)
    question = next(row for row in record["questions"] if row["identity"] == question_id)
    rules = MatchRules(**record["rules"])
    exact, f1 = answer_match(value, question["expected"], rules.remove_articles)
    return {"correct": rules.accepts(exact, f1), "exact": exact, "f1": f1}


def add_activity(record, kind, attempt):
    activity = record["activity"]
    if not counts(record)["verified"]:
        raise ValueError("This document has no verified study questions.")
    if attempt not in activity["recorded"]:
        activity["recorded"].append(attempt)
        activity[kind] += 1
