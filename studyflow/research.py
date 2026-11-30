"""Read the original benchmark and blinded evaluation artifacts."""

import csv
import json
from functools import lru_cache
from pathlib import Path

from src.evaluation import aggregate_ratings, read_ratings

DOWNLOAD_FILES = {"metrics.csv", "outputs.csv", "human_forms.csv", "human_scores.csv"}


def run_directory(root: Path, name: str) -> Path:
    if name in {".", ".."} or Path(name).name != name or not (root / name / "run.json").is_file():
        raise KeyError(name)
    return root / name


@lru_cache(maxsize=2)
def _read(path: Path, modified: int):
    run = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(run.get("metrics"), list) or not isinstance(run.get("outputs"), list):
        raise ValueError("The benchmark file has an unexpected format.")
    return run


def read_run(folder: Path):
    path = folder / "run.json"
    return _read(path, path.stat().st_mtime_ns)


def run_info(folder: Path):
    run = read_run(folder)
    return {**{key: value for key, value in run.items() if key not in {"outputs", "models"}},
            "output_count": len(run["outputs"]),
            "files": sorted(file for file in DOWNLOAD_FILES if (folder / file).is_file()),
            "rating_form": all((folder / file).is_file() for file in ("human_forms.csv", "human_key.json"))}


def listed_outputs(folder: Path, dataset, task, model, offset, size):
    rows = [(i, row) for i, row in enumerate(read_run(folder)["outputs"])
            if row["dataset"] == dataset and row["task"] == task and row["model"] == model]
    return {"total": len(rows), "rows": [{"index": i, "id": row["id"],
                                        "preview": str(row["output"])[:125]}
                                       for i, row in rows[offset:offset + size]]}


def saved_ratings(folder):
    path = folder / "human_scores.csv"
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def evaluate_ratings(folder, data):
    key = folder / "human_key.json"
    if not key.is_file():
        raise KeyError("human_key.json")
    ratings = read_ratings(data.decode("utf-8-sig"), json.loads(key.read_text(encoding="utf-8")))
    if not ratings:
        raise ValueError("The uploaded file contains no rating rows.")
    return aggregate_ratings(ratings)
