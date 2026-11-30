"""Machine-readable datasets and run artifacts."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def read_jsonl(path: Path, limit: int = 0) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run the corresponding dataset preparation command.")
    rows = []
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                rows.append(json.loads(line))
            if limit and len(rows) == limit:
                break
    if not rows:
        raise ValueError(f"{path} is empty.")
    return rows


def write_text(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="", delete=False,
                                         dir=path.parent) as file:
            temporary = Path(file.name)
            file.write(content)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path: Path, value):
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_jsonl(path: Path, rows: list[dict]):
    write_text(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def assert_disjoint(groups: dict[str, set[str]]):
    owner = {}
    for split, keys in groups.items():
        for key in keys:
            if key in owner:
                raise ValueError(f"Leaked identity {key!r} is in both {owner[key]} and {split}.")
            owner[key] = split
