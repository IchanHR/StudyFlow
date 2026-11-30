"""Durable storage for extracted documents and study material."""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def counts(record):
    verification = record["verification"]
    verified = sum(verification.get(q["identity"], {}).get("status") == "Verified"
                   for q in record["questions"])
    return {
        "summaries": len(record["summaries"]),
        "concepts": len(record["concepts"]),
        "questions": len(record["questions"]),
        "verified": verified,
        "flashcard_sessions": record["activity"]["flashcards"],
        "quiz_sessions": record["activity"]["quiz"],
    }


def card(record):
    fields = ("id", "name", "filename", "file_type", "file_size", "created_at", "updated_at",
              "word_count", "source_count", "sample")
    return {**{key: record[key] for key in fields}, "counts": counts(record),
            "summary_models": list(record["summaries"])}


class Library:
    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.path, timeout=10)
        try:
            yield connection
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    card TEXT NOT NULL,
                    content TEXT NOT NULL
                )
            """)

    def list(self):
        with self.connection() as db:
            return [json.loads(row[0]) for row in
                    db.execute("SELECT card FROM documents ORDER BY updated_at DESC")]

    @staticmethod
    def _get(db, identifier):
        row = db.execute("SELECT content FROM documents WHERE id = ?", (identifier,)).fetchone()
        if row is None:
            raise KeyError(identifier)
        return json.loads(row[0])

    def get(self, identifier):
        with self.connection() as db:
            return self._get(db, identifier)

    @staticmethod
    def _values(record):
        return record["updated_at"], json.dumps(card(record)), json.dumps(record), record["id"]

    def insert(self, record):
        with self.connection() as db:
            db.execute("INSERT INTO documents (updated_at, card, content, id) VALUES (?, ?, ?, ?)",
                       self._values(record))

    def update(self, identifier: str, change: Callable):
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            record = self._get(db, identifier)
            change(record)
            record["updated_at"] = timestamp()
            db.execute("UPDATE documents SET updated_at = ?, card = ?, content = ? WHERE id = ?",
                       self._values(record))
        return record

    def delete(self, identifier):
        with self.connection() as db:
            if not db.execute("DELETE FROM documents WHERE id = ?", (identifier,)).rowcount:
                raise KeyError(identifier)
