"""Run local NLP work off the request thread and expose measurable progress."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from uuid import uuid4

LOG = logging.getLogger(__name__)
ACTIVE = {"queued", "running"}


class BusyError(ValueError):
    pass


class Jobs:
    def __init__(self):
        self.lock = Lock()
        self.entries = {}
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="studyflow")

    def start(self, operation, document_id, work, model_key=None):
        identifier = uuid4().hex
        with self.lock:
            now = time.monotonic()
            self.entries = {key: row for key, row in self.entries.items()
                            if row["status"] in ACTIVE or now - row["finished"] < 3600}
            if any(row["status"] in ACTIVE for row in self.entries.values()):
                raise BusyError("A study task is already running. Retry when it finishes.")
            self.entries[identifier] = {
                "id": identifier, "operation": operation, "document_id": document_id, "model_key": model_key,
                "status": "queued", "stage": "Waiting for the processor",
                "progress": None, "started": now, "finished": None, "error": None,
            }
        self.pool.submit(self._run, identifier, work)
        return self.get(identifier)

    def _run(self, identifier, work):
        def stage(label, progress=None):
            self._change(identifier, stage=label, progress=progress)

        def progress(done, total, label):
            stage(label, done / total if total else None)

        self._change(identifier, status="running", stage="Preparing")
        try:
            document_id = work(stage, progress)
        except (ValueError, RuntimeError, OSError, KeyError) as error:
            LOG.warning("Study task failed (%s)", type(error).__name__)
            message = ("The document was removed. Start a new study session." if isinstance(error, KeyError)
                       else "The model ran out of memory. Try using the CPU or a smaller model."
                       if "out of memory" in str(error).lower() else str(error))
            self._change(identifier, status="failed", error=message, finished=time.monotonic())
        except Exception:
            LOG.exception("Unexpected study task failure")
            self._change(identifier, status="failed", error="Processing failed. See the server log.",
                         finished=time.monotonic())
        else:
            self._change(identifier, status="done", stage="Ready", progress=1, document_id=document_id,
                         finished=time.monotonic())

    def _change(self, identifier, **values):
        with self.lock:
            self.entries[identifier].update(values)

    @staticmethod
    def _public(row):
        return {**{key: value for key, value in row.items() if key not in {"started", "finished"}},
                "elapsed": round((row["finished"] or time.monotonic()) - row["started"], 1)}

    def get(self, identifier):
        with self.lock:
            return self._public(self.entries[identifier])

    def active(self):
        with self.lock:
            return next((self._public(row) for row in self.entries.values() if row["status"] in ACTIVE), None)

    def close(self):
        self.pool.shutdown()
