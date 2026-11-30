"""StudyFlow API for loopback access or a protected hosting proxy."""

import os
from contextlib import asynccontextmanager
from pathlib import Path
from secrets import compare_digest
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.models import ROOT, configured_path
from src.preprocessing import MAX_UPLOAD
from studyflow import research, study
from studyflow.jobs import BusyError, Jobs
from studyflow.library import Library


class SummarySettings(BaseModel):
    model: Literal["lead", "textrank", "bart", "t5", "zero"] = "lead"
    k: int = Field(default=3, ge=1, le=20)
    second_stage: bool = False


ConceptMethod = Literal["lexical", "entities", "nouns", "keybert"]


class ConceptSettings(BaseModel):
    method: ConceptMethod = "lexical"
    limit: int = Field(default=10, ge=1, le=30)


class QuestionSettings(BaseModel):
    method: Literal["cloze", "questions"] = "cloze"
    source_method: ConceptMethod | None = None
    limit: int = Field(default=10, ge=1, le=30)


class VerificationSettings(BaseModel):
    mode: Literal["exact", "exact_or_f1"] = "exact_or_f1"
    min_f1: float = Field(default=0.8, ge=0, le=1)
    min_confidence: float = Field(default=0, ge=0, le=1)
    remove_articles: bool = True


class StudyOptions(BaseModel):
    summary: SummarySettings | None = None
    concepts: ConceptSettings | None = None
    questions: QuestionSettings | None = None
    verify: VerificationSettings | None = None


class Rename(BaseModel):
    name: str = Field(min_length=1, max_length=200, pattern=r"\S")


class GradeRequest(BaseModel):
    question_id: str
    answer: str = Field(min_length=1, max_length=4000, pattern=r"\S")


class Activity(BaseModel):
    kind: Literal["flashcards", "quiz"]
    attempt: UUID


def create_app(library_path=None, results_path=None):
    library = Library(library_path or configured_path("STUDYFLOW_LIBRARY_PATH", ".runtime/studyflow/library.sqlite3"))
    results = results_path or configured_path("STUDY_RESULTS_DIR", "results")
    proxy_token = os.environ.get("STUDYFLOW_PROXY_TOKEN", "").strip().encode()
    local_hosts = ["localhost", "127.0.0.1"]
    hosted_hosts = [host.strip() for host in os.environ.get("STUDYFLOW_ALLOWED_HOSTS", "").split(",")
                    if host.strip()]
    hosted = bool(proxy_token or hosted_hosts)
    if hosted and (len(proxy_token) < 32 or not hosted_hosts or any("*" in host for host in hosted_hosts)):
        raise RuntimeError("Hosted StudyFlow requires a proxy token of at least 32 bytes and explicit allowed hosts.")

    @asynccontextmanager
    async def lifespan(app):
        library.initialize()
        app.state.jobs = Jobs()
        try:
            yield
        finally:
            app.state.jobs.close()

    app = FastAPI(title="StudyFlow", lifespan=lifespan, docs_url=None, redoc_url=None,
                  openapi_url="/api/schema")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=hosted_hosts if hosted else local_hosts)

    @app.middleware("http")
    async def protect_api(request: Request, call_next):
        path = request.url.path
        api_request = path == "/api" or path.startswith("/api/")
        if hosted and not api_request and path != "/healthz":
            return JSONResponse({"detail": "This host serves the StudyFlow API."},
                                status_code=404, headers={"Cache-Control": "no-store"})
        if hosted and api_request:
            supplied_token = request.headers.get("X-StudyFlow-Proxy-Token", "").encode()
            if not compare_digest(supplied_token, proxy_token):
                return JSONResponse({"detail": "Access StudyFlow through its protected deployment."},
                                    status_code=403, headers={"Cache-Control": "no-store"})
        if api_request and request.method not in {"GET", "HEAD"}:
            if request.headers.get("X-StudyFlow") != "1":
                return JSONResponse({"detail": "Open StudyFlow to make changes."}, status_code=403)
        response = await call_next(request)
        if hosted and api_request:
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(KeyError)
    async def missing(request, error):
        return JSONResponse({"detail": "The requested item could not be found."}, status_code=404)

    @app.exception_handler(BusyError)
    async def busy(request, error):
        return JSONResponse({"detail": str(error)}, status_code=409)

    @app.exception_handler(ValueError)
    async def invalid(request, error):
        return JSONResponse({"detail": str(error)}, status_code=422)

    @app.get("/healthz", include_in_schema=False)
    def health():
        return {"status": "ok"}

    @app.get("/api/config")
    def configuration():
        return {**study.configuration(), "hosted": hosted}

    @app.get("/api/jobs/active")
    def current_job(request: Request):
        return request.app.state.jobs.active()

    @app.get("/api/jobs/{identifier}")
    def read_job(identifier: str, request: Request):
        return request.app.state.jobs.get(identifier)

    @app.get("/api/documents")
    def documents():
        return library.list()

    def start_ingest(request, filename, data, sample, summary):
        def process(stage, progress):
            record = study.ingest(filename, data, sample, summary, stage, progress)
            library.insert(record)
            return record["id"]

        return request.app.state.jobs.start("upload", None, process, summary["model"] if summary else None)

    @app.post("/api/documents/upload", status_code=202)
    async def upload(request: Request, file: UploadFile = File(), summary: str | None = Form(default=None)):
        filename = file.filename or ""
        if Path(filename).suffix.lower() not in {".pdf", ".pptx", ".txt"}:
            raise ValueError("Choose a PDF, PPTX, or TXT document.")
        data = await file.read(MAX_UPLOAD + 1)
        await file.close()
        if not data or len(data) > MAX_UPLOAD:
            raise ValueError("Choose a nonempty document up to 25 MB.")
        settings = SummarySettings.model_validate_json(summary).model_dump() if summary else None
        return start_ingest(request, filename, data, False, settings)

    @app.post("/api/documents/sample", status_code=202)
    def sample(request: Request, body: StudyOptions):
        path = ROOT / "fixtures" / "study_sample.txt"
        return start_ingest(request, path.name, path.read_bytes(), True,
                            body.summary.model_dump() if body.summary else None)

    @app.get("/api/documents/{identifier}")
    def document(identifier: str):
        return library.get(identifier)

    @app.patch("/api/documents/{identifier}")
    def rename(identifier: str, change: Rename):
        return library.update(identifier, lambda row: row.update(name=change.name.strip()))

    @app.delete("/api/documents/{identifier}", status_code=204)
    def delete(identifier: str, request: Request):
        active = request.app.state.jobs.active()
        if active and active["document_id"] == identifier:
            raise BusyError("This document is processing. Try deleting it when processing finishes.")
        library.delete(identifier)

    @app.post("/api/documents/{identifier}/jobs/{operation}", status_code=202)
    def work(identifier: str, operation: Literal["summary", "concepts", "questions", "verify"],
             body: StudyOptions, request: Request):
        library.get(identifier)
        settings = getattr(body, operation)
        if settings is None:
            raise ValueError("Choose settings for this operation.")
        values = settings.model_dump()
        model_key = "qa" if operation == "verify" else values.get("model") or values.get("method")
        return request.app.state.jobs.start(
            operation, identifier,
            lambda stage, progress: study.run_study(library, identifier, operation, values, stage, progress),
            model_key)

    @app.post("/api/documents/{identifier}/grade")
    def grade(identifier: str, response: GradeRequest):
        return study.grade(library.get(identifier), response.question_id, response.answer)

    @app.post("/api/documents/{identifier}/activity", status_code=204)
    def activity(identifier: str, activity: Activity):
        library.update(identifier, lambda row: study.add_activity(row, activity.kind, activity.attempt.hex))

    @app.get("/api/research/runs")
    def runs():
        files = sorted(results.glob("*/run.json"), key=lambda file: file.stat().st_mtime, reverse=True)
        return [{"id": file.parent.name} for file in files]

    @app.get("/api/research/runs/{name}")
    def run(name: str):
        return research.run_info(research.run_directory(results, name))

    @app.get("/api/research/runs/{name}/outputs")
    def outputs(name: str, dataset: str, task: str, model: str, offset: int = Query(0, ge=0),
                size: int = Query(30, ge=1, le=100)):
        return research.listed_outputs(research.run_directory(results, name), dataset, task, model, offset, size)

    @app.get("/api/research/runs/{name}/outputs/{index}")
    def output(name: str, index: int):
        rows = research.read_run(research.run_directory(results, name))["outputs"]
        if index < 0 or index >= len(rows):
            raise KeyError(index)
        return rows[index]

    @app.get("/api/research/runs/{name}/ratings")
    def ratings(name: str):
        return research.saved_ratings(research.run_directory(results, name))

    @app.post("/api/research/runs/{name}/ratings")
    async def rate(name: str, file: UploadFile = File()):
        data = await file.read(MAX_UPLOAD + 1)
        await file.close()
        if not data or len(data) > MAX_UPLOAD:
            raise ValueError("Choose a completed ratings CSV up to 25 MB.")
        return research.evaluate_ratings(research.run_directory(results, name), data)

    @app.get("/api/research/runs/{name}/files/{filename}")
    def download(name: str, filename: str):
        path = research.run_directory(results, name) / filename
        if filename not in research.DOWNLOAD_FILES or not path.is_file():
            raise KeyError(filename)
        return FileResponse(path, filename=filename, media_type="text/csv")

    dist = ROOT / "web" / "dist"
    app.mount("/assets", StaticFiles(directory=dist / "assets", check_dir=False), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404)
        if path == "studyflow.svg" and (dist / path).is_file():
            return FileResponse(dist / path, media_type="image/svg+xml")
        if not (dist / "index.html").is_file():
            return JSONResponse({"detail": "Build the frontend with npm --prefix web run build."}, status_code=503)
        return FileResponse(dist / "index.html")

    return app


app = create_app()
