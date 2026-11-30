"""Exercise the web API through the actual extraction and verification pipeline."""

import time
from uuid import uuid4

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient

from src.models import ROOT
from studyflow import study
from studyflow.api import create_app

HEADERS = {"X-StudyFlow": "1"}


def finish(client, response, headers=None):
    assert response.status_code == 202, response.text
    job = response.json()
    deadline = time.monotonic() + 20
    while job["status"] in {"running", "queued"} and time.monotonic() < deadline:
        time.sleep(.025)
        status = client.get("/api/jobs/" + job["id"], headers=headers)
        assert status.status_code == 200, status.text
        job = status.json()
    assert job["status"] == "done", job
    return job["document_id"]


def test_upload_study_grade_and_library_persistence(tmp_path, monkeypatch):
    monkeypatch.setenv("STUDY_DEVICE", "cpu")
    app = create_app(tmp_path / "library.sqlite3", tmp_path / "results")
    with TestClient(app, base_url="http://localhost") as client:
        assert client.get("/api/documents").json() == []
        assert client.post("/api/documents/sample", json={}).status_code == 403
        assert client.get("/api/documents", headers={"Host": "external.example"}).status_code == 400
        sample = ROOT / "fixtures" / "study_sample.txt"
        response = client.post("/api/documents/upload", headers=HEADERS, files={"file": (sample.name, sample.read_bytes())},
                               data={"summary": '{"model":"textrank","k":1}'})
        identifier = finish(client, response)
        path = "/api/documents/" + identifier
        initial = client.get(path).json()
        assert initial["units"][0]["reference"] == "Paragraph 1"
        assert initial["summaries"]["textrank"]["summary_words"] < initial["word_count"]
        assert initial["summaries"]["textrank"]["settings"]["k"] == 1
        assert client.post(path + "/jobs/questions", headers=HEADERS, json={"questions": {"limit": 31}}).status_code == 422
        for operation, options in (("concepts", {"limit": 20}), ("questions", {"limit": 10})):
            finish(client, client.post(path + "/jobs/" + operation, headers=HEADERS, json={operation: options}))
        matching = client.get(path).json()["questions"][0]

        def infer(question, context, **settings):
            answer = matching["expected"]
            incomplete = matching["text"].removeprefix("Fill in the blank: ")
            start = context.find(answer) if incomplete in question else -1
            return {"start": max(0, start), "end": start + len(answer) if start >= 0 else 0, "score": .9}

        monkeypatch.setattr(study, "load_qa", lambda: infer)
        finish(client, client.post(path + "/jobs/verify", headers=HEADERS, json={"verify": {}}))
        record = client.get(path).json()
        assert record["concepts"]["lexical"]
        assert any(item["status"] == "Rejected" for item in record["verification"].values())
        assert record["verification"][matching["identity"]]["status"] == "Verified"
        grade = client.post(path + "/grade", headers=HEADERS, json={"question_id": matching["identity"],
                                                                  "answer": "The " + matching["expected"] + "."})
        assert grade.json() == {"correct": True, "exact": True, "f1": 1.0}
        attempt = {"kind": "quiz", "attempt": uuid4().hex}
        for _ in range(2):
            assert client.post(path + "/activity", headers=HEADERS, json=attempt).status_code == 204
        assert client.patch(path, headers=HEADERS, json={"name": "Review notes"}).status_code == 200

    with TestClient(create_app(tmp_path / "library.sqlite3"), base_url="http://localhost") as restarted:
        [row] = restarted.get("/api/documents").json()
        assert row["name"] == "Review notes"
        assert row["counts"]["quiz_sessions"] == 1
        assert restarted.delete(path, headers=HEADERS).status_code == 204
        assert restarted.get(path).status_code == 404


def test_saved_benchmarks_and_rating_aggregation(tmp_path):
    from src.records import write_json

    path = tmp_path / "results" / "pilot"
    output = {"task": "summary", "dataset": "openstax", "model": "Lead-k", "id": "reference-id",
              "output": "A summary.", "source": "The source.", "reference": "A reference."}
    write_json(path / "run.json", {"metrics": [{"rougeL": .5}], "outputs": [output]})
    write_json(path / "human_key.json", {"review-1": {k: output[k] for k in ("task", "model", "id", "dataset")}})
    (path / "human_forms.csv").write_text("rating_id\nreview-1\n", encoding="utf-8")

    with TestClient(create_app(tmp_path / "library.sqlite3", path.parent), base_url="http://localhost") as client:
        base = "/api/research/runs"
        assert client.get(base).json() == [{"id": "pilot"}]
        run = client.get(base + "/pilot").json()
        assert run["output_count"] == 1 and run["rating_form"] and "outputs" not in run
        options = {"task": "summary", "dataset": "openstax", "model": "Lead-k"}
        assert client.get(base + "/pilot/outputs", params=options).json()["rows"][0]["index"] == 0
        assert client.get(base + "/pilot/outputs/0").json() == output
        assert client.get(base + "/pilot/outputs/-1").status_code == 404
        assert client.get(base + "/pilot/files/human_key.json").status_code == 404
        result = client.post(base + "/pilot/ratings", headers=HEADERS,
                             files={"file": ("reviews.csv", b"rating_id,reviewer_code,faithfulness,coverage,readability\n"
                                                             b"review-1,anonymous,4,5,3\n")})
        assert result.json()[0]["faithfulness"] == 4


def test_hosted_api_requires_proxy_credentials_for_reads_and_writes(tmp_path, monkeypatch):
    token = "a" * 40
    monkeypatch.setenv("STUDYFLOW_PROXY_TOKEN", token)
    monkeypatch.setenv("STUDYFLOW_ALLOWED_HOSTS", "study-api.example.com")
    monkeypatch.setenv("STUDY_DEVICE", "cpu")
    app = create_app(tmp_path / "library.sqlite3", tmp_path / "results")
    api_host = "https://study-api.example.com"
    proxy = {"X-StudyFlow-Proxy-Token": token}
    with TestClient(app, base_url=api_host) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        assert client.get("/").status_code == 404
        assert client.get("/library", headers=proxy).status_code == 404
        for url in ("/api/config", "/api/documents", "/api/schema"):
            assert client.get(url).status_code == 403
            assert client.get(url, headers={"X-StudyFlow-Proxy-Token": "invalid"}).status_code == 403
        status = client.get("/api/config", headers=proxy)
        assert status.json()["hosted"] is True
        assert status.headers["Cache-Control"] == "no-store"
        assert client.get("/api/documents", headers=proxy).json() == []
        assert client.get("/api/documents", headers={**proxy, "Host": "external.example"}).status_code == 400
        assert client.post("/api/documents/sample", headers=proxy, json={}).status_code == 403
        assert client.post("/api/documents/sample", headers=HEADERS, json={}).status_code == 403
        identifier = finish(client, client.post("/api/documents/sample", headers={**HEADERS, **proxy}, json={}), proxy)
        assert client.get("/api/documents/" + identifier, headers=proxy).json()["sample"] is True

    monkeypatch.setenv("STUDYFLOW_ALLOWED_HOSTS", "*")
    with pytest.raises(RuntimeError, match="explicit allowed hosts"):
        create_app(tmp_path / "library.sqlite3")
    monkeypatch.setenv("STUDYFLOW_ALLOWED_HOSTS", "study-api.example.com")
    monkeypatch.delenv("STUDYFLOW_PROXY_TOKEN")
    with pytest.raises(RuntimeError, match="proxy token"):
        create_app(tmp_path / "library.sqlite3")
