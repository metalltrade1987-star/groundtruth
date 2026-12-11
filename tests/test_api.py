"""Тесты API: ingest / query / traces / eval / health / дашборд."""
import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from groundtruth.app import create_app  # noqa: E402

from conftest import DOCS  # noqa: E402


def make_client(settings):
    return TestClient(create_app(settings))


def test_health_and_dashboard(settings):
    client = make_client(settings)
    h = client.get("/health").json()
    assert h["status"] == "ok"
    assert "GroundTruth" in client.get("/").text


def test_ingest_query_trace_eval(settings):
    client = make_client(settings)
    r = client.post("/ingest", json={"path": str(DOCS / "ventspec.md")})
    assert r.json()["chunks"] >= 1
    r = client.post("/ingest", json={"path": str(DOCS / "notes.md")})
    assert r.json()["chunks"] >= 1

    r = client.post("/query", json={"question": "Сколько клапанов воздушных 245645-002?"})
    body = r.json()
    assert body["answer"]["citations"]
    assert body["answer"]["sources"]
    trace_id = body["trace_id"]

    traces = client.get("/traces").json()
    assert any(t["id"] == trace_id for t in traces)

    ev = client.post("/eval").json()
    assert ev["n"] == 6
    assert ev["retrieval_recall"] >= 0.9
    latest = client.get("/eval/latest").json()
    assert latest["n"] == 6


def test_pdf_ingest(settings):
    client = make_client(settings)
    r = client.post("/ingest", json={"path": str(DOCS / "demo_spec.pdf")})
    assert r.json()["chunks"] >= 1
    r = client.post("/query", json={"question": "клапан воздушный 245645"})
    assert r.json()["answer"]["sources"]
