"""HTTP-контракты приложения поверх реального сервиса и временных файлов корпуса."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ambiguity_parser.review_app.app import create_app


@pytest.fixture
def client(service):
    """Клиент локального приложения с токеном текущего процесса для изменяющих запросов."""
    app = create_app(service.store.paths.project, service.store.paths.corpus)
    with TestClient(app) as client:
        client.headers["X-Corpus-Token"] = app.state.csrf_token
        yield client


def test_clean_clone_empty_state_and_resources(tmp_path, project_rules):
    """Страница и ресурсы доступны до инициализации; открытие не создаёт записи корпуса."""
    with TestClient(create_app(tmp_path, Path("data/interim"))) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/quotes.js").status_code == 200
        assert client.get("/static/identities.js").status_code == 200
        state = client.get("/api/state").json()
        assert state["latest"] == []
        assert state["initialized"] is False
        assert state["rules"] == ["0.1"]
        assert client.get("/api/rules/0.1").status_code == 200
        assert not (tmp_path / "data" / "interim" / "records.jsonl").exists()


def test_http_save_validation_review_history_and_export(client, record):
    """Проверить путь записи через HTTP от подготовки до принятия и модельного экспорта."""
    state = client.get("/api/state").json()
    response = client.post(
        "/api/records", json={"expected": state["token"], "record": record.model_dump()}
    )
    assert response.status_code == 200
    state = response.json()
    response = client.post(
        "/api/review",
        json={
            "expected": state["token"],
            "record_id": 1,
            "revision": 1,
            "review": {
                "reviewer": "QA human",
                "reviewer_type": "human",
                "reviewed_at": "2026-11-03T12:00:00+03:00",
                "decision": "approved",
                "comment": "Проверено",
            },
        },
    )
    assert response.status_code == 200
    assert response.json()["latest"][0]["metadata"]["status"] == "approved"
    exported = client.get("/api/export").text
    assert "недавние" in exported
    assert "metadata" not in exported
    assert "reviewer" not in exported
    assert client.get("/api/backup").json()["rules"]["0.1"]


def test_http_conflict_and_incomplete_answer(client, record):
    """API различает незавершённую разметку (422) и устаревшее состояние клиента (409)."""
    state = client.get("/api/state").json()
    record.target = None
    record.metadata.annotation_notes.items = []
    response = client.post(
        "/api/records", json={"expected": state["token"], "record": record.model_dump()}
    )
    assert response.status_code == 422
    assert any(d["code"] == "unfinished_target" for d in response.json()["diagnostics"])
    assert client.post("/api/initialize", json={"expected": "stale"}).status_code == 409


def test_cross_site_writes_denied(client):
    """Изменяющий запрос требует токен страницы и не допускает сторонний Origin."""
    token = client.get("/api/state").json()["token"]
    assert (
        client.post(
            "/api/initialize", json={"expected": token}, headers={"Origin": "https://other.example"}
        ).status_code
        == 403
    )
    client.headers.pop("X-Corpus-Token")
    assert client.post("/api/initialize", json={"expected": token}).status_code == 403


def test_unknown_fields_are_not_silently_discarded(client, record):
    """Устаревшие или ошибочные поля контракта должны вызывать отказ, а не игнорироваться."""
    state = client.get("/api/state").json()
    payload = record.model_dump()
    payload["metadata"]["database"] = {"schema_id": "test_1"}
    response = client.post("/api/records", json={"expected": state["token"], "record": payload})
    assert response.status_code == 422


def test_api_schema_generated(client):
    """Строгие модели запросов совместимы с генерацией описания OpenAPI."""
    assert client.get("/openapi.json").status_code == 200


def test_published_rules_saved_in_project_docs(client, service):
    """Новый выпуск читается и включается в копию из единственного каталога docs."""
    before = client.get("/api/state").json()
    response = client.post(
        "/api/rules",
        json={"expected": before["token"], "version": "0.2", "content": "# Новый полный выпуск\n"},
    )
    assert response.status_code == 200
    assert response.json()["rules"] == ["0.1", "0.2"]
    path = service.store.paths.project / "docs/annotation_rules/0.2.md"
    assert path.read_text("utf-8") == "# Новый полный выпуск\n"
    assert client.get("/api/rules/0.2").json()["content"] == "# Новый полный выпуск\n"
    assert client.get("/api/backup").json()["rules"]["0.2"] == "# Новый полный выпуск\n"
    assert not (service.store.paths.project / "data/annotation_rules").exists()
