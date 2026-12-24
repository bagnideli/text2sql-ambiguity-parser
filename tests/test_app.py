"""HTTP-контракты приложения поверх реального сервиса и временных файлов корпуса."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ambiguity_parser.corpus.models import (
    HistoricalContext,
    HistoricalRecordInput,
    HistoricalSchema,
    Review,
)
from ambiguity_parser.review_app.app import create_app


@pytest.fixture
def client(service):
    """Вернуть TestClient для временного корпуса из service.

    Клиент добавляет заголовок X-Corpus-Token с токеном экземпляра FastAPI,
    поэтому тесты могут выполнять разрешённые операции записи.
    """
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
    assert response.json()["latest"][0]["target"][0]["type"] == "semantic_ambiguity"
    [example] = map(json.loads, exported.splitlines())
    [finding] = example["target"]
    assert finding["type"] == "semantic_ambiguity"
    assert "types" not in finding
    assert "metadata" not in exported
    assert "reviewer" not in exported
    assert client.get("/api/backup").json()["rules"]["0.1"]


def test_http_schema_replacement_in_editor_and_import(client, record):
    """Проверить замену схемы в редакторе и при импорте на уровне HTTP.

    Сначала текущая редакция должна перейти на новую схему. Историческая
    сохраняет прежнюю, а импорт со старой схемой возвращает диагностику.
    """

    def post(path, **body):
        """Отправить тестовую команду с актуальным отпечатком из /api/state."""
        token = client.get("/api/state").json()["token"]
        return client.post(f"/api/{path}", json={"expected": token, **body})

    state = client.get("/api/state").json()
    original = state["corpus"]["schemas"][0]
    replacement = {
        **original,
        "schema_id": "test_2",
        "ddl": original["ddl"] + "\n-- Исходная пометка схемы.",
    }
    assert post("registries", kind="schemas", value=replacement).status_code == 200
    assert post("records", record=record.model_dump()).status_code == 200
    retired = {**original, "superseded_by": "test_2"}
    blocked = post("registries", kind="schemas", value=retired)
    assert blocked.status_code == 422
    assert blocked.json()["diagnostics"][0]["code"] == "schema_superseded"

    record.revision = 2
    record.input.schema_id = "test_2"
    assert post("records", record=record.model_dump()).status_code == 200
    saved = post("registries", kind="schemas", value=retired)
    assert saved.status_code == 200
    corpus = saved.json()["corpus"]
    assert corpus["schemas"] == [retired, replacement]
    assert corpus["records"][0]["input"]["schema_id"] == "test_1"
    assert client.get("/api/validation").json()["diagnostics"] == []
    model_input = client.get("/api/records/1/input").json()
    assert model_input == {"query": record.input.query, "ddl": replacement["ddl"], "context": []}

    record.record_id = 2
    record.revision = 1
    record.input.schema_id = "test_1"
    attempted = post("records", record=record.model_dump())
    assert attempted.status_code == 422
    assert attempted.json()["diagnostics"][0]["code"] == "schema_superseded"
    revised = record.model_copy(deep=True)
    revised.revision = 2
    revised.input.schema_id = "test_2"
    revised.input.context = ["Контекст отдельного варианта."]
    batch = {"records": [record.model_dump(), revised.model_dump()]}
    preview = post("import", batch=batch, preview=True)
    assert preview.status_code == 200
    diagnostic = preview.json()["diagnostics"][0]
    assert diagnostic["code"] == "schema_superseded"
    assert "«test_1»" in diagnostic["message"]
    assert "«test_2»" in diagnostic["message"]
    assert post("import", batch=batch, preview=False).status_code == 422
    assert client.get("/api/state").json()["corpus"] == corpus


def test_http_import_rejects_new_schema_in_historical_format(client):
    """Даже без записей в партии импорт принимает схемы только с полем ddl."""
    state = client.get("/api/state").json()
    batch = {"schemas": [{"schema_id": "previous_format", "database": "Описание БД."}]}
    preview = client.post(
        "/api/import", json={"expected": state["token"], "batch": batch, "preview": True}
    )
    assert preview.status_code == 200
    assert [item["code"] for item in preview.json()["diagnostics"]] == ["historical_schema"]
    applied = client.post(
        "/api/import", json={"expected": state["token"], "batch": batch, "preview": False}
    )
    assert applied.status_code == 422
    assert client.get("/api/state").json()["token"] == state["token"]


def test_http_shows_approval_of_historical_input_without_exporting_it(client, service, record):
    """Отметка прежнего принятия ссылается на архив, новый вход ждёт ревью."""
    archived = record.model_copy(deep=True)
    archived.input = HistoricalRecordInput(
        query=record.input.query,
        context=HistoricalContext(schema_id="old_schema", business="Правило", additional=[]),
    )
    archived.metadata.status = "approved"
    archived.metadata.reviews = [
        Review(
            reviewer="Вячеслав",
            reviewer_type="human",
            reviewed_at="2026-12-01T10:00:00+03:00",
            decision="approved",
            comment="Проверено",
        )
    ]
    record.revision = 2
    record.input.context = ["Правило"]
    with service.store.locked():
        corpus = service.store.load()
        corpus.schemas.append(
            HistoricalSchema(
                schema_id="old_schema",
                database="Прежнее описание БД.\n" + corpus.schemas[0].ddl,
                superseded_by="test_1",
            )
        )
        corpus.records.extend((archived, record))
        service.store.commit(corpus)

    state = client.get("/api/state").json()
    assert state["approvals_before_context_migration"] == {"1": 1}
    assert state["corpus"]["records"][0] == archived.model_dump()
    assert state["latest"][0]["metadata"]["status"] == "ready_for_review"
    assert state["diagnostics"] == []
    assert client.get("/api/records/1/input").json()["context"] == ["Правило"]
    assert client.get("/api/export").text == ""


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
