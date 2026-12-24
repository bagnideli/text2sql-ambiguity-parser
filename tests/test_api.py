"""HTTP-контракт на изолированной БД. Квантили проверяются на PostgreSQL после Alembic."""

import hashlib
import os
import secrets
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, inspect
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from ambiguity_parser.api.app import create_app
from ambiguity_parser.api.config import DatabaseSettings, Settings
from ambiguity_parser.api.database import Base, Call
from ambiguity_parser.api.security import AUDIENCE, ISSUER
from ambiguity_parser.corpus.export import VisibleInput
from ambiguity_parser.inference.catalog import Artifact, Catalog, ModelSpec
from ambiguity_parser.inference.runtime import Registry

BODY = {
    "query": "  Покажи недавние заказы. ",
    "ddl": "CREATE TABLE orders (id INT",
    "context": ["Учитывай все регионы."],
}
FOUND = {
    "text": "недавние",
    "prefix": "Покажи ",
    "suffix": " заказы",
    "type": "semantic_ambiguity",
    "location_kind": "problem_span",
    "missing_information": None,
}


class Fake:
    """Контролируемый ответ модели для проверки ошибок и передачи полного входа."""

    device = "cpu"

    def __init__(self):
        self.items: list[VisibleInput] = []
        self.output: object = [FOUND]

    def predict(self, item: VisibleInput) -> object:
        self.items.append(item)
        if isinstance(self.output, Exception):
            raise self.output
        return self.output


@pytest.fixture
def settings(tmp_path):
    return Settings(
        postgres_password=SecretStr(secrets.token_hex(18)),
        api_username="operator",
        api_password=SecretStr(secrets.token_hex(18)),
        jwt_secret=SecretStr(secrets.token_hex(32)),
        model_storage=tmp_path,
    )


@pytest.fixture
def fake():
    return Fake()


@pytest.fixture
def registry(settings, fake):
    models = []
    for name in ("first", "second"):
        file = Artifact(
            path="model.bin",
            url="https://example.org/file",
            size=1,
            sha256=hashlib.sha256(b"x").hexdigest(),
        )
        spec = ModelSpec(
            id=name,
            display_name="Demo",
            adapter="demo",
            version="1.2.3",
            description="Модель",
            files=(file,),
        )
        folder = spec.directory(settings.model_storage)
        folder.mkdir(parents=True)
        (folder / file.path).write_bytes(b"x")
        models.append(spec)
    return Registry(
        Catalog(default_model="first", models=tuple(models)),
        settings.model_storage,
        {"demo": lambda _: fake},
    )


@pytest.fixture
def client(settings, registry):
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    Base.metadata.create_all(engine)
    try:
        with TestClient(create_app(settings, engine=engine, registry=registry)) as c:
            yield c
    finally:
        engine.dispose()


def auth(client: TestClient, settings: Settings) -> dict[str, str]:
    response = client.post(
        "/auth/token",
        data={
            "username": settings.api_username,
            "password": settings.api_password.get_secret_value(),
        },
    )
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json()["expires_in"] == settings.jwt_ttl_minutes * 60
    return {"Authorization": "Bearer " + response.json()["access_token"]}


def test_public_routes_and_openapi(client, registry):
    assert client.get("/info").json()["model"]["id"] == "first"
    assert client.get("/health").json()["model"] == "installed"
    assert client.get("/docs").status_code == 200
    assert client.get("/models").json()["models"][0]["device"] is None
    paths = client.get("/openapi.json").json()["paths"]
    assert sum(map(len, paths.values())) == 8
    for op in ("get", "delete"):
        assert paths["/history"][op]["security"]
    assert "security" not in paths["/predict"]["post"]
    assert registry.resolve().status == "installed"


def test_predict_history_and_deletion(client, settings, fake):
    headers = auth(client, settings)
    response = client.post("/predict", json=BODY)
    assert response.json() == [FOUND] and fake.items == [BODY]
    request_id = response.headers["x-request-id"]
    assert UUID(request_id)
    assert response.headers["x-model-id"] == "first"
    assert response.headers["x-model-version"] == "1.2.3"
    assert float(response.headers["x-inference-time-ms"]) >= 0
    assert client.get("/models").json()["models"][0]["device"] == "cpu"
    fake.output = []
    response = client.post("/predict?model=second", json={"query": "заказы", "ddl": "абв"})
    assert response.json() == [] and fake.items[-1]["context"] == []
    assert response.headers["x-model-id"] == "second"
    page = client.get("/history?offset=1&limit=1", headers=headers).json()
    assert page["total"] == 2
    assert page["items"][0]["request_id"] == request_id
    assert page["items"][0]["findings_count"] == 1
    assert client.get("/history?model=second", headers=headers).json()["total"] == 1
    assert not set(Call.__table__.columns.keys()) & {
        "query",
        "ddl",
        "context",
        "prediction",
        "target",
    }
    assert client.delete("/history", headers=headers).json() == {"deleted": 2}
    assert client.get("/history", headers=headers).json()["total"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        {"query": "  "},
        {"query": 1},
        {"ddl": None},
        {"ddl": ""},
        {"extra": "secret"},
        {"context": "secret"},
        {"context": [None]},
        {"context": [" "]},
        {"context": ["x"] * 101},
        {"context": ["x" * 25001, "x" * 25000]},
        {"query": "x" * 2001},
        {"ddl": "x" * 100001},
    ],
    ids=[f"bad-input-{i}" for i in range(12)],
)
def test_bad_input(client, fake, bad):
    response = client.post("/predict", json={**BODY, **bad})
    assert response.status_code == 422
    assert response.json()["error"]["request_id"] == response.headers["x-request-id"]
    assert "secret" not in response.text and not fake.items


def test_body_limit_bad_json_and_unknown_model(client, fake):
    fake.output = []
    assert (
        client.post(
            "/predict", content=b"{", headers={"Content-Type": "application/json"}
        ).status_code
        == 400
    )
    assert client.post("/predict", content=b"x" * (2 * 1024 * 1024 + 1)).status_code == 413
    assert client.post("/predict?model=third", json=BODY).status_code == 404
    assert (
        client.post(
            "/predict",
            json={"query": "q" * 2000, "ddl": "x" * 100000, "context": ["c" * 500] * 100},
        ).status_code
        == 200
    )


def test_unauthorized_expired_and_wrong_audience(client, settings):
    assert (
        client.post("/auth/token", data={"username": "operator", "password": "wrong"}).status_code
        == 401
    )
    now = datetime.now(UTC)
    claims = {
        "sub": "operator",
        "aud": AUDIENCE,
        "iss": ISSUER,
        "iat": now - timedelta(hours=1),
        "exp": now + timedelta(minutes=5),
    }
    key = settings.jwt_secret.get_secret_value()
    invalid = [{}, {"Authorization": "Bearer invalid"}]
    for changes in ({"exp": now - timedelta(seconds=10)}, {"aud": "other"}, {"sub": "someone"}):
        token = jwt.encode({**claims, **changes}, key, algorithm="HS256")
        invalid.append({"Authorization": f"Bearer {token}"})
    for headers in invalid:
        for method in ("GET", "DELETE"):
            r = client.request(method, "/history", headers=headers)
            assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize(
    ("output", "status"),
    [
        ([FOUND, {"bad": "x"}], 502),
        ([{**FOUND, "text": "absent"}], 502),
        ([{**FOUND, "missing_information": "запрещено"}], 502),
        (MemoryError(), 503),
        (ValueError("private"), 500),
    ],
)
def test_model_errors_are_explicit_and_recorded(client, settings, fake, output, status):
    fake.output = output
    response = client.post("/predict", json=BODY)
    assert response.status_code == status and "private" not in response.text
    call = client.get("/history", headers=auth(client, settings)).json()["items"][0]
    assert call["error_code"] == response.json()["error"]["code"]
    assert call["findings_count"] is None and call["inference_ms"] is None


def test_missing_installation_and_missing_migration(client, settings, registry):
    (registry.resolve().directory / "model.bin").unlink()
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=BODY).json()["error"]["code"] == "model_not_installed"
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    with TestClient(create_app(settings, registry=registry, engine=engine)) as c:
        assert c.get("/health").json()["error"]["code"] == "database_unavailable"
    engine.dispose()


def test_postgres_migration_stats_and_jwt(settings, registry):
    """Запуск только с явно включённой отдельной БД, подготовленной в CI."""
    if os.getenv("RUN_POSTGRES_TESTS") != "1":
        pytest.skip("Нужен изолированный экземпляр PostgreSQL.")
    config = DatabaseSettings()
    assert config.postgres_db == "parser_test"
    engine = create_engine(config.url)
    try:
        assert "alembic_version" in inspect(engine).get_table_names()
        with TestClient(create_app(settings, engine=engine, registry=registry)) as c:
            assert c.get("/health").status_code == 200
            empty = c.get("/stats").json()
            assert empty["total"] == 0 and empty["p50_ms"] is None
            with Session(engine) as session, session.begin():
                for index, value in enumerate([10, 20, 30, 40]):
                    session.add(
                        Call(
                            request_id=uuid4(),
                            model_id="first",
                            model_version="1.2.3",
                            created_at=datetime.now(UTC),
                            status_code=200 if index else 500,
                            response_ms=value,
                        )
                    )
            stats = c.get("/stats").json()
            assert stats["successful"] == 3 and stats["failed"] == 1
            assert stats["p50_ms"] == 25 and stats["p95_ms"] == pytest.approx(38.5)
            assert c.post("/predict", json=BODY).status_code == 200
            assert c.delete("/history", headers=auth(c, settings)).json() == {"deleted": 5}
    finally:
        engine.dispose()
