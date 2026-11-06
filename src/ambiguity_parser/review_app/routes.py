"""HTTP-контракты и ответы приложения; изменения делегируются общей логике корпуса.

Маршруты разбирают запросы и формируют представление. Проверки допустимости
редакций, импорта и ревью выполняет CorpusService, общий с программными скриптами.
"""

import json
from collections import Counter
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import Field

from ambiguity_parser.corpus.export import assemble_input, export_examples
from ambiguity_parser.corpus.models import (
    ISSUE_LABELS,
    STATUS_LABELS,
    Corpus,
    Model,
    Record,
    Review,
)
from ambiguity_parser.corpus.paths import rule_filename
from ambiguity_parser.corpus.service import ensure_valid
from ambiguity_parser.corpus.source_refs import locate
from ambiguity_parser.corpus.validation import validate

router = APIRouter(prefix="/api")


class Expected(Model):
    """Отпечаток состояния, на котором основано действие; это не токен авторизации."""

    expected: str


class SaveRecord(Expected):
    """Новая полная редакция и, при необходимости, решение ревью в том же сохранении."""

    record: Record
    review: Review | None = None


class ReviewRecord(Expected):
    """Проверка конкретной текущей редакции без изменения её содержимого."""

    record_id: int
    revision: int
    review: Review


class ChangeStatus(Expected):
    """Смена готовности; статусы решений устанавливаются только через ревью."""

    record_id: int
    revision: int
    status: Literal["draft", "ready_for_review"]


class SaveRegistry(Expected):
    kind: Literal["families", "schemas", "sources"]
    value: dict


class ImportBatch(Expected):
    """Партия новых сущностей; по умолчанию запрашивается проверка без записи."""

    batch: Corpus
    preview: bool = True


class PublishRules(Expected):
    version: str
    content: str = Field(min_length=1)


def snapshot(request: Request) -> dict:
    """Собрать состояние для интерфейса, включая историю, текущие записи и диагностику.

    revisions считает все редакции. Статусы, классы, clear и unfinished относятся
    только к последним редакциям; [] и null учитываются раздельно.
    """
    store = request.app.state.service.store
    corpus, token = store.read()
    latest = corpus.latest()
    diagnostics = validate(corpus, store.paths)
    return {
        "token": token,
        "corpus": corpus.model_dump(),
        "latest": [r.model_dump() for r in latest],
        "diagnostics": [d.model_dump() for d in diagnostics],
        "labels": {"statuses": STATUS_LABELS, "types": ISSUE_LABELS},
        "rules": sorted(path.stem for path in store.paths.rules.glob("*.md")),
        "stats": {
            "records": len(latest),
            "revisions": len(corpus.records),
            "families": len(corpus.families),
            "schemas": len(corpus.schemas),
            "statuses": dict(Counter(r.metadata.status for r in latest)),
            "classes": dict(Counter(t for r in latest for f in r.target or [] for t in f.types)),
            "clear": sum(r.target == [] for r in latest),
            "unfinished": sum(r.target is None for r in latest),
        },
        "initialized": (store.paths.corpus / "sources.json").exists(),
    }


@router.get("/state")
def state(request: Request) -> dict:
    return snapshot(request)


@router.post("/initialize")
def initialize(body: Expected, request: Request) -> dict:
    request.app.state.service.initialize(body.expected)
    return snapshot(request)


@router.post("/records")
def save_record(body: SaveRecord, request: Request) -> dict:
    request.app.state.service.save_record(body.record, body.expected, body.review)
    return snapshot(request)


@router.post("/review")
def review_record(body: ReviewRecord, request: Request) -> dict:
    request.app.state.service.review(body.record_id, body.revision, body.review, body.expected)
    return snapshot(request)


@router.post("/status")
def change_status(body: ChangeStatus, request: Request) -> dict:
    request.app.state.service.set_status(body.record_id, body.revision, body.status, body.expected)
    return snapshot(request)


@router.post("/registries")
def save_registry(body: SaveRegistry, request: Request) -> dict:
    request.app.state.service.save_registry(body.kind, body.value, body.expected)
    return snapshot(request)


@router.get("/rules/{version}")
def read_rules(version: str, request: Request) -> dict:
    """Прочитать выпуск из общей папки правил проекта без создания копии в data."""
    path = request.app.state.service.store.paths.rules / rule_filename(version)
    if not path.is_file():
        raise HTTPException(404, "Версия правил не найдена.")
    return {"version": version, "content": path.read_text("utf-8")}


@router.post("/rules")
def publish_rules(body: PublishRules, request: Request) -> dict:
    request.app.state.service.publish_rules(body.version, body.content, body.expected)
    return snapshot(request)


@router.post("/import")
def import_batch(body: ImportBatch, request: Request) -> dict:
    """Вернуть план добавлений и диагностику либо применить проверенную партию."""
    diagnostics = request.app.state.service.import_batch(
        body.batch, body.expected, preview=body.preview
    )
    if body.preview:
        return {
            "diagnostics": [d.model_dump() for d in diagnostics],
            "counts": {
                "records": len(body.batch.records),
                "families": len(body.batch.families),
                "schemas": len(body.batch.schemas),
                "sources": len(body.batch.sources.sources),
            },
        }
    return snapshot(request)


@router.get("/validation")
def validation(request: Request, deep: bool = False) -> dict:
    """Проверить согласованное состояние; deep включает чтение исходников и их хешей."""
    store = request.app.state.service.store
    with store.locked():
        diagnostics = validate(store.load(), store.paths, deep=deep)
    return {"diagnostics": [d.model_dump() for d in diagnostics], "deep": deep}


@router.get("/records/{record_id}/input")
def record_input(record_id: int, request: Request) -> dict:
    """Показать фактический вход текущей записи с полным описанием БД."""
    corpus, _ = request.app.state.service.store.read()
    record = next((r for r in corpus.latest() if r.record_id == record_id), None)
    if record is None:
        raise HTTPException(404, "Запись не найдена.")
    return assemble_input(record, corpus)


@router.get("/families/{family_id}/references/{ref_id}")
def source_reference(family_id: int, ref_id: int, request: Request) -> dict:
    """Разрешить локальную ссылку семейства и прочитать исходную запись без её изменения."""
    store = request.app.state.service.store
    corpus, _ = store.read()
    family = next((f for f in corpus.families if f.family_id == family_id), None)
    reference = (
        next((ref for ref in family.references if ref.ref_id == ref_id), None) if family else None
    )
    if reference is None:
        raise HTTPException(404, "Ссылка семейства не найдена.")
    source = next((s for s in corpus.sources.sources if s.source_id == reference.source_id), None)
    if source is None:
        raise HTTPException(404, "Версия источника не найдена.")
    try:
        row = locate(store.paths.project, source, reference)
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError(
            "Локатор не разрешается в исходном файле. Проверьте путь и структуру JSON."
        ) from exc
    return {"source": source.model_dump(), "reference": reference.model_dump(), "row": row}


@router.get("/export")
def export(request: Request, human_only: bool = False) -> Response:
    """Проверить корпус и скачать модельный JSONL без служебных полей и разбиения на split."""
    store = request.app.state.service.store
    with store.locked():
        corpus = store.load()
        ensure_valid(corpus, store)
        examples = export_examples(corpus, human_only=human_only)
    text = "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples)
    return Response(
        text,
        media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="model-examples.jsonl"'},
    )


@router.get("/backup")
def download_backup(request: Request) -> Response:
    """Скачать все редакции, реестры и тексты правил в одном JSON-файле.

    Исходные датасеты, код приложения и окружение в эту копию не включаются.
    """
    store = request.app.state.service.store
    corpus, _ = store.read()
    rules = {path.stem: path.read_text("utf-8") for path in store.paths.rules.glob("*.md")}
    content = {
        "corpus": corpus.model_dump(),
        "rules": rules,
        "created_at": datetime.now().astimezone().isoformat(),
    }
    return Response(
        json.dumps(content, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="corpus-backup.json"'},
    )
