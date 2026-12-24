"""HTTP API приложения подготовки корпуса под префиксом /api.

Маршруты принимают строго типизированные запросы и возвращают состояние,
диагностику или файлы выгрузки. Предметные проверки изменений выполняет
CorpusService.
"""

import json
from collections import Counter
from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from pydantic import Field

from ambiguity_parser.corpus.export import (
    HistoricalVisibleInput,
    VisibleInput,
    assemble_input,
    export_examples,
)
from ambiguity_parser.corpus.models import (
    ISSUE_LABELS,
    STATUS_LABELS,
    Corpus,
    Model,
    Record,
    Review,
    Schema,
)
from ambiguity_parser.corpus.paths import rule_filename
from ambiguity_parser.corpus.service import ensure_valid
from ambiguity_parser.corpus.source_refs import locate
from ambiguity_parser.corpus.splits.models import Reviewer, Selection
from ambiguity_parser.corpus.splits.service import export_selection, inspect_splits
from ambiguity_parser.corpus.splits.storage import read_plan
from ambiguity_parser.corpus.validation import validate

router = APIRouter(prefix="/api")


class Expected(Model):
    """Общее поле изменяющей команды.

    expected передаёт отпечаток token из последнего снимка состояния.
    Токен страницы для допуска операции записи передаётся отдельно
    в заголовке X-Corpus-Token.
    """

    expected: str


class SaveRecord(Expected):
    """Команда создания или сохранения полной редакции Record.

    record содержит новое содержимое, координатную разметку и метаданные.
    Необязательный review сохраняется одной операцией вместе с новой редакцией.
    """

    record: Record
    review: Review | None = None


class ReviewRecord(Expected):
    """Команда добавить review к текущей редакции по record_id и revision.

    Решение дополняет историю проверки и меняет статус этой редакции.
    """

    record_id: int
    revision: int
    review: Review


class ChangeStatus(Expected):
    """Команда изменить готовность текущей редакции.

    record_id и revision указывают на редактируемую запись. status принимает
    draft или ready_for_review. Решение проверяющего передаётся через ReviewRecord.
    """

    record_id: int
    revision: int
    status: Literal["draft", "ready_for_review"]


class SaveRegistry(Expected):
    """Команда сохранить один элемент реестра.

    kind выбирает families, schemas или sources. value содержит поля Family,
    Schema или Source соответственно.
    """

    kind: Literal["families", "schemas", "sources"]
    value: dict


class ImportBatch(Expected):
    """Команда проверки или применения подготовленной партии.

    batch имеет структуру Corpus с добавляемыми редакциями и элементами
    реестров. По умолчанию preview=True запрашивает диагностику и счётчики
    без записи.
    """

    batch: Corpus
    preview: bool = True


class PublishRules(Expected):
    """Команда публикации отдельного выпуска правил.

    version задаёт номер выпуска, content содержит непустой текст Markdown.
    """

    version: str
    content: str = Field(min_length=1)


def snapshot(request: Request) -> dict:
    """Вернуть JSON-совместимое состояние редактора для текущего request.

    Берёт корпус и отпечаток из сервиса приложения, добавляет latest,
    диагностику, справочники подписей, версии правил и статистику. Число
    revisions учитывает историю, а классы и статусы — только последние
    редакции. Корректное отсутствие находок [] и незавершённое null
    считаются отдельно.
    """
    store = request.app.state.service.store
    corpus, token = store.read()
    latest = corpus.latest()
    used_ids = {r.input.schema_id for r in latest}
    active = [s for s in corpus.schemas if isinstance(s, Schema) and not s.superseded_by]
    diagnostics = validate(corpus, store.paths)
    return {
        "token": token,
        "corpus": corpus.model_dump(),
        "latest": [r.model_dump() for r in latest],
        "diagnostics": [d.model_dump() for d in diagnostics],
        "approvals_before_context_migration": corpus.approvals_before_context_migration(),
        "labels": {
            "statuses": STATUS_LABELS,
            "types": ISSUE_LABELS,
        },
        "rules": sorted(path.stem for path in store.paths.rules.glob("*.md")),
        "stats": {
            "records": len(latest),
            "revisions": len(corpus.records),
            "families": len(corpus.families),
            "schemas": len(corpus.schemas),
            "active_schemas": len(active),
            "historical_schemas": sum(bool(s.superseded_by) for s in corpus.schemas),
            "unique_ddl": len({s.ddl for s in active if s.schema_id in used_ids}),
            "statuses": dict(Counter(r.metadata.status for r in latest)),
            "classes": dict(Counter(f.type for r in latest for f in r.target or [])),
            "clear": sum(r.target == [] for r in latest),
            "unfinished": sum(r.target is None for r in latest),
        },
        "initialized": (store.paths.corpus / "sources.json").exists(),
    }


@router.get("/state")
def state(request: Request) -> dict:
    """Вернуть текущее состояние редактора с отпечатком для последующих команд."""
    return snapshot(request)


@router.post("/initialize")
def initialize(body: Expected, request: Request) -> dict:
    """Инициализировать хранилище по отпечатку из body и вернуть снимок."""
    request.app.state.service.initialize(body.expected)
    return snapshot(request)


@router.post("/records")
def save_record(body: SaveRecord, request: Request) -> dict:
    """Сохранить полную редакцию из body и вернуть обновлённое состояние.

    body может включать решение ревью для сохраняемой редакции.
    """
    request.app.state.service.save_record(body.record, body.expected, body.review)
    return snapshot(request)


@router.post("/review")
def review_record(body: ReviewRecord, request: Request) -> dict:
    """Добавить решение к указанной в body редакции и вернуть актуальный снимок."""
    request.app.state.service.review(body.record_id, body.revision, body.review, body.expected)
    return snapshot(request)


@router.post("/status")
def change_status(body: ChangeStatus, request: Request) -> dict:
    """Записать готовность редакции из body и вернуть актуальный снимок."""
    request.app.state.service.set_status(body.record_id, body.revision, body.status, body.expected)
    return snapshot(request)


@router.post("/registries")
def save_registry(body: SaveRegistry, request: Request) -> dict:
    """Сохранить элемент реестра из body и вернуть актуальный снимок."""
    request.app.state.service.save_registry(body.kind, body.value, body.expected)
    return snapshot(request)


@router.get("/rules/{version}")
def read_rules(version: str, request: Request) -> dict:
    """Вернуть номер version и текст Markdown из каталога правил проекта.

    Несуществующий выпуск даёт HTTP 404.
    """
    path = request.app.state.service.store.paths.rules / rule_filename(version)
    if not path.is_file():
        raise HTTPException(404, "Версия правил не найдена.")
    return {"version": version, "content": path.read_text("utf-8")}


@router.post("/rules")
def publish_rules(body: PublishRules, request: Request) -> dict:
    """Опубликовать выпуск из body и вернуть состояние с обновлённым списком правил."""
    request.app.state.service.publish_rules(body.version, body.content, body.expected)
    return snapshot(request)


@router.post("/import")
def import_batch(body: ImportBatch, request: Request) -> dict:
    """Проверить или применить партию из body.

    При preview=True возвращает diagnostics и counts новых сущностей.
    После успешного применения возвращает актуальный снимок состояния.
    """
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
    """Вернуть диагностику согласованного снимка корпуса.

    Параметр deep включает чтение записей источников и сверку их хешей.
    В словаре diagnostics содержит результаты проверки, deep — выбранный режим.
    """
    store = request.app.state.service.store
    with store.locked():
        diagnostics = validate(store.load(), store.paths, deep=deep)
    return {"diagnostics": [d.model_dump() for d in diagnostics], "deep": deep}


@router.get("/records/{record_id}/input")
def record_input(record_id: int, request: Request) -> VisibleInput | HistoricalVisibleInput:
    """Вернуть точный модельный вход последней редакции record_id.

    DDL подставляется по schema_id из реестра. Неизвестный record_id даёт
    HTTP 404.
    """
    corpus, _ = request.app.state.service.store.read()
    record = next((r for r in corpus.latest() if r.record_id == record_id), None)
    if record is None:
        raise HTTPException(404, "Запись не найдена.")
    return assemble_input(record, corpus)


@router.get("/families/{family_id}/references/{ref_id}")
def source_reference(family_id: int, ref_id: int, request: Request) -> dict:
    """Прочитать исходный пример по family_id и ref_id.

    Ссылка берётся из корпуса. Возвращает сведения об источнике и ссылке,
    а также row с содержимым исходного файла по локатору. Отсутствие ссылки
    или версии источника даёт HTTP 404.
    """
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
    """Вернуть загружаемый модельный JSONL после проверки корпуса.

    Каждая строка содержит input и target последней принятой редакции.
    Параметр human_only требует последнего ревью от человека. Ответ предназначен
    для сохранения в model-examples.jsonl.
    """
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


class ConfirmSplits(Model):
    """Отпечаток просмотренного предложения, включая состав корпуса и назначения."""

    confirmation: str = Field(pattern=r"^[a-f0-9]{64}$")


@router.get("/splits")
def splits(request: Request, preview: bool = False) -> dict:
    """Проверить связи и вернуть состав выборок, при preview также новый план."""
    return inspect_splits(request.app.state.service.store, preview=preview)


@router.post("/splits")
def apply_splits(body: ConfirmSplits, request: Request) -> dict:
    """Сохранить только ранее просмотренное разбиение при неизменном состоянии."""
    return inspect_splits(request.app.state.service.store, preview=True, confirm=body.confirmation)


@router.get("/splits/export")
def split_export(request: Request, selection: Selection, reviewer: Reviewer = "all") -> Response:
    """Скачать одну выборку в модельном формате по последним принятым редакциям."""
    return Response(
        export_selection(request.app.state.service.store, selection, reviewer),
        media_type="application/x-ndjson",
        headers={"Content-Disposition": f'attachment; filename="{selection}-{reviewer}.jsonl"'},
    )


@router.get("/backup")
def download_backup(request: Request) -> Response:
    """Вернуть JSON-копию рабочего корпуса для ручного хранения.

    В corpus-backup.json входят все редакции, реестры, выборки, тексты правил и время
    создания файла. Входные материалы источников остаются в своих каталогах.
    """
    store = request.app.state.service.store
    with store.locked():
        corpus = store.load()
        plan = read_plan(store)
        rules = {path.stem: path.read_text("utf-8") for path in store.paths.rules.glob("*.md")}
    content = {
        "corpus": corpus.model_dump(),
        "rules": rules,
        "splits": plan.model_dump(mode="json"),
        "created_at": datetime.now().astimezone().isoformat(),
    }
    return Response(
        json.dumps(content, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="corpus-backup.json"'},
    )
