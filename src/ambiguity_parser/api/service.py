"""Координация предсказаний, истории и статистики за пределами Python-парсера."""

from datetime import UTC, datetime
from time import perf_counter
from uuid import UUID

from sqlalchemy.orm import Session

from ambiguity_parser.inference.runtime import InferenceError, Model, Registry, Result

from . import database
from .errors import ServiceError
from .schemas import History, HistoryItem, ModelInfo, PredictionRequest, Stats


def describe(model: Model) -> ModelInfo:
    """Соединить описание из реестра с текущим состоянием процесса."""
    spec = model.spec
    return ModelInfo(
        id=spec.id,
        version=spec.version,
        display_name=spec.display_name,
        description=spec.description,
        status=model.status,
        device=model.device,
    )


def predict(
    registry: Registry,
    session: Session,
    model_id: str | None,
    body: PredictionRequest,
    request_id: UUID,
    started: float,
) -> tuple[Model, Result]:
    """Обработать одну попытку. Время ответа фиксируем до записи метаданных в БД."""
    try:
        model = registry.resolve(model_id)
    except InferenceError as exc:
        raise ServiceError(404, exc.code, str(exc)) from exc

    call = database.Call(
        request_id=request_id,
        created_at=datetime.now(UTC),
        model_id=model.spec.id,
        model_version=model.spec.version,
    )
    try:
        result = model.predict(body.visible())
    except InferenceError as exc:
        status = {"invalid_prediction": 502, "inference_failed": 500}.get(exc.code, 503)
        call.status_code = status
        call.error_code = exc.code
        call.response_ms = (perf_counter() - started) * 1000
        database.record(session, call)
        raise ServiceError(status, exc.code, str(exc)) from exc
    call.status_code = 200
    call.findings_count = len(result.findings)
    call.inference_ms = result.inference_ms
    call.response_ms = (perf_counter() - started) * 1000
    database.record(session, call)
    return model, result


def history(session: Session, model: str | None, limit: int, offset: int) -> History:
    """Выдать только публичные поля запрошенной страницы."""
    total, rows = database.history_page(session, model, limit, offset)
    return History(
        total=total,
        limit=limit,
        offset=offset,
        items=[HistoryItem.model_validate(row) for row in rows],
    )


def stats(session: Session) -> Stats:
    """Показать число и скорость всех сохранённых попыток, включая ошибки модели."""
    total, successful, mean, p50, p90, p95, p99 = database.aggregate(session)
    return Stats(
        total=total,
        successful=successful,
        failed=total - successful,
        mean_ms=mean,
        p50_ms=p50,
        p90_ms=p90,
        p95_ms=p95,
        p99_ms=p99,
    )
