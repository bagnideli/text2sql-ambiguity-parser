"""Восемь маршрутов HTTP API. Внешний ответ парсера остаётся массивом находок."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.security import OAuth2PasswordRequestForm

from ambiguity_parser.inference.runtime import PredictionItem

from . import database, service
from .dependencies import Config, Database, Models, require_operator
from .errors import ServiceError, unauthorized
from .schemas import (
    Deletion,
    ErrorResponse,
    Health,
    History,
    ModelList,
    PredictionRequest,
    ServiceInfo,
    Stats,
    Token,
)
from .security import issue_token

router = APIRouter(
    responses={
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
        503: {"model": ErrorResponse},
    }
)
AUTH_ERRORS: dict[int | str, dict[str, Any]] = {
    401: {"model": ErrorResponse, "description": "Нужны действующие учётные данные"}
}
HISTORY = [Depends(require_operator)]
ModelId = Annotated[str | None, Query(min_length=1, max_length=64, pattern="^[a-z0-9_-]+$")]


@router.get("/info", tags=["Сервис"])
def info(request: Request, registry: Models) -> ServiceInfo:
    """Описание назначения и модели по умолчанию."""
    app = request.app
    return ServiceInfo(
        name=app.title,
        version=app.version,
        description=app.description,
        model=service.describe(registry.resolve()),
    )


@router.get("/health", tags=["Сервис"])
def health(registry: Models, session: Database) -> Health:
    """Проверить таблицу истории и готовность модели без загрузки в память."""
    database.check_ready(session)
    status = registry.resolve().status
    if status not in ("installed", "loaded"):
        raise ServiceError(503, "model_unavailable", "Модель по умолчанию недоступна.")
    return Health(status="ok", database="ok", model=status)


@router.get("/models", tags=["Парсер"])
def models(registry: Models) -> ModelList:
    """Список поддерживаемых моделей и их текущее состояние."""
    return ModelList(
        default_model=registry.default_model,
        models=[service.describe(m) for m in registry.models.values()],
    )


@router.post(
    "/predict",
    tags=["Парсер"],
    responses={
        200: {
            "description": "Массив находок, включая пустой массив при отсутствии проблем.",
            "headers": {
                name: {"description": description, "schema": {"type": "string"}}
                for name, description in (
                    ("X-Request-ID", "Идентификатор запроса"),
                    ("X-Model-ID", "Выбранная модель"),
                    ("X-Model-Version", "Версия весов"),
                    ("X-Inference-Time-Ms", "Вычисление без загрузки модели, мс"),
                )
            },
        },
        400: {"model": ErrorResponse, "description": "Некорректный JSON"},
        404: {"model": ErrorResponse, "description": "Неизвестная модель"},
        413: {"model": ErrorResponse, "description": "Превышен размер тела запроса"},
        502: {"model": ErrorResponse, "description": "Некорректный ответ модели"},
    },
)
def predict(
    body: PredictionRequest,
    request: Request,
    response: Response,
    registry: Models,
    session: Database,
    model: ModelId = None,
) -> list[PredictionItem]:
    """Найти неоднозначности. Параметр model задаёт ID из /models.

    SQL не исполняется. Первый вызов загружает локальные веса. Модель не скачивается.
    """
    chosen, result = service.predict(
        registry, session, model, body, request.state.request_id, request.state.started
    )
    response.headers["X-Model-ID"] = chosen.spec.id
    response.headers["X-Model-Version"] = chosen.spec.version
    response.headers["X-Inference-Time-Ms"] = f"{result.inference_ms:.3f}"
    return result.findings


@router.post("/auth/token", tags=["Доступ"], responses=AUTH_ERRORS)
def token(
    form: Annotated[OAuth2PasswordRequestForm, Depends()], settings: Config, response: Response
) -> Token:
    """Получить JWT оператора по username и password из формы."""

    issued = issue_token(settings, form.username, form.password)
    if issued is None:
        raise unauthorized()
    response.headers["Cache-Control"] = "no-store"
    return issued


@router.get("/history", tags=["История"], dependencies=HISTORY, responses=AUTH_ERRORS)
def history(
    session: Database,
    model: ModelId = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2147483647)] = 0,
) -> History:
    """Метаданные попыток по убыванию времени. Требуется JWT оператора."""
    return service.history(session, model, limit, offset)


@router.delete("/history", tags=["История"], dependencies=HISTORY, responses=AUTH_ERRORS)
def clear_history(session: Database) -> Deletion:
    """Удалить всю служебную историю и сбросить статистику. Требуется JWT оператора."""
    return Deletion(deleted=database.clear(session))


@router.get("/stats", tags=["История"])
def stats(session: Database) -> Stats:
    """Успехи, ошибки и квантили времени обработки в мс до записи в БД.

    Учитываются валидные обращения к известным моделям. На пустой истории времена равны null.
    """
    return service.stats(session)
