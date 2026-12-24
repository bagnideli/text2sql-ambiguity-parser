"""Сборка HTTP-приложения без запуска миграций, скачивания и загрузки моделей."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ambiguity_parser.inference.catalog import read_catalog
from ambiguity_parser.inference.linear import LinearPredictor
from ambiguity_parser.inference.runtime import Registry

from .config import Settings
from .errors import ServiceError, error_response
from .routes import router


class RequestContext:
    """Назначает ID до валидации и ограничивает размер тела даже при потоковой передаче."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Считать байты поступающих частей без создания дополнительной копии тела."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        request_id = uuid4()
        request.state.request_id = request_id
        request.state.started = perf_counter()
        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > 2 * 1024 * 1024:
                raise HTTPException(413)
            return message

        async def identified_send(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["X-Request-ID"] = str(request_id)
            await send(message)

        await self.app(scope, limited_receive, identified_send)


def create_app(
    settings: Settings | None = None,
    *,
    engine: Engine | None = None,
    registry: Registry | None = None,
) -> FastAPI:
    """Собрать сервис. Переданные извне подключения остаются под управлением вызывающего кода."""
    config = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            if engine is None:
                app.state.engine.dispose()

    app = FastAPI(
        title="Парсер неоднозначностей Text-to-SQL",
        version="1.0.0",
        description="Находит и классифицирует неоднозначности русскоязычного запроса с учётом DDL и контекста. SQL не генерирует и не исполняет.",
        lifespan=lifespan,
    )
    app.state.settings = config
    app.state.registry = registry or Registry(
        read_catalog(), config.model_storage, {"linear": LinearPredictor}
    )
    app.state.engine = engine or create_engine(
        config.url,
        pool_pre_ping=True,
        pool_timeout=5,
        connect_args={"connect_timeout": 5},
        hide_parameters=True,
    )
    for exc in (ServiceError, RequestValidationError, HTTPException, SQLAlchemyError, Exception):
        app.add_exception_handler(exc, error_response)

    app.add_middleware(RequestContext)
    app.include_router(router)
    return app
