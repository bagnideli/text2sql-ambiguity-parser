"""Создание локального веб-приложения и запуск сервера через командную строку.

Здесь собираются зависимости, ресурсы интерфейса и HTTP-обработка ошибок.
Правила изменения корпуса остаются в CorpusService и доступны без браузера.
"""

import argparse
import secrets
from importlib.resources import files
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from filelock import Timeout
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ambiguity_parser.corpus.paths import Paths
from ambiguity_parser.corpus.service import CorpusService, CorpusValidationError
from ambiguity_parser.corpus.storage import ConflictError, StorageError, Store

from .routes import router


def create_app(project_root: Path | None = None, corpus_dir: Path | None = None) -> FastAPI:
    """Собрать приложение с переносимыми путями без инициализации или скачивания данных.

    Отдельный экземпляр приложения получает свой CSRF-токен. Фабрика также позволяет
    тестам использовать временный проект и корпус вместо пользовательских файлов.
    """
    app = FastAPI(title="Корпус · подготовка и ревью", version="0.1.0")
    app.state.service = CorpusService(Store(Paths.resolve(project_root, corpus_dir)))
    app.state.csrf_token = secrets.token_urlsafe(32)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"]
    )
    resources = files("ambiguity_parser.review_app")
    app.mount("/static", StaticFiles(directory=str(resources.joinpath("static"))), name="static")
    templates = Jinja2Templates(directory=str(resources.joinpath("templates")))

    @app.middleware("http")
    async def local_mutations(request: Request, call_next):
        # Локальный HTTP-сервер тоже может получить запрос со стороннего сайта.
        # Проверка Origin и токена страницы защищает изменяющие операции от CSRF.
        # Этот токен отличается от expected, который обнаруживает устаревшее состояние.
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origin = request.headers.get("origin")
            if (
                origin and origin != str(request.base_url).rstrip("/")
            ) or not secrets.compare_digest(
                request.headers.get("x-corpus-token", ""), app.state.csrf_token
            ):
                return JSONResponse(
                    {"message": "Перезагрузите страницу: нет разрешения на сохранение."}, 403
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self'; "
            "img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        # Не отдаём устаревшую очередь или форму с токеном прошлого процесса из кеша.
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(CorpusValidationError)
    async def corpus_error(request: Request, exc: CorpusValidationError):
        return JSONResponse(
            {"message": str(exc), "diagnostics": [d.model_dump() for d in exc.diagnostics]}, 422
        )

    @app.exception_handler(ConflictError)
    async def conflict(request: Request, exc: ConflictError):
        return JSONResponse({"message": str(exc)}, 409)

    @app.exception_handler(StorageError)
    async def storage_error(request: Request, exc: StorageError):
        return JSONResponse({"message": str(exc)}, 422)

    @app.exception_handler(Timeout)
    async def corpus_busy(request: Request, exc: Timeout):
        return JSONResponse(
            {"message": "Корпус занят другой операцией. Повторите действие позже."}, 409
        )

    @app.exception_handler(OSError)
    async def file_error(request: Request, exc: OSError):
        return JSONResponse(
            {"message": f"Не удалось прочитать или сохранить файлы: {exc.strerror or exc}."}, 500
        )

    @app.exception_handler(ValueError)
    async def invalid_value(request: Request, exc: ValueError):
        return JSONResponse({"message": str(exc)}, 422)

    @app.exception_handler(ValidationError)
    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc):
        return JSONResponse(
            {"message": "Проверьте структуру и типы полей.", "details": str(exc)}, 422
        )

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request):
        return templates.TemplateResponse(
            request=request, name="index.html", context={"csrf_token": app.state.csrf_token}
        )

    app.include_router(router)
    return app


def main() -> None:
    """Прочитать настройки запуска; сервер доступен только через локальный loopback."""
    parser = argparse.ArgumentParser(description="Локальная подготовка и ревью корпуса")
    parser.add_argument(
        "--project-root", type=Path, help="Корень клона проекта; обычно определяется автоматически"
    )
    parser.add_argument(
        "--corpus-dir", type=Path, help="Папка корпуса, относительно корня либо абсолютная"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port должен быть от 1 до 65535")
    uvicorn.run(create_app(args.project_root, args.corpus_dir), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
