"""Единая форма ошибок и диагностические идентификаторы без исходных текстов."""

from uuid import UUID

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException

from .schemas import ErrorDetail, ErrorResponse


class ServiceError(Exception):
    """Отказ сервиса с заранее выбранным кодом HTTP и безопасным пояснением."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code


def unauthorized() -> ServiceError:
    """Не раскрывать, какая часть проверки учётных данных завершилась неудачно."""
    return ServiceError(401, "unauthorized", "Неверные учётные данные или недействительный токен.")


def error_response(request: Request, exc: Exception) -> JSONResponse:
    """Скрыть детали внутренних исключений и значения полей, попавшие в ошибки валидации."""
    headers: dict[str, str] = {}
    if isinstance(exc, ServiceError):
        status, code, message = exc.status, exc.code, str(exc)
    elif isinstance(exc, RequestValidationError):
        status, code, message = 422, "validation_error", "Проверьте параметры запроса."
        errors = exc.errors()
        if errors:
            location = errors[0]["loc"]
            fields = {"query", "ddl", "context", "model", "limit", "offset", "username", "password"}
            field = next((str(p) for p in location[1:] if p in fields), None)
            if field:
                message = f"Проверьте поле «{field}» и его ограничения."
            if errors[0]["type"] == "json_invalid":
                status, code, message = 400, "invalid_json", "Не удалось разобрать JSON."
    elif isinstance(exc, SQLAlchemyError):
        status, code, message = 503, "database_unavailable", "Служебная база данных недоступна."
    elif isinstance(exc, HTTPException):
        status = exc.status_code
        code, message = {
            404: ("not_found", "Маршрут не найден."),
            405: ("method_not_allowed", "Метод не поддерживается."),
            413: ("payload_too_large", "Размер тела превышает 2 МиБ."),
        }.get(status, ("request_error", "Не удалось обработать запрос."))
        headers.update(exc.headers or {})
    else:
        status, code, message = 500, "internal_error", "Внутренняя ошибка сервиса."
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    request_id: UUID = request.state.request_id
    headers["X-Request-ID"] = str(request_id)
    body = ErrorResponse(error=ErrorDetail(code=code, message=message, request_id=request_id))
    return JSONResponse(body.model_dump(mode="json"), status_code=status, headers=headers)
