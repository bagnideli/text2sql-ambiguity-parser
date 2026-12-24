"""Контракт API. Проверки строк сохраняют пробелы, регистр и пунктуацию."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, JsonValue, field_validator

from ambiguity_parser.corpus.export import VisibleInput
from ambiguity_parser.inference.runtime import Status


def _nonblank(value: str) -> str:
    """Запретить пустые и пробельные строки без нормализации входа."""
    if not value.strip():
        raise ValueError("Нужна непустая строка.")
    return value


Text = Annotated[str, AfterValidator(_nonblank)]
SAMPLE: dict[str, JsonValue] = {
    "query": "Покажи пожилых сотрудников.",
    "ddl": "CREATE TABLE staff (id INTEGER PRIMARY KEY, age INTEGER, salary REAL, name TEXT);",
    "context": [],
}


class PredictionRequest(BaseModel):
    """Один запрос на русском, текст схемы и список доступных сведений."""

    model_config = ConfigDict(extra="forbid", strict=True, json_schema_extra={"examples": [SAMPLE]})
    query: Text = Field(min_length=1, max_length=2000, description="Дословный запрос пользователя")
    ddl: Text = Field(min_length=1, max_length=100000, description="Текст DDL. Не исполняется.")
    context: list[Text] = Field(
        default_factory=list, max_length=100, description="Не более 50 000 символов суммарно"
    )

    @field_validator("context")
    @classmethod
    def bounded_context(cls, values: list[str]) -> list[str]:
        """Ограничить общий объём независимо от числа реплик."""
        if sum(map(len, values)) > 50000:
            raise ValueError("Контекст длиннее 50 000 символов.")
        return values

    def visible(self) -> VisibleInput:
        """Передать модели только публичные поля входа."""
        return VisibleInput(query=self.query, ddl=self.ddl, context=self.context)


class ErrorDetail(BaseModel):
    """Код для клиента и безопасное пояснение без пользовательского ввода."""

    code: str
    message: str
    request_id: UUID


class ErrorResponse(BaseModel):
    """Общий формат HTTP-ошибок."""

    error: ErrorDetail


class ModelInfo(BaseModel):
    """Стабильный идентификатор, версия и текущее состояние модели."""

    id: str
    display_name: str
    description: str
    version: str
    status: Status
    device: str | None


class ModelList(BaseModel):
    """Доступные варианты параметра model."""

    default_model: str
    models: list[ModelInfo]


class ServiceInfo(BaseModel):
    """Назначение API и модель для запроса без явного выбора."""

    name: str
    version: str
    description: str
    model: ModelInfo


class Health(BaseModel):
    """Готовность БД и установленной по умолчанию модели."""

    status: Literal["ok"]
    database: Literal["ok"]
    model: Status


class Token(BaseModel):
    """Краткоживущий токен оператора и срок действия в секундах."""

    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class HistoryItem(BaseModel):
    """Метаданные одной попытки предсказания без исходных текстов и ответа."""

    model_config = ConfigDict(from_attributes=True)
    request_id: UUID
    created_at: datetime
    model_id: str
    model_version: str
    status_code: int
    error_code: str | None
    response_ms: float
    inference_ms: float | None
    findings_count: int | None


class History(BaseModel):
    """Страница от новых обращений к старым."""

    total: int
    limit: int
    offset: int
    items: list[HistoryItem]


class Deletion(BaseModel):
    """Количество удалённых строк общей истории."""

    deleted: int


class Stats(BaseModel):
    """Статистика вызовов для известных моделей с момента последней очистки."""

    total: int
    successful: int
    failed: int
    mean_ms: float | None
    p50_ms: float | None
    p90_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
