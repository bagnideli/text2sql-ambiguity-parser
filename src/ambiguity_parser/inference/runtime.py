"""Ленивая загрузка локальных моделей и проверка полного ответа парсера."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from ambiguity_parser.corpus.export import VisibleInput
from ambiguity_parser.corpus.models import IssueType
from ambiguity_parser.evaluation.prediction_validation import parse_prediction_output

from .catalog import Catalog, ModelSpec


class PredictionItem(BaseModel):
    """Находка в исходном запросе. Соседние строки уточняют вхождение цитаты."""

    model_config = ConfigDict(extra="forbid", strict=True)
    text: str
    prefix: str
    suffix: str
    type: IssueType
    location_kind: Literal["problem_span", "anchor"]
    missing_information: str | None


_output = TypeAdapter(list[PredictionItem])


@dataclass(frozen=True)
class Result:
    """Полностью проверенный ответ и время вычисления без очереди и загрузки."""

    findings: list[PredictionItem]
    inference_ms: float


class InferenceError(Exception):
    """Ожидаемая ошибка с безопасным сообщением, пригодным для возврата клиенту."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class Predictor(Protocol):
    """Адаптер установленной модели принимает текущий вход Python-парсера."""

    device: str

    def predict(self, item: VisibleInput) -> object: ...


Loader = Callable[[Path], Predictor]
Status = Literal["not_installed", "installed", "loaded", "unavailable"]


class Model:
    """Одна версия модели. Блокировка защищает загрузку и рабочий кеш одного экземпляра."""

    def __init__(self, spec: ModelSpec, storage: Path, loader: Loader):
        self.spec = spec
        self.directory = spec.directory(storage)
        self._loader = loader
        self._predictor: Predictor | None = None
        self._lock = Lock()
        self._failed = False

    @property
    def device(self) -> str | None:
        """Показать фактическое устройство только после загрузки в память."""
        return self._predictor.device if self._predictor else None

    @property
    def status(self) -> Status:
        """Проверить наличие файлов без чтения весов. Целостность проверяется до загрузки."""
        if self._predictor is not None:
            return "loaded"
        try:
            if any((self.directory / f.path).stat().st_size != f.size for f in self.spec.files):
                return "not_installed"
        except OSError:
            return "not_installed"
        return "unavailable" if self._failed else "installed"

    def _load(self) -> Predictor:
        """Проверить закреплённые суммы перед открытием joblib и зависимостей."""
        if self._predictor is None:
            if self.status == "not_installed":
                raise InferenceError("model_not_installed", "Сначала установите файлы модели.")
            if not all(f.valid(self.directory) for f in self.spec.files):
                self._failed = True
                raise InferenceError("integrity_error", "Проверка файлов модели не пройдена.")
            try:
                self._predictor = self._loader(self.directory)
            except Exception:
                self._failed = True
                raise
        return self._predictor

    def predict(self, item: VisibleInput) -> Result:
        """Вызвать модель, проверить формат и однозначную привязку каждой цитаты."""
        if not self._lock.acquire(timeout=30):
            raise InferenceError("model_busy", "Модель занята. Повторите запрос позже.")
        try:
            predictor = self._load()
            start = perf_counter()
            raw = predictor.predict(item)
            duration = (perf_counter() - start) * 1000
            try:
                findings = _output.validate_python(raw, strict=True)
            except ValidationError as exc:
                raise InferenceError(
                    "invalid_prediction", "Модель нарушила формат ответа."
                ) from exc
            if parse_prediction_output(item["query"], raw).errors:
                raise InferenceError("invalid_prediction", "Неверная локализация или тип находки.")
            return Result(findings, duration)
        except InferenceError:
            raise
        except MemoryError as exc:
            raise InferenceError("insufficient_memory", "Недостаточно памяти для модели.") from exc
        except Exception as exc:
            raise InferenceError("inference_failed", "Не удалось выполнить предсказание.") from exc
        finally:
            self._lock.release()


class Registry:
    """Создать лёгкие описания всех моделей с возможностью подмены адаптеров в тестах."""

    def __init__(self, catalog: Catalog, storage: Path, loaders: dict[str, Loader]):
        self.default_model = catalog.default_model
        self.models = {m.id: Model(m, storage, loaders[m.adapter]) for m in catalog.models}

    def resolve(self, model_id: str | None = None) -> Model:
        """Выбрать модель по стабильному ID или использовать заданную в реестре."""
        try:
            return self.models[self.default_model if model_id is None else model_id]
        except KeyError as exc:
            raise InferenceError("unknown_model", "Неизвестный идентификатор модели.") from exc
