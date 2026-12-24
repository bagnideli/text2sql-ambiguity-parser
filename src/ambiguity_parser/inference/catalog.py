"""Доверенные версии, источники и контрольные суммы из комплекта приложения."""

import hashlib
import tomllib
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Artifact(BaseModel):
    """Файл с относительным путём внутри версии модели и ожидаемым размером в байтах."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    path: str = Field(pattern=r"^[a-zA-Z0-9_-]+(/[a-zA-Z0-9_-]+)*\.[a-zA-Z0-9]+$")
    url: str = Field(pattern=r"^https://[^\s]+$")
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    size: int = Field(gt=0)

    def valid(self, directory: Path) -> bool:
        """Сверить файл на диске с закреплённой версией без десериализации."""
        file = directory / self.path
        try:
            if file.stat().st_size != self.size:
                return False
            with file.open("rb") as stream:
                return hashlib.file_digest(stream, "sha256").hexdigest() == self.sha256
        except OSError:
            return False


class ModelSpec(BaseModel):
    """Постоянные сведения о модели. adapter выбирает реализацию из кода приложения."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    id: str = Field(pattern=r"^[a-z0-9_-]{1,64}$")
    adapter: str
    display_name: str
    version: str = Field(pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$", max_length=32)
    description: str
    files: tuple[Artifact, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def check_files(self) -> Self:
        """Запретить два источника для одного файла и неполный комплект бейслайна."""
        names = {f.path for f in self.files}
        if len(names) != len(self.files):
            raise ValueError("Повтор пути в реестре.")
        if self.adapter == "linear" and names != {
            "model.joblib",
            "onnx/model.onnx",
            "tokenizer.json",
        }:
            raise ValueError("Проверьте состав файлов бейслайна.")
        return self

    def directory(self, storage: Path) -> Path:
        """Получить отдельный каталог для конкретной версии модели."""
        return storage / self.id / self.version


class Catalog(BaseModel):
    """Набор совместимых моделей с единственным идентификатором по умолчанию."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    default_model: str
    models: tuple[ModelSpec, ...]

    @model_validator(mode="after")
    def check_ids(self) -> Self:
        """Проверить уникальность идентификаторов и наличие выбранной модели."""
        ids = {spec.id for spec in self.models}
        if self.default_model not in ids or len(ids) != len(self.models):
            raise ValueError("Неверная модель по умолчанию или повтор ID.")
        return self


def read_catalog() -> Catalog:
    """Прочитать только реестр, поставляемый вместе с кодом."""
    return Catalog.model_validate(
        tomllib.loads(Path(__file__).with_name("models.toml").read_text("utf-8"))
    )
