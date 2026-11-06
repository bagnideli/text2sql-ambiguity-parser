"""Переносимые пути от корня проекта без привязки к ОС, пользователю и папке запуска."""

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath


def safe_relative(root: Path, value: str) -> Path:
    """Разрешить относительный путь внутри root, включая проверку символических ссылок.

    Формат с / одинаков для метаданных Windows и Linux. Проверяются и исходная
    запись пути, и фактическое расположение файла после разрешения ссылок.
    """
    part = PurePosixPath(value)
    if (
        not value
        or "\\" in value
        or part.is_absolute()
        or PureWindowsPath(value).drive
        or ".." in part.parts
    ):
        raise ValueError("Нужен относительный путь с / без перехода за корень.")
    resolved = (root / part).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Путь выходит за допустимый корень.")
    return resolved


def rule_filename(version: str) -> str:
    """Построить имя выпуска вида 0.1.md, исключив произвольные пути в поле версии."""
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version):
        raise ValueError("Версия правил должна иметь вид 0.1 или 0.2.1.")
    return f"{version}.md"


def discover_root(explicit: Path | None = None) -> Path:
    """Найти корень: явный путь или окружение, затем расположение пакета и текущая папка.

    Поиск от пакета позволяет запускать приложение из другого каталога.
    --project-root нужен, например, для установки wheel вне клона репозитория.
    """
    configured = explicit or os.environ.get("AMBIGUITY_PROJECT_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    for base in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for directory in (base, *base.parents):
            config = directory / "pyproject.toml"
            if config.is_file() and 'name = "text2sql-ambiguity-parser"' in config.read_text(
                "utf-8"
            ):
                return directory
    raise ValueError("Корень проекта не найден. Укажите --project-root.")


@dataclass(frozen=True)
class Paths:
    """Корень проекта и выбранное хранилище; правила общие для всего проекта."""

    project: Path
    corpus: Path

    @classmethod
    def resolve(cls, project: Path | None = None, corpus: Path | None = None) -> "Paths":
        """Разрешить настройки; относительный corpus-dir считается от корня проекта."""
        root = discover_root(project)
        chosen = corpus or os.environ.get("AMBIGUITY_CORPUS_DIR", "data/interim")
        location = Path(chosen).expanduser()
        return cls(root, (location if location.is_absolute() else root / location).resolve())

    @property
    def rules(self) -> Path:
        """Единственная папка выпусков правил, отслеживаемая Git независимо от corpus-dir."""
        return self.project / "docs" / "annotation_rules"
