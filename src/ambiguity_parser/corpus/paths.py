"""Разрешение переносимых путей к проекту, корпусу и исходным материалам."""

import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath


def safe_relative(root: Path, value: str) -> Path:
    """Вернуть абсолютный путь для переносимого значения value внутри root.

    value задан относительно корня и использует /. Проверяются исходное написание
    и фактическое размещение после разрешения ссылок. Пустое значение, абсолютный
    путь, переход к родителю и выход за root вызывают ValueError.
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
    """Вернуть имя Markdown-файла для числовой версии правил.

    version содержит группы цифр, разделённые точками, например 0.1.2.
    Некорректная версия вызывает ValueError.
    """
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)*", version):
        raise ValueError("Версия правил должна иметь вид 0.1 или 0.2.1.")
    return f"{version}.md"


def discover_root(explicit: Path | None = None) -> Path:
    """Найти абсолютный путь корня проекта.

    Сначала используется explicit, затем AMBIGUITY_PROJECT_ROOT. Иначе поиск
    идёт вверх от пакета и от текущей директории до pyproject.toml с именем
    проекта. При отсутствии корня выбрасывается ValueError.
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
    """Разрешённые пути одного экземпляра хранилища.

    project задаёт корень проекта для исходных данных и общих правил. corpus
    задаёт каталог рабочих файлов выбранного корпуса. resolve вычисляет эти пути
    из аргументов или конфигурации окружения.
    """

    project: Path
    corpus: Path

    @classmethod
    def resolve(cls, project: Path | None = None, corpus: Path | None = None) -> "Paths":
        """Вернуть Paths из путей project и corpus или настроек окружения.

        project обрабатывается через discover_root. Для corpus по умолчанию берётся
        AMBIGUITY_CORPUS_DIR или data/interim. Относительный corpus считается
        от корня проекта.
        """
        root = discover_root(project)
        chosen = corpus or os.environ.get("AMBIGUITY_CORPUS_DIR", "data/interim")
        location = Path(chosen).expanduser()
        return cls(root, (location if location.is_absolute() else root / location).resolve())

    @property
    def rules(self) -> Path:
        """Вернуть путь к общему каталогу docs/annotation_rules в project."""
        return self.project / "docs" / "annotation_rules"
