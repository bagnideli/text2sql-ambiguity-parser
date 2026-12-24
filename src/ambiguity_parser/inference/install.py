"""Явная установка моделей из локального каталога или закреплённых HTTPS-источников."""

import argparse
import os
import tempfile
from pathlib import Path
from typing import BinaryIO
from urllib.error import HTTPError
from urllib.request import urlopen

from filelock import FileLock

from .catalog import Artifact, ModelSpec, read_catalog


def _copy(stream: BinaryIO, output: BinaryIO, limit: int) -> None:
    """Прервать запись при превышении заявленного размера, в том числе без Content-Length."""
    while chunk := stream.read(1024 * 1024):
        limit -= len(chunk)
        if limit < 0:
            raise ValueError("Превышен размер файла.")
        output.write(chunk)


def _install_file(file: Artifact, directory: Path, source: Path | None, offline: bool) -> None:
    """Сохранить проверенный файл атомарной заменой в той же файловой системе."""
    if file.valid(directory):
        return
    local = source / file.path if source else None
    target = directory / file.path
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / file.path
        staged.parent.mkdir(parents=True, exist_ok=True)
        with staged.open("wb") as out:
            if local and local.is_file():
                with local.open("rb") as stream:
                    _copy(stream, out, file.size)
            elif offline:
                raise ValueError(f"В локальном комплекте отсутствует {file.path}.")
            else:
                print(f"Загрузка {file.path}…", flush=True)
                with urlopen(file.url, timeout=90) as response:
                    _copy(response, out, file.size)
        if not file.valid(Path(tmp)):
            raise ValueError(f"Файл {file.path} не прошёл проверку размера и SHA-256.")
        os.replace(staged, target)


def install(
    spec: ModelSpec, storage: Path, source: Path | None = None, *, offline: bool = False
) -> None:
    """Установить только отсутствующие или повреждённые файлы под общей блокировкой."""
    directory = spec.directory(storage)
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(directory / ".install.lock", timeout=600):
        for file in spec.files:
            _install_file(file, directory, source, offline)


def main() -> None:
    """Подготовить комплект выбранной модели и завершиться с ошибкой при сбое проверки."""
    catalog = read_catalog()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", default=catalog.default_model, choices=[m.id for m in catalog.models]
    )
    parser.add_argument(
        "--storage", type=Path, default=Path(os.environ.get("MODEL_STORAGE", "models"))
    )
    parser.add_argument("--source", type=Path, help="Каталог с локальными файлами")
    parser.add_argument("--offline", action="store_true", help="Запретить скачивание")
    args = parser.parse_args()
    spec = next(m for m in catalog.models if m.id == args.model)
    try:
        install(spec, args.storage, args.source, offline=args.offline)
    except HTTPError as exc:
        parser.error(
            f"Источник недоступен (HTTP {exc.code}). Для локальных весов укажите --source."
        )
    except (OSError, ValueError, TimeoutError) as exc:
        parser.error(f"Установка не завершена. {exc}")
    print(f"{spec.id} {spec.version} проверена и установлена.")


if __name__ == "__main__":
    main()
