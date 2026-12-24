"""Чтение исходных записей по локаторам и отдельная проверка целостности материалов.

Исходники только читаются. Полная проверка хешей может обрабатывать большие архивы,
поэтому вызывается при импорте/проверке источников, а не при каждом действии ревью.
"""

import csv
import hashlib
import json
from pathlib import Path
from typing import Any
from zipfile import BadZipFile

from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from .models import Reference, Source
from .paths import safe_relative


def locate(project: Path, source: Source, reference: Reference) -> Any:
    """Прочитать ровно один исходный пример по ссылке семейства.

    project — корень проекта. source задаёт версию и каталог источника.
    reference указывает файл относительно source.local_root и локатор внутри файла.

    Для JSON, JSONL и CSV возвращает выбранный элемент разобранного массива.
    Индекс CSV относится к записи таблицы, включая многострочные поля.
    Поиск по полю сравнивает значения точно и требует одно совпадение. Для
    XLSX локатор содержит имя листа и индекс строки с нуля, включая заголовок
    и пустые строки. Результат для XLSX — список значений ячеек с формулами
    в виде исходного текста.

    Неверный путь, неподдерживаемый формат, недопустимый локатор или сбой
    чтения передаётся вызывающему коду для диагностики.
    """
    root = safe_relative(project, source.local_root)
    path = safe_relative(root, reference.file)
    suffix = path.suffix.lower()
    if suffix == ".xlsx":
        locator = reference.locator
        if (
            locator.kind != "index"
            or type(locator.value) is not int
            or locator.value < 0
            or len(locator.path) != 1
            or not isinstance(locator.path[0], str)
        ):
            raise ValueError("Для XLSX нужен index от нуля и path с одним именем листа.")
        try:
            workbook = load_workbook(path, read_only=True, data_only=False, keep_links=False)
        except (BadZipFile, InvalidFileException) as exc:
            raise ValueError(
                "Исходный XLSX повреждён или имеет неподдерживаемую структуру."
            ) from exc
        try:
            if locator.path[0] not in workbook.sheetnames:
                raise ValueError("Лист исходного XLSX не найден.")
            sheet = workbook[locator.path[0]]
            if sheet.max_row is not None and locator.value >= sheet.max_row:
                raise ValueError("Строка исходного XLSX не найдена.")
            return list(
                next(
                    sheet.iter_rows(
                        min_row=locator.value + 1, max_row=locator.value + 1, values_only=True
                    )
                )
            )
        finally:
            workbook.close()
    data: Any
    if suffix == ".csv":
        # BOM допускается; newline="" оставляет обработку переводов строк CSV-парсеру.
        with path.open(encoding="utf-8-sig", newline="") as stream:
            data = list(csv.DictReader(stream))
    elif suffix == ".jsonl":
        data = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    elif suffix == ".json":
        data = json.loads(path.read_text("utf-8-sig"))
    else:
        raise ValueError("Локаторы поддерживают JSON, JSONL, CSV и XLSX.")
    locator = reference.locator
    for step in locator.path:
        data = data[step]
    if not isinstance(data, list):
        raise ValueError("Локатор должен указывать на массив записей.")
    if locator.kind == "index":
        if type(locator.value) is not int or not 0 <= locator.value < len(data):
            raise ValueError("Индекс исходной записи отсутствует или недопустим.")
        return data[locator.value]
    if locator.field is None:
        raise ValueError("Для field-локатора нужно имя поля (в том числе пустое для CSV).")
    matches = [
        row for row in data if isinstance(row, dict) and row.get(locator.field) == locator.value
    ]
    if len(matches) != 1:
        raise ValueError(f"Локатор нашёл {len(matches)} записей вместо одной.")
    return matches[0]


def verify_hashes(project: Path, source: Source) -> list[str]:
    """Сверить закреплённые SHA-256 файлов одного источника.

    project — корень проекта, source.local_root — каталог источника. Проверяет
    только файлы из source.version.files. Возвращает список сообщений о сбоях
    чтения и несовпадениях. Пустой список означает успешную сверку указанных файлов.
    Некорректный относительный путь вызывает ValueError.
    """
    errors = []
    root = safe_relative(project, source.local_root)
    for entry in source.version.files:
        path = safe_relative(root, entry.path)
        try:
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != entry.sha256:
                errors.append(f"{entry.path}: контрольная сумма не совпала.")
        except OSError as exc:
            errors.append(f"{entry.path}: {exc.strerror}")
    return errors
