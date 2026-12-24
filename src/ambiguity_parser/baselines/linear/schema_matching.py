"""Колонки из видимого DDL и числовые признаки их сходства с запросом."""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Protocol

import numpy as np
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError


class Encoder(Protocol):
    """Требования к кодированию текста для сопоставления колонок схемы."""

    def encode(self, texts: Sequence[str], role: Literal["query", "passage"]) -> np.ndarray: ...


_IDENTIFIER = r'"(?:""|[^"])*"|\x60(?:\x60\x60|[^\x60])*\x60|\[[^\]]+\]|[^\W\d]\w*'
_COMMENT = r"--[^\r\n]*|/\*[\s\S]*?\*/"
_CREATE_TABLE_OR_COMMENT = re.compile(
    rf"{_COMMENT}|"
    rf"\bCREATE\s+(?:TEMP(?:ORARY)?\s+)?TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?"
    rf"(?P<table>{_IDENTIFIER})(?:\s*\.\s*(?P<qualified>{_IDENTIFIER}))?\s*\(",
    re.IGNORECASE,
)
_DDL_TOKENS = re.compile(rf"{_COMMENT}|{_IDENTIFIER}|'(?:''|[^'])*'|[(),;]")
_PREFIX_COMMENTS = re.compile(rf"\A(?:\s+|{_COMMENT})*")
_COLUMN_NAME = re.compile(_IDENTIFIER)
_CONSTRAINT = re.compile(r"CONSTRAINT\b|PRIMARY\s+KEY\b|FOREIGN\s+KEY\b|UNIQUE\b|CHECK\b", re.I)
_CAMEL_BREAK = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


@dataclass(frozen=True)
class SchemaColumn:
    """Колонка, извлечённая из объявления CREATE TABLE.

    table идентифицирует таблицу и может включать имя базы. name хранит исходный
    идентификатор колонки без SQL-кавычек.
    """

    table: str
    name: str

    @property
    def search_text(self) -> str:
        """Вернуть имя колонки в виде текста для сравнения с запросом.

        Разделяет camelCase и составные идентификаторы, нормализует регистр и пробелы.
        Например, CreatedAt становится created at. Имя таблицы остаётся в table.
        """
        # Имя таблицы идентифицирует поле, но не усиливает совпадение всех её колонок.
        return re.sub(r"[\W_]+", " ", _CAMEL_BREAK.sub(" ", self.name)).strip().casefold()


@dataclass(frozen=True)
class SchemaDiagnostic:
    """Диагностика неполного разбора видимого DDL.

    table указывает на затронутую таблицу, если её удалось определить. code —
    программный вид сбоя, message — пояснение, recovered — имена колонок,
    которые удалось извлечь резервным разбором.
    """

    table: str | None
    code: str
    message: str
    recovered: tuple[str, ...] = ()


@dataclass(frozen=True)
class ParsedSchema:
    """Результат извлечения колонок из видимой схемы.

    columns содержит уникальные пары таблицы и колонки для сравнения с запросом.
    diagnostics сохраняет ошибки и сведения о резервном разборе.
    """

    columns: tuple[SchemaColumn, ...]
    diagnostics: tuple[SchemaDiagnostic, ...]


def _unquote_identifier(text: str) -> str:
    """Вернуть имя из непустого SQL-идентификатора text.

    Снимает внешние квадратные скобки или кавычки и раскрывает удвоенные
    кавычки в имени.
    """
    if text[0] == "[":
        return text[1:-1]
    if text[0] in ('"', chr(96)):
        return text[1:-1].replace(text[0] * 2, text[0])
    return text


def _split_table_body(text: str, opening_end: int) -> tuple[int, list[str]] | None:
    """Найти закрывающую скобку объявления CREATE TABLE в text.

    opening_end — позиция сразу после открывающей скобки. Возвращает пару
    из позиции за закрывающей скобкой и списка элементов между запятыми
    верхнего уровня. Если граница объявления не найдена, возвращает None.
    """
    depth = 1
    start = opening_end
    elements = []
    for token in _DDL_TOKENS.finditer(text, opening_end):
        match = token.group()
        if match == ";":
            return None
        if match == "(":
            depth += 1
        elif match == ")":
            depth -= 1
            if depth == 0:
                elements.append(text[start : token.start()])
                return token.end(), elements
        elif match == "," and depth == 1:
            elements.append(text[start : token.start()])
            start = token.end()
    return None


def _recover_column_names(elements: Sequence[str]) -> tuple[tuple[str, ...], int]:
    """Извлечь имена колонок из элементов объявления в резервном режиме.

    elements — части CREATE TABLE, выделенные по запятым верхнего уровня.
    Отдельные ограничения таблицы пропускаются. Возвращает кортеж известных
    имён и число нераспознанных элементов.
    """
    names = []
    unread = 0
    for element in elements:
        item = _PREFIX_COMMENTS.sub("", element, count=1)
        if not item or _CONSTRAINT.match(item):
            continue
        name = _COLUMN_NAME.match(item)
        if name:
            names.append(_unquote_identifier(name.group()))
        else:
            unread += 1
    return tuple(names), unread


def _columns_from_sqlglot(ddl: str) -> tuple[str, tuple[str, ...]]:
    """Разобрать одно объявление CREATE TABLE в SQLite-диалекте.

    ddl — текст объявления целиком. Возвращает имя таблицы с квалификатором,
    если он есть, и кортеж имён колонок из дерева SQLGlot. Ошибка разбора
    или отсутствие таблицы с колонками передаётся вызывающему коду.
    """
    parsed = parse_one(ddl, read="sqlite")
    if not isinstance(parsed, exp.Create) or not isinstance(parsed.this, exp.Schema):
        raise ValueError("SQLGlot не вернул дерево объявления таблицы.")
    relation = parsed.this.this
    table = f"{relation.db}.{relation.name}" if relation.db else relation.name
    columns = tuple(
        node.name for node in parsed.this.expressions if isinstance(node, exp.ColumnDef)
    )
    if not table or not columns:
        raise ValueError("В дереве SQL отсутствуют имена таблицы или колонок.")
    return table, columns


@lru_cache(maxsize=256)
def extract_schema_columns(database: str) -> ParsedSchema:
    """Извлечь список колонок из текста видимой схемы database.

    Находит объявления CREATE TABLE и разбирает их через SQLGlot в SQLite-диалекте
    без подключения к БД. При ошибке извлекает явно записанные имена резервным
    способом и сохраняет диагностику. Повторные объявления одной физической
    колонки объединяются без учёта регистра.

    Возвращает ParsedSchema с колонками и замечаниями. Если колонок нет, результат
    содержит диагностику no_columns.
    """
    columns: list[SchemaColumn] = []
    diagnostics = []
    previous_end = 0
    for header in _CREATE_TABLE_OR_COMMENT.finditer(database):
        if header.start() < previous_end or header["table"] is None:
            continue
        table = _unquote_identifier(header["table"])
        if qualified := header["qualified"]:
            table = f"{table}.{_unquote_identifier(qualified)}"
        body = _split_table_body(database, header.end())
        if body is None:
            diagnostics.append(
                SchemaDiagnostic(table, "unclosed_ddl", "Не найдена граница таблицы.")
            )
            continue
        previous_end, elements = body
        ddl = database[header.start() : previous_end]
        try:
            table, names = _columns_from_sqlglot(ddl)
        except (SqlglotError, ValueError) as error:
            names, unread = _recover_column_names(elements)
            message = str(error).splitlines()[0]
            if unread:
                message += f" Не распознано объявлений: {unread}."
            diagnostics.append(SchemaDiagnostic(table, "fallback_columns", message, names))
        columns.extend(SchemaColumn(table, name) for name in names)

    if not columns:
        diagnostics.append(SchemaDiagnostic(None, "no_columns", "Колонки из DDL не извлечены."))
    # Совпадения считаются по физическим колонкам. Повтор объявления не создаёт второе поле.
    unique = {(col.table.casefold(), col.name.casefold()): col for col in columns}
    return ParsedSchema(tuple(unique.values()), tuple(diagnostics))


class SchemaMatcher:
    """Сравнивает фрагменты запроса с физическими колонками через E5.

    Переиспользует переданный encoder и его кэш. Векторы запроса и имён колонок
    кодируются с разными ролями одной модели.
    """

    def __init__(self, encoder: Encoder) -> None:
        """Сохранить общий encoder для сравнений с колонками схемы."""
        self.encoder = encoder

    def similarities(
        self, schema: ParsedSchema, fragments: Sequence[str], windows: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Сравнить фрагменты и окна с колонками разобранной schema.

        fragments и windows содержат по одному тексту каждого вида на кандидат в одном
        порядке. Возвращает две матрицы косинусов, сначала для фрагментов, затем для окон.
        Строки соответствуют кандидатам, столбцы — schema.columns. При отсутствии
        кандидатов или колонок возвращает матрицы формы (len(fragments), len(schema.columns)).
        """
        if not schema.columns or not fragments:
            shape = (len(fragments), len(schema.columns))
            return np.zeros(shape, dtype=np.float32), np.zeros(shape, dtype=np.float32)
        columns = self.encoder.encode([col.search_text for col in schema.columns], "passage")
        # E5 отдаёт нормированные векторы. Скалярное произведение равно косинусу.
        views = self.encoder.encode([*fragments, *windows], "query")
        scores = views @ columns.T
        return scores[: len(fragments)], scores[len(fragments) :]
