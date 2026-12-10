"""Преобразование рабочего корпуса во входы и эталоны парсера.

assemble_input подставляет видимое описание базы, quote переводит координаты
находки в цитату с окружением. resolve_quote восстанавливает координаты при
чтении предсказаний и снимков.
"""

from typing import Any, TypedDict

from .models import Corpus, Finding, HistoricalRecordInput, HistoricalSchema, Record, Schema


class VisibleInput(TypedDict):
    """Модельный вход с дословным запросом, DDL и списком доступных сведений."""

    query: str
    ddl: str
    context: list[str]


class HistoricalVisibleContext(TypedDict):
    """Видимый контекст архивной редакции с исходным описанием БД."""

    database: str
    business: str
    additional: list[str]


class HistoricalVisibleInput(TypedDict):
    """Архивный модельный вход для сверки старых редакций и прогнозов."""

    query: str
    context: HistoricalVisibleContext


class LocalizationError(ValueError):
    """Недопустимые границы фрагмента, невозможная или неоднозначная обратная привязка."""


def resolve_quote(query: str, text: str, prefix: str, suffix: str) -> tuple[int, int]:
    """Восстановить координаты цитаты с примыкающим окружением.

    query — точный исходный запрос, text — непустой фрагмент. prefix должен
    непосредственно предшествовать фрагменту, suffix — следовать за ним.
    Пробелы, регистр и пунктуация значимы. Пустое окружение не ограничивает
    поиск с соответствующей стороны.

    Возвращает пару (start, end) с исключённым end. Пустой text, отсутствие
    совпадений и несколько подходящих вхождений вызывают LocalizationError.
    """
    if not text:
        raise LocalizationError("Пустой проблемный фрагмент.")
    matches = []
    offset = 0
    while (start := query.find(text, offset)) != -1:
        end = start + len(text)
        if query[:start].endswith(prefix) and query[end:].startswith(suffix):
            matches.append((start, end))
        # Шаг в один символ позволяет учитывать и перекрывающиеся совпадения.
        offset = start + 1
    if len(matches) != 1:
        raise LocalizationError(f"Найдено {len(matches)} вхождений вместо одного.")
    return matches[0]


def quote(query: str, issue: Finding, window: int = 32) -> dict[str, Any]:
    """Собрать внешний объект находки из query и координат issue.

    window задаёт начальную ширину окружения с каждой стороны в символах.
    Внешние границы среза расширяются до конца буквенно-цифровой последовательности.
    Если цитата ещё неоднозначна, окружение растёт до уникальной привязки.

    Возвращает поля text, prefix, suffix, type, location_kind и
    missing_information. При неверных границах, неположительном window или
    невозможности точной обратной привязки выбрасывается LocalizationError.
    """
    if window < 1 or not 0 <= issue.start < issue.end <= len(query):
        raise LocalizationError("Недопустимое окно или границы фрагмента.")
    size = window
    while True:
        left, right = max(0, issue.start - size), min(len(query), issue.end + size)
        while left and query[left - 1].isalnum() and query[left].isalnum():
            left -= 1
        while right < len(query) and query[right - 1].isalnum() and query[right].isalnum():
            right += 1
        text, prefix, suffix = (
            query[issue.start : issue.end],
            query[left : issue.start],
            query[issue.end : right],
        )
        try:
            if resolve_quote(query, text, prefix, suffix) == (issue.start, issue.end):
                return {
                    **issue.model_dump(exclude={"start", "end"}),
                    "text": text,
                    "prefix": prefix,
                    "suffix": suffix,
                }
        except LocalizationError:
            pass
        if left == 0 and right == len(query):
            raise LocalizationError("Не удалось однозначно восстановить фрагмент.")
        size *= 2


def assemble_input(record: Record, corpus: Corpus) -> VisibleInput | HistoricalVisibleInput:
    """Собрать видимый вход парсера для редакции record.

    corpus должен содержать схему редакции. Для актуального формата возвращает
    query, ddl и context. Для исторической редакции восстанавливает её исходный
    видимый вход. Форматы редакции и схемы должны совпадать, иначе ValueError.
    """
    entry = record.input
    schema = next(s for s in corpus.schemas if s.schema_id == entry.schema_id)
    if isinstance(entry, HistoricalRecordInput) and isinstance(schema, HistoricalSchema):
        return {
            "query": entry.query,
            "context": {
                "database": schema.database,
                "business": entry.context.business,
                "additional": entry.context.additional.copy(),
            },
        }
    if not isinstance(entry, HistoricalRecordInput) and isinstance(schema, Schema):
        return {"query": entry.query, "ddl": schema.ddl, "context": entry.context.copy()}
    raise ValueError(f"Форматы входа и схемы записи №{record.record_id} различаются.")


def export_examples(corpus: Corpus, *, human_only: bool = False) -> list[dict[str, Any]]:
    """Вернуть модельные примеры из предварительно проверенного corpus.

    Для каждого record_id выбирает последнюю редакцию. В выгрузку входят
    редакции со статусом approved, а при human_only=True ещё и с последним
    ревью человека. Новый черновик исключает старую принятую редакцию
    из выгрузки.

    Возвращает список словарей input и target. В target находятся объекты
    парсера с цитатой и окружением или [] для однозначного запроса.
    """
    result = []
    for record in corpus.latest():
        if record.metadata.status != "approved":
            continue
        if human_only and record.metadata.reviews[-1].reviewer_type != "human":
            continue
        if record.target is None:
            raise ValueError("Принятая запись имеет незавершённую разметку.")
        result.append(
            {
                "input": assemble_input(record, corpus),
                "target": [quote(record.input.query, issue) for issue in record.target],
            }
        )
    return result
