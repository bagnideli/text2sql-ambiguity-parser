"""Сборка модельных примеров без служебных полей и однозначная привязка фрагментов."""

from typing import Any

from .models import Corpus, Finding, Record


class LocalizationError(ValueError):
    """Пустой фрагмент или отсутствие единственной точной привязки к запросу."""


def resolve_quote(query: str, text: str, prefix: str, suffix: str) -> tuple[int, int]:
    """Вернуть [start, end) единственного совпадения текста и примыкающего окружения.

    Пробелы, регистр и пунктуация значимы. Неоднозначный ответ считается ошибкой:
    выбирать первое вхождение или возвращать вместо ошибки пустой target нельзя.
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
    """Вычислить text/prefix/suffix из координат с проверкой обратной привязки.

    Окно задаётся в символах Unicode. Его внешние края расширяются, если попали
    внутрь буквенно-цифровой последовательности; границы самой находки неизменны.
    При повторяющемся тексте окно растёт до однозначного восстановления координат.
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


def assemble_input(record: Record, corpus: Corpus) -> dict[str, Any]:
    """Подставить полное описание схемы; ожидается предварительно проверенный корпус.

    Возвращаются только поля модельного входа, без ID реестров, истории и метаданных.
    Предоставленный контекст сохраняется целиком, без неявного усечения.
    """
    schema = next(s for s in corpus.schemas if s.schema_id == record.input.context.schema_id)
    return {
        "query": record.input.query,
        "context": {
            "database": schema.database,
            "business": record.input.context.business,
            "additional": record.input.context.additional.copy(),
        },
    }


def export_examples(corpus: Corpus, *, human_only: bool = False) -> list[dict[str, Any]]:
    """Выгрузить последние принятые редакции из предварительно проверенного корпуса.

    Сначала выбирается актуальная редакция, затем применяется фильтр approved.
    Поэтому новый черновик исключает запись из выгрузки даже при старом approved.
    human_only дополнительно требует человеческого автора последнего ревью.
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
