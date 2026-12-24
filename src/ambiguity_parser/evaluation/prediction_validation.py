"""Разбор ответа парсера перед сравнением с эталоном.

Внешний ответ описывает каждую находку цитатой с окружением. Этот модуль проверяет
схему ответа, переводит цитаты в координаты исходного запроса и передаёт валидные
находки и ошибки вызывающему коду.
"""

import json
from dataclasses import dataclass
from typing import Any, Literal, cast

from ambiguity_parser.corpus.export import LocalizationError, resolve_quote
from ambiguity_parser.corpus.models import ISSUE_LABELS, Finding, IssueType

_FIELDS = frozenset({"text", "prefix", "suffix", "location_kind", "type", "missing_information"})


@dataclass(frozen=True)
class PredictionFormatError:
    """Диагностика одного сбоя при разборе ответа.

    code определяет вид сбоя, например invalid_json, invalid_class или localization.
    item_index содержит индекс объекта в исходном массиве с нуля. Для ошибки ответа
    целиком индекс равен None. issue_type содержит известный код класса, если его
    удалось прочитать до ошибки. Скорер учитывает такую находку как ложное срабатывание
    в этом классе.
    """

    code: str
    item_index: int | None = None
    issue_type: str | None = None


@dataclass(frozen=True)
class ParsedPredictions:
    """Результат разбора ответа парсера на один запрос.

    findings содержит успешно разобранные объекты Finding с координатами исходного
    запроса, в порядке исходных объектов. errors содержит ошибки отдельных объектов
    или всего ответа. Два пустых кортежа соответствуют корректному ответу [].
    """

    findings: tuple[Finding, ...]
    errors: tuple[PredictionFormatError, ...]


def _reject_non_json_number(value: str) -> None:
    """Отклонить NaN и бесконечности при чтении строки через json.loads.

    Декодер передаёт в value написание константы. ValueError преобразуется вызывающим
    кодом в ошибку invalid_json.
    """
    raise ValueError(f"{value} не входит в синтаксис JSON.")


def parse_prediction_output(query: str, raw: Any) -> ParsedPredictions:
    """Преобразовать ответ парсера на один запрос в находки для оценки.

    query — точный исходный текст запроса, включая пробелы, регистр и пунктуацию.
    raw — строка с JSON-массивом или уже разобранный список словарей. Каждый объект
    содержит шесть полей.

    - text — точная цитата фрагмента запроса.
    - prefix и suffix — строки, непосредственно примыкающие к цитате слева и справа.
      Их можно оставить пустыми, если оставшихся условий хватает для уникальной привязки.
    - type — строковый код одного из классов в ISSUE_LABELS.
    - location_kind — problem_span для проблемного фрагмента или anchor для якоря.
    - missing_information — обязательное поле с None (null в JSON) для problem_span.
      Для anchor допустима строка или None. Достаточность оценивается отдельно.

    Функция проверяет формат каждого объекта и по цитате с окружением восстанавливает
    единственный полуоткрытый диапазон [start, end) в query. Возвращает ParsedPredictions
    с объектами Finding и диагностикой. Ошибочный элемент пропускается, остальные
    проверяются дальше. При ошибке JSON или верхнего уровня findings пуст.
    Пустой массив [] даёт пустые findings и errors.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, parse_constant=_reject_non_json_number)
        except (ValueError, RecursionError):
            return ParsedPredictions((), (PredictionFormatError("invalid_json"),))
    if not isinstance(raw, list):
        return ParsedPredictions((), (PredictionFormatError("not_an_array"),))

    findings = []
    errors = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            errors.append(PredictionFormatError("not_an_object", index))
            continue
        label = item.get("type")
        if not isinstance(label, str) or label not in ISSUE_LABELS:
            errors.append(PredictionFormatError("invalid_class", index))
            continue

        kind = item.get("location_kind")
        description = item.get("missing_information")
        invalid = (
            set(item) != _FIELDS
            or kind not in ("problem_span", "anchor")
            or any(not isinstance(item.get(name), str) for name in ("text", "prefix", "suffix"))
            or (description is not None and not isinstance(description, str))
            or (kind == "problem_span" and description is not None)
        )
        if invalid:
            errors.append(PredictionFormatError("invalid_fields", index, label))
            continue

        try:
            start, end = resolve_quote(query, item["text"], item["prefix"], item["suffix"])
        except LocalizationError:
            errors.append(PredictionFormatError("localization", index, label))
            continue

        # Пустое пояснение якоря учитывается рубрикой достаточности. Сам якорь
        # остаётся доступен для проверки границ, класса и вида локализации.
        findings.append(
            Finding(
                start=start,
                end=end,
                location_kind=cast(Literal["problem_span", "anchor"], kind),
                type=cast(IssueType, label),
                missing_information=description,
            )
        )
    return ParsedPredictions(tuple(findings), tuple(errors))
