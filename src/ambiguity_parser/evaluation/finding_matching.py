"""Сопоставление предсказанных и эталонных находок внутри одного запроса.

Входные находки уже имеют координаты. Модуль строит пары для строгой и гибкой
оценки, а также для диагностики обнаружения без учёта класса.
"""

from collections.abc import Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from ambiguity_parser.corpus.models import Finding
from ambiguity_parser.text_segmentation import WordSpan, find_word_spans

FindingMatch = tuple[int, int]


def _within_one_complete_word(start: int, end: int, tokens: Sequence[WordSpan]) -> bool:
    """Проверить, затрагивает ли участок [start, end) максимум один целый токен.

    tokens содержит границы токенов в том же запросе. Пустой участок, пробелы и
    пунктуация без затронутых токенов допустимы. Частичное пересечение токена
    даёт False.
    """
    if start == end:
        return True
    touched = [word for word in tokens if word.start < end and start < word.end]
    return len(touched) <= 1 and all(start <= word.start and word.end <= end for word in touched)


def _can_match_span(
    prediction: Finding,
    expected: Sequence[Finding],
    index: int,
    tokens: Sequence[WordSpan],
    flexible: bool,
) -> bool:
    """Проверить границы прогноза относительно expected[index].

    Точные границы подходят в обоих режимах. В flexible допускается полное
    покрытие эталона с расширением на целый токен с каждого края. Расширение
    проверяется по tokens и по соседним находкам из полного expected.
    """
    gold = expected[index]
    if (prediction.start, prediction.end) == (gold.start, gold.end):
        return True
    if not flexible or prediction.start > gold.start or prediction.end < gold.end:
        return False

    additions = ((prediction.start, gold.start), (gold.end, prediction.end))
    for start, end in additions:
        if start == end:
            continue
        if not _within_one_complete_word(start, end, tokens):
            return False
        for other_index, other in enumerate(expected):
            if other_index != index and start < other.end and other.start < end:
                return False
    return True


def _finding_sort_key(finding: Finding) -> tuple:
    """Сформировать ключ сортировки перед поиском пар.

    Начало, конец, класс, вид локализации и пояснение задают порядок обработки
    найденных и эталонных объектов при равноценных вариантах сопоставления.
    """
    return (
        finding.start,
        finding.end,
        finding.type,
        finding.location_kind,
        finding.missing_information or "",
    )


def match_findings(
    query: str,
    predictions: Sequence[Finding],
    expected: Sequence[Finding],
    *,
    flexible: bool,
    typed: bool = True,
    remaining_predictions: Sequence[int] | None = None,
    remaining_expected: Sequence[int] | None = None,
) -> tuple[FindingMatch, ...]:
    """Сопоставить прогноз и эталон одного запроса один к одному.

    query — исходный текст. predictions и expected — находки с координатами
    в этом тексте. При flexible=False нужны точные границы. При flexible=True
    прогноз покрывает эталон целиком и может захватить до одного соседнего слова
    с каждой стороны. Расширение не должно захватывать другую эталонную находку.

    При typed=True должны совпасть класс и вид локализации. При typed=False
    сравниваются только границы. Необязательные remaining_predictions и
    remaining_expected ограничивают наборы по индексам исходных списков.
    Проверка пересечений использует все эталонные находки.

    Возвращает кортеж пар (индекс прогноза, индекс эталона) с нуля. Сначала
    максимизирует число пар, затем число точных совпадений границ.
    """
    left = sorted(
        range(len(predictions)) if remaining_predictions is None else remaining_predictions,
        key=lambda index: _finding_sort_key(predictions[index]),
    )
    right = sorted(
        range(len(expected)) if remaining_expected is None else remaining_expected,
        key=lambda index: _finding_sort_key(expected[index]),
    )
    if not left or not right:
        return ()

    tokens = find_word_spans(query) if flexible else ()
    # Прибавка за одно совпадение превосходит возможный бонус за все точные пары.
    base = min(len(left), len(right)) + 1
    weights = np.zeros((len(left), len(right)), dtype=np.int64)
    for row, prediction_index in enumerate(left):
        prediction = predictions[prediction_index]
        for col, gold_index in enumerate(right):
            gold = expected[gold_index]
            if typed and (
                prediction.type != gold.type or prediction.location_kind != gold.location_kind
            ):
                continue
            if _can_match_span(prediction, expected, gold_index, tokens, flexible):
                exact = (prediction.start, prediction.end) == (gold.start, gold.end)
                weights[row, col] = base + int(exact)

    rows, cols = linear_sum_assignment(weights, maximize=True)
    return tuple(
        sorted(
            (left[row], right[col])
            for row, col in zip(rows, cols, strict=True)
            if weights[row, col] > 0
        )
    )
