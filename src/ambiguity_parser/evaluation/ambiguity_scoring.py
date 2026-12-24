"""Оценка качества парсера на запросах с эталонными находками.

Для каждого запроса модуль разбирает прогноз, сопоставляет его с эталоном
и собирает общие метрики. Здесь же рассчитываются реакция на изменение контекста
и показатели ручной оценки пояснений о недостающем знании.
"""

from collections import Counter
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass
from statistics import mean
from typing import Any, Literal

from ambiguity_parser.corpus.models import ISSUE_LABELS, Finding

from .finding_matching import FindingMatch, match_findings
from .prediction_validation import ParsedPredictions, parse_prediction_output

CaseID = str | int
ExplanationKey = tuple[CaseID, int]
ExplanationRating = Literal["sufficient", "incomplete", "incorrect"]

_RATINGS = ("sufficient", "incomplete", "incorrect")


@dataclass(frozen=True)
class EvaluationCase:
    """Входные данные для оценки одного запроса.

    case_id однозначно идентифицирует случай в выборке. query содержит исходный
    запрос, expected — эталонные Finding с координатами, prediction — ответ
    парсера в виде JSON-строки или списка объектов его внешнего формата.
    Пустой expected соответствует запросу без целевых проблем.
    """

    case_id: CaseID
    query: str
    expected: Sequence[Finding]
    prediction: Any


@dataclass(frozen=True)
class _ScoredCase:
    """Результат разбора и сопоставления находок для одного запроса.

    case хранит исходный запрос, сырой прогноз и эталон. output содержит
    разобранные находки и ошибки формата или локализации.

    strict, flexible и detection — кортежи пар (индекс прогноза, индекс эталона).
    Индексы отсчитываются с нуля в output.findings и case.expected соответственно.
    В каждом наборе пар отдельная находка используется максимум один раз.

    - strict — пары с точным совпадением start и end. Класс type и вид
      локализации location_kind также должны совпасть.
    - flexible — пары с совпадающими type и location_kind и гибкой проверкой
      границ. Прогноз должен покрыть эталон целиком. Допускаются точные границы
      и расширение максимум на одно целое слово с каждой стороны. Добавленные
      участки не должны пересекать другую эталонную находку.
    - detection — пары по тем же гибким правилам для границ. Класс и вид
      локализации не проверяются. Такая пара засчитывает обнаружение нужного
      фрагмента, даже если его класс или вид локализации указаны неверно.
    """

    case: EvaluationCase
    output: ParsedPredictions
    strict: tuple[FindingMatch, ...]
    flexible: tuple[FindingMatch, ...]
    detection: tuple[FindingMatch, ...]

    @property
    def is_fully_correct_under_flexible_rules(self) -> bool:
        """Совпал ли весь ответ по гибким правилам с проверкой класса и формата."""
        return not self.output.errors and len(self.flexible) == len(self.output.findings) == len(
            self.case.expected
        )


def _score_case(case: EvaluationCase) -> _ScoredCase:
    """Разобрать прогноз и рассчитать три набора пар для одного примера.

    case содержит исходный запрос, прогноз и эталон. Координаты эталона проверяются
    относительно длины запроса. При нарушении границ выбрасывается ValueError.
    Корректный эталон и разобранный прогноз превращаются в _ScoredCase.
    """
    if any(not 0 <= item.start < item.end <= len(case.query) for item in case.expected):
        raise ValueError(f"Некорректные границы в эталоне {case.case_id}.")
    output = parse_prediction_output(case.query, case.prediction)
    args = (case.query, output.findings, case.expected)
    return _ScoredCase(
        case,
        output,
        strict=match_findings(*args, flexible=False),
        flexible=match_findings(*args, flexible=True),
        detection=match_findings(*args, flexible=True, typed=False),
    )


def _finding_counts_and_scores(tp: int, fp: int, fn: int) -> dict[str, int | float | None]:
    """Вернуть счётчики tp, fp, fn, число эталонов support и оценки F1 и F2.

    support равен tp + fn. При нулевом support обе оценки равны None.
    Ложные срабатывания учитываются в fp независимо от support.
    """
    support = tp + fn
    return {
        "support": support,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "f1": 2 * tp / (2 * tp + fp + fn) if support else None,
        "f2": 5 * tp / (5 * tp + fp + 4 * fn) if support else None,
    }


def _score_classes(cases: Sequence[_ScoredCase], *, flexible: bool) -> dict:
    """Собрать метрики классов по одному набору сопоставлений.

    cases содержит разобранные прогнозы и пары находок. flexible выбирает гибкие
    или строгие пары. Лишние находки и ошибки формата с известным классом дают
    FP в этом классе. Возвращает общие TP, FP и FN по всем классам, отдельные
    счётчики и F1/F2 по классам, а также средние F1 и F2 по классам из эталона.
    """
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    gold: Counter[str] = Counter()
    for result in cases:
        pairs = result.flexible if flexible else result.strict
        used = {prediction for prediction, _ in pairs}
        tp.update(result.case.expected[index].type for _, index in pairs)
        gold.update(finding.type for finding in result.case.expected)
        fp.update(
            item.type for index, item in enumerate(result.output.findings) if index not in used
        )
        fp.update(
            error.issue_type for error in result.output.errors if error.issue_type is not None
        )

    classes = {
        label: _finding_counts_and_scores(tp[label], fp[label], gold[label] - tp[label])
        for label in ISSUE_LABELS
    }
    assessed = [report for report in classes.values() if report["support"]]
    total_tp = tp.total()
    return {
        "macro_f1": mean(report["f1"] for report in assessed if report["f1"] is not None)
        if assessed
        else None,
        "macro_f2": mean(report["f2"] for report in assessed if report["f2"] is not None)
        if assessed
        else None,
        "evaluated_class_count": len(assessed),
        "tp": total_tp,
        "fp": fp.total(),
        "fn": gold.total() - total_tp,
        "classes": classes,
    }


def _ratio_or_none(numerator: int, denominator: int) -> float | None:
    """Оставить долю неопределённой при пустой выборке."""
    return numerator / denominator if denominator else None


def _score_missing_information(
    cases: Sequence[_ScoredCase],
    reviews: Mapping[ExplanationKey, ExplanationRating],
    sample: Set[ExplanationKey] | None,
) -> dict:
    """Свести ручные оценки пояснений для эталонов missing_knowledge.

    cases содержит гибкие пары находок. reviews передаёт оценки по ключу
    (case_id, индекс эталонной находки с нуля). sample при наличии ограничивает
    эталонные случаи. Пустые пояснения сопоставленных находок получают incomplete,
    а непроверенные непустые — pending.

    Возвращает счётчики, материалы для ручного ревью и доли достаточных пояснений
    среди сопоставленных и среди всех эталонных случаев. Пока остаются pending,
    доли равны None.
    """
    counts: Counter[str] = Counter()
    review_items = []
    support = 0
    matched = 0
    for result in cases:
        by_gold = {gold: pred for pred, gold in result.flexible}
        for index, gold in enumerate(result.case.expected):
            key = (result.case.case_id, index)
            if gold.type != "missing_knowledge" or (sample is not None and key not in sample):
                continue
            support += 1
            if index not in by_gold:
                continue
            matched += 1
            predicted = result.output.findings[by_gold[index]]
            explanation = predicted.missing_information or ""
            rating = reviews.get(key) if explanation.strip() else "incomplete"
            if rating is not None and rating not in _RATINGS:
                raise ValueError(f"Недопустимая оценка пояснения {rating!r} для {key}.")
            counts[rating or "pending"] += 1
            review_items.append(
                {
                    "case_id": key[0],
                    "target_index": key[1],
                    "fragment": result.case.query[gold.start : gold.end],
                    "expected_information": gold.missing_information,
                    "predicted_information": predicted.missing_information,
                    "rating": rating,
                }
            )

    sufficient = counts["sufficient"]
    pending = counts["pending"]
    return {
        "support": support,
        "matched": matched,
        **{rating: counts[rating] for rating in _RATINGS},
        "pending": pending,
        # На продолжающейся ручной проверке показываем числа, а не заниженный
        # процент, в котором непроверенные ответы выглядели бы ошибками.
        "sufficient_among_matched": None if pending else _ratio_or_none(sufficient, matched),
        "sufficient_among_all": None if pending else _ratio_or_none(sufficient, support),
        "items": review_items,
    }


def _case_diagnostics(result: _ScoredCase) -> dict:
    """Сформировать словарь диагностики одного запроса по гибким парам.

    Из result берутся ошибки формата, пропущенные эталоны и лишние прогнозы.
    Дополнительное сопоставление несопоставленных объектов по границам выявляет
    ошибки класса и вида локализации.
    """
    case = result.case
    matched_preds = {pred for pred, _ in result.flexible}
    matched_gold = {gold for _, gold in result.flexible}
    wrong = match_findings(
        case.query,
        result.output.findings,
        case.expected,
        flexible=True,
        typed=False,
        remaining_predictions=sorted(set(range(len(result.output.findings))) - matched_preds),
        remaining_expected=sorted(set(range(len(case.expected))) - matched_gold),
    )
    return {
        "case_id": case.case_id,
        "correct": result.is_fully_correct_under_flexible_rules,
        "format_errors": [asdict(error) for error in result.output.errors],
        "unmatched_predictions": [
            item.model_dump()
            for index, item in enumerate(result.output.findings)
            if index not in matched_preds
        ],
        "missed": [
            item.model_dump()
            for index, item in enumerate(case.expected)
            if index not in matched_gold
        ],
        "wrong_class": [
            {
                "predicted": result.output.findings[p].model_dump(),
                "expected": case.expected[g].model_dump(),
            }
            for p, g in wrong
            if result.output.findings[p].type != case.expected[g].type
        ],
        "wrong_location_kind": [
            {
                "predicted": result.output.findings[p].model_dump(),
                "expected": case.expected[g].model_dump(),
            }
            for p, g in wrong
            if result.output.findings[p].location_kind != case.expected[g].location_kind
        ],
    }


def evaluate_predictions(
    cases: Sequence[EvaluationCase],
    *,
    context_pairs: Sequence[tuple[CaseID, CaseID]] = (),
    explanation_reviews: Mapping[ExplanationKey, ExplanationRating] | None = None,
    explanation_sample: Set[ExplanationKey] | None = None,
    details: bool = True,
) -> dict:
    """Оценить ответы парсера на выборке с эталонами и вернуть словарь отчёта.

    cases — последовательность EvaluationCase с уникальными case_id. Каждая пара
    в context_pairs содержит два разных ID из этой выборки, обычно до и после
    уточнения. Пара засчитывается, если оба ответа целиком верны по гибким правилам.

    explanation_sample ограничивает оценку пояснений эталонами с ключами
    (case_id, индекс находки с нуля). По умолчанию берутся все эталоны нехватки
    знания. В explanation_reviews по тем же ключам передаются ручные оценки
    sufficient, incomplete или incorrect.

    strict и flexible содержат macro_f1, macro_f2, общие tp, fp, fn и счётчики
    с метриками по классам. В detection входят счётчики и F1/F2 обнаружения
    без проверки класса и вида локализации. Отдельно возвращаются исходы для запросов
    без находок, ошибки формата, реакция на контекст и оценки пояснений.
    При details=True добавляется diagnostics с результатами по каждому запросу.
    Неверные границы эталона, повторяющиеся case_id, неверные ссылки пар
    или недопустимая оценка сопоставленного пояснения вызывают ValueError.
    """
    results = [_score_case(case) for case in cases]
    correct = {
        result.case.case_id: result.is_fully_correct_under_flexible_rules for result in results
    }
    if len(correct) != len(results):
        raise ValueError("ID запросов для оценки должны быть уникальны.")
    pairs = tuple(dict.fromkeys(context_pairs))
    if any(left == right or left not in correct or right not in correct for left, right in pairs):
        raise ValueError("Каждая контрастная пара должна ссылаться на два разных запроса оценки.")

    negative = [result for result in results if not result.case.expected]
    empty = sum(result.is_fully_correct_under_flexible_rules for result in negative)
    errors = sum(bool(result.output.errors) for result in negative)
    false_positive = len(negative) - empty - errors
    pair_ok = sum(correct[left] and correct[right] for left, right in pairs)

    detection_tp = sum(len(result.detection) for result in results)
    detection_fn = sum(len(result.case.expected) - len(result.detection) for result in results)
    detection_fp = sum(
        len(result.output.findings)
        - len(result.detection)
        + sum(error.issue_type is not None for error in result.output.errors)
        for result in results
    )
    report = {
        "requests": len(results),
        "flexible": _score_classes(results, flexible=True),
        "strict": _score_classes(results, flexible=False),
        "detection": _finding_counts_and_scores(detection_tp, detection_fp, detection_fn),
        "clear_queries": {
            "total": len(negative),
            "correct_empty": empty,
            "false_positive": false_positive,
            "format_error": errors,
            "false_positive_rate": _ratio_or_none(false_positive, len(negative)),
        },
        "format": {
            "affected_queries": sum(bool(result.output.errors) for result in results),
            "errors": dict(
                Counter(error.code for result in results for error in result.output.errors)
            ),
        },
        "context_pairs": {
            "total": len(pairs),
            "correct": pair_ok,
            "rate": _ratio_or_none(pair_ok, len(pairs)),
        },
        "missing_information": _score_missing_information(
            results, explanation_reviews or {}, explanation_sample
        ),
    }
    if details:
        report["diagnostics"] = [_case_diagnostics(result) for result in results]
    return report
