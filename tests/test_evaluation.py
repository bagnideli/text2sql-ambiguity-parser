"""Регрессии правил оценки по границам, классам и форме ответа."""

import json

import pytest

pytest.importorskip("scipy")

from ambiguity_parser.corpus.export import quote
from ambiguity_parser.corpus.models import Finding
from ambiguity_parser.evaluation.ambiguity_scoring import EvaluationCase, evaluate_predictions
from ambiguity_parser.evaluation.finding_matching import match_findings

SEMANTIC = "semantic_ambiguity"
SCHEMA = "schema_linking"
MISSING = "missing_knowledge"


def finding(query, text, label=SEMANTIC, information=None):
    """Построить Finding для первого вхождения text в тестовый query.

    label задаёт класс, information — пояснение нехватки знания. Якорь создаётся
    для класса missing_knowledge, остальные классы используют problem_span.
    """
    start = query.index(text)
    return Finding(
        start=start,
        end=start + len(text),
        type=label,
        location_kind="anchor" if label == MISSING else "problem_span",
        missing_information=information,
    )


def test_flexible_expansion_both_sides_and_exact_preference():
    """Проверить одновременный допуск с обоих краёв и приоритет точных границ."""
    query = "Найди разовый бонус клиенту завтра"
    gold = finding(query, "бонус")
    expanded = finding(query, "разовый бонус клиенту")
    overlong = finding(query, "разовый бонус клиенту завтра")
    assert match_findings(query, [expanded], [gold], flexible=True) == ((0, 0),)
    assert match_findings(query, [expanded], [gold], flexible=False) == ()
    assert match_findings(query, [overlong], [gold], flexible=True) == ()
    assert match_findings(query, [expanded, gold], [gold], flexible=True) == ((1, 0),)

    report = evaluate_predictions([EvaluationCase(1, query, [gold], [quote(query, expanded)])])
    flexible = report["flexible"]
    strict = report["strict"]
    assert (flexible["tp"], flexible["fp"], flexible["fn"]) == (1, 0, 0)
    assert (strict["tp"], strict["fp"], strict["fn"]) == (0, 1, 1)
    assert flexible["macro_f1"] == 1
    assert strict["macro_f1"] == 0


def test_flexible_rejects_trimming_partial_word_and_neighbor():
    """Проверить отказы при обрезке эталона, захвате части слова и соседней находки."""
    query = "Найди разовый бонус клиенту"
    full = finding(query, "разовый бонус")
    short = finding(query, "бонус")
    partial = finding(query, "зовый бонус")
    assert match_findings(query, [short], [full], flexible=True) == ()
    assert match_findings(query, [partial], [short], flexible=True) == ()

    neighbor = finding(query, "клиенту", SCHEMA)
    expands_into_neighbor = finding(query, "бонус клиенту")
    assert match_findings(query, [expands_into_neighbor], [short, neighbor], flexible=True) == ()


def test_same_range_two_classes_and_duplicates_are_separate():
    """Проверить независимую оценку двух классов на одних координатах и штраф за дубли."""
    query = "Покажи бонус"
    semantic = finding(query, "бонус")
    schema = finding(query, "бонус", SCHEMA)
    case = EvaluationCase(
        1, query, [semantic, schema], [quote(query, semantic), quote(query, semantic)]
    )

    report = evaluate_predictions([case])
    classes = report["flexible"]["classes"]
    assert classes[SEMANTIC] == {"support": 1, "tp": 1, "fp": 1, "fn": 0, "f1": 2 / 3, "f2": 5 / 6}
    assert report["flexible"]["macro_f1"] == 1 / 3
    assert classes[SCHEMA]["fn"] == 1
    assert report["detection"]["tp"] == 2

    both = evaluate_predictions(
        [
            EvaluationCase(
                1, query, [semantic, schema], [quote(query, schema), quote(query, semantic)]
            )
        ]
    )
    assert both["flexible"]["macro_f1"] == 1
    assert both["flexible"]["macro_f2"] == 1


def test_wrong_class_counts_as_a_detection_and_is_diagnosed():
    """Проверить зачёт обнаружения при ошибке класса и отдельную диагностику ошибки."""
    query = "Покажи итог"
    gold = finding(query, "итог")
    predicted = finding(query, "итог", SCHEMA)
    report = evaluate_predictions([EvaluationCase(1, query, [gold], [quote(query, predicted)])])

    assert report["detection"]["f1"] == 1
    assert report["detection"]["f2"] == 1
    assert report["flexible"]["classes"][SEMANTIC]["fn"] == 1
    assert report["flexible"]["classes"][SCHEMA]["fp"] == 1
    assert report["flexible"]["classes"][SCHEMA]["f1"] is None
    assert report["flexible"]["classes"][SCHEMA]["f2"] is None
    assert report["flexible"]["evaluated_class_count"] == 1
    assert len(report["diagnostics"][0]["wrong_class"]) == 1


def test_format_errors_keep_valid_items_and_split_clear_query_outcomes():
    """Проверить частично валидные ответы и три исхода оценки запросов без находок."""
    query = "Покажи итог и сумму"
    gold = finding(query, "итог")
    good = quote(query, gold)
    broken = {**quote(query, finding(query, "сумму", SCHEMA)), "prefix": "чужой текст"}
    no_class = {**good, "type": [SEMANTIC, SCHEMA]}
    report = evaluate_predictions(
        [
            EvaluationCase(1, query, [gold], json.dumps([good, broken, no_class])),
            EvaluationCase(2, query, [], "[]"),
            EvaluationCase(3, query, [], [good]),
            EvaluationCase(4, query, [], [good, no_class]),
            EvaluationCase(5, query, [gold], "не JSON"),
        ]
    )
    assert report["clear_queries"] == {
        "total": 3,
        "correct_empty": 1,
        "false_positive": 1,
        "format_error": 1,
        "false_positive_rate": 1 / 3,
    }
    assert report["format"] == {
        "affected_queries": 3,
        "errors": {"localization": 1, "invalid_class": 2, "invalid_json": 1},
    }
    assert report["flexible"]["classes"][SEMANTIC]["tp"] == 1
    assert report["flexible"]["classes"][SEMANTIC]["fp"] == 2
    assert report["flexible"]["classes"][SEMANTIC]["fn"] == 1
    assert report["flexible"]["classes"][SCHEMA]["fp"] == 1
    for mode in ("flexible", "strict"):
        counts = report[mode]
        assert (counts["tp"], counts["fp"], counts["fn"]) == (1, 3, 1)


def test_context_pair_requires_removal_even_if_class_changes():
    """Проверить, что после уточнения нужная находка исчезает целиком, включая другой класс."""
    query = "Покажи программу в городе"
    program = finding(query, "программу", SCHEMA)
    city = finding(query, "городе")
    program_prediction = quote(query, program)
    pair = [
        EvaluationCase(81, query, [program, city], [program_prediction, quote(query, city)]),
        EvaluationCase(82, query, [program], [program_prediction]),
    ]
    assert evaluate_predictions(pair, context_pairs=[(81, 82)])["context_pairs"]["rate"] == 1
    renamed_city = quote(query, finding(query, "городе", SCHEMA))
    pair[1] = EvaluationCase(82, query, [program], [program_prediction, renamed_city])
    assert evaluate_predictions(pair, context_pairs=[(81, 82)])["context_pairs"]["rate"] == 0


def test_human_explanation_scores_use_matched_and_all_separately():
    """Проверить оба знаменателя оценки пояснений и статус незавершённого ревью."""
    query = "Рассчитай бонус"
    gold = finding(query, "бонус", MISSING, "Нужна база начисления бонуса.")
    quote_result = quote(query, gold)
    cases = [
        EvaluationCase(1, query, [gold], [quote_result]),
        EvaluationCase(2, query, [gold], [{**quote_result, "missing_information": ""}]),
        EvaluationCase(3, query, [gold], [quote_result]),
        EvaluationCase(4, query, [gold], []),
    ]
    before = evaluate_predictions(cases)["missing_information"]
    assert before["pending"] == 2
    assert before["sufficient_among_all"] is None
    result = evaluate_predictions(
        cases, explanation_reviews={(1, 0): "sufficient", (3, 0): "incorrect"}
    )["missing_information"]
    assert result["matched"] == 3
    assert result["support"] == 4
    assert result["sufficient_among_matched"] == 1 / 3
    assert result["sufficient_among_all"] == 1 / 4
    assert [result[k] for k in ("sufficient", "incomplete", "incorrect")] == [1, 1, 1]
