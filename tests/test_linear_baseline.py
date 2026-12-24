"""Проверки генерации, независимости признаков и обучения линейного бейслайна."""

import pytest

pytest.importorskip("optuna")
pytest.importorskip("onnxruntime")

import numpy as np

from ambiguity_parser.baselines.linear.candidate_generation import generate_candidate_spans
from ambiguity_parser.baselines.linear.corpus_snapshot import (
    CorpusSnapshot,
    SnapshotExample,
    find_context_contrast_pairs,
)
from ambiguity_parser.baselines.linear.feature_extraction import (
    LinearFeatureExtractor,
    LinearFeatureOptions,
    prepare_query_features,
)
from ambiguity_parser.baselines.linear.schema_matching import SchemaMatcher, extract_schema_columns
from ambiguity_parser.baselines.linear.span_classifier import (
    CLASSES,
    LinearSpanClassifier,
    _select_distinct_findings,
)
from ambiguity_parser.baselines.linear.train_and_evaluate import grouped_fold_indices
from ambiguity_parser.corpus.models import Finding
from ambiguity_parser.evaluation.prediction_validation import parse_prediction_output


def visible(query, *, ddl="", context=()):
    """Собрать тестовый VisibleInput с исходным query и необязательным контекстом."""
    return {
        "query": query,
        "ddl": ddl,
        "context": list(context),
    }


def test_windows_keep_original_spans_and_stay_inside_sentences():
    """Проверить сохранение исходных границ, целой даты и разделения предложений."""
    query = "До 04/05/2018 включительно. Покажи записи."
    candidates = generate_candidate_spans(query)
    texts = {item.text for item in candidates}
    assert "04/05/2018" in texts
    assert "До 04/05/2018 включительно" in texts
    assert "включительно. Покажи" not in texts
    assert all(query[item.start : item.end] == item.text for item in candidates)


def test_schema_handles_quoted_sql_and_recovers_malformed_constraints():
    """Проверить идентификаторы в кавычках, дубликаты и резервный разбор DDL."""
    database = """
    -- CREATE TABLE ghost (fake INTEGER);
    CREATE TABLE main."order events" (CreatedAt TEXT DEFAULT ');', amount DECIMAL(10, 2));
    CREATE TABLE main."order events" (CreatedAt TEXT, amount DECIMAL(10, 2));
    CREATE TABLE archive."order events" (CreatedAt TEXT);
    CREATE TABLE broken (
        parent_id INTEGER,
        score INTEGER,
        PRIMARY KEY (parent_id)
        FOREIGN KEY (parent_id) REFERENCES parents(id)
    );
    """
    parsed = extract_schema_columns(database)
    assert {(item.table, item.name) for item in parsed.columns} == {
        ("main.order events", "CreatedAt"),
        ("main.order events", "amount"),
        ("archive.order events", "CreatedAt"),
        ("broken", "parent_id"),
        ("broken", "score"),
    }
    assert parsed.columns[0].search_text == "created at"
    [diagnostic] = parsed.diagnostics
    assert diagnostic.code == "fallback_columns"
    assert diagnostic.recovered == ("parent_id", "score")


def test_unclosed_ddl_does_not_eat_the_next_table():
    """Проверить, что после незакрытого объявления можно прочитать следующую таблицу."""
    parsed = extract_schema_columns(
        "CREATE TABLE broken (id INTEGER; CREATE TABLE valid (city TEXT);"
    )
    assert [(item.table, item.name) for item in parsed.columns] == [("valid", "city")]
    assert parsed.diagnostics[0].code == "unclosed_ddl"


def test_schema_cosine_uses_two_independent_query_views():
    """Проверить независимые оценки фрагмента и окна на заранее заданных векторах."""

    class FixedEncoder:
        """Тестовый энкодер с фиксированными векторами для запроса и двух колонок."""

        def encode(self, texts, role):
            if role == "passage":
                assert texts == ["city", "paid at"]
                return np.eye(2)
            assert texts == ["город", "покажи город оплаты"]
            return np.array([[1.0, 0.0], [0.6, 0.8]])

    matcher = SchemaMatcher(FixedEncoder())
    schema = extract_schema_columns("CREATE TABLE orders (city TEXT, paid_at TEXT);")
    fragment, window = matcher.similarities(schema, ["город"], ["покажи город оплаты"])
    np.testing.assert_array_equal(fragment, [[1.0, 0.0]])
    np.testing.assert_array_equal(window, [[0.6, 0.8]])


def test_each_context_query_view_has_its_own_feature_columns():
    """Проверить ранжирование общего контекста по трём видам запроса и изоляцию словаря."""
    query = "Объясни бонус по остатку. Покажи новый итоговый отчёт филиала за ноябрь."
    item = prepare_query_features(
        visible(
            query,
            context=[
                "Бонус. Объясни бонус по остатку. Покажи новый итоговый отчёт филиала за ноябрь.",
                "Бонус в этом дополнении.",
            ],
        ),
        3,
    )
    features = LinearFeatureExtractor(LinearFeatureOptions(use_schema=False))
    features.fit([item])
    matrix = features.transform([item])
    names = {name: index for index, name in enumerate(features.feature_names())}
    row = next(
        index for index, candidate in enumerate(item.candidates) if candidate.text == "бонус"
    )

    assert matrix.shape == (len(item.candidates), len(names))
    assert matrix[row, names["fragment.word.бонус"]] > 0
    assert matrix[row, names["left.word.бонус"]] == 0
    assert matrix[row, names["context.fragment.text.1.объясни"]] == 0
    assert matrix[row, names["context.window.text.1.объясни"]] > 0
    assert matrix[row, names["context.query.text.1.ноябрь"]] > 0
    assert "Бонус в этом дополнении." in item.context_sentences

    held_out = prepare_query_features(visible("невидимыйтермин", context=["новыйдокумент"]), 3)
    features.transform([held_out])
    assert "невидимыйтермин" not in features.word_vectorizer.vocabulary_
    assert "новыйдокумент" not in features.word_vectorizer.vocabulary_
    without_context = features.transform([prepare_query_features(visible(query), 3)])
    columns = [index for name, index in names.items() if name.startswith("context.")]
    assert without_context.shape == matrix.shape
    assert without_context[:, columns].nnz == 0


def test_highest_scoring_class_only_and_nested_same_class_deduplicated():
    """Проверить выбор класса с максимальной оценкой и удаление дублей одного класса."""
    item = prepare_query_features(visible("Покажи разовый бонус клиенту"), 3)
    scores = np.zeros((len(item.candidates), len(CLASSES)))
    index = {candidate.text: i for i, candidate in enumerate(item.candidates)}
    lexical, missing = CLASSES.index("lexical_ambiguity"), CLASSES.index("missing_knowledge")
    scores[index["бонус"], [lexical, missing]] = [0.7, 0.8]
    scores[index["разовый бонус"], missing] = 0.8
    scores[index["бонус клиенту"], lexical] = 0.75
    selected = _select_distinct_findings(item, scores, threshold=0.5)
    assert [(hit.candidate.text, hit.label) for hit in selected] == [
        ("бонус", "missing_knowledge"),
        ("бонус клиенту", "lexical_ambiguity"),
    ]


def test_toy_model_round_trip_and_neutral_missing_information():
    """Проверить путь от эталона до разбора предсказания с нейтральным пояснением."""
    inputs = [visible(query) for query in ("Рассчитай бонус", "Покажи сумму", "Покажи клиентов")]
    gold = Finding(
        start=10,
        end=15,
        type="missing_knowledge",
        location_kind="anchor",
        missing_information="Правило расчёта бонуса.",
    )
    model = LinearSpanClassifier(LinearFeatureOptions(use_schema=False))
    model.fit([prepare_query_features(item, 3) for item in inputs], [[gold], [], []])
    output = parse_prediction_output(inputs[0]["query"], model.predict(inputs[0]))
    assert output.errors == ()
    [hit] = output.findings
    assert (hit.start, hit.end, hit.type) == (gold.start, gold.end, gold.type)
    assert hit.missing_information and "бонус" in hit.missing_information
    assert "Правило расчёта" not in hit.missing_information


def test_snapshot_round_trip_and_related_groups_are_kept_together(tmp_path):
    """Проверить чтение сохранённого снимка и совместное разбиение родственных групп."""
    examples = tuple(
        SnapshotExample(i, 1, i, group, None, visible(f"Запрос {i}"), ())
        for i, group in enumerate([1, 1, 2, 2, 3, 3], start=1)
    )
    path = tmp_path / "snapshot.json"
    CorpusSnapshot("token", examples).write(path)
    restored = CorpusSnapshot.read(path)
    assert restored.examples == examples
    seen: list[int] = []
    for training, validation in grouped_fold_indices(examples, tuple(range(6)), 3):
        assert not {examples[i].group_id for i in training}.intersection(
            examples[i].group_id for i in validation
        )
        seen.extend(validation)
    assert sorted(seen) == list(range(6))


def test_context_contrast_pairs_require_same_ddl_and_changed_findings():
    """В пару входят варианты одной схемы с изменившимися контекстом и эталоном."""
    query = "Недавние заказы"
    ddl = "CREATE TABLE orders (id INTEGER, created_at TEXT);"
    missing = Finding(start=0, end=8, type="semantic_ambiguity", location_kind="problem_span")
    ambiguous = SnapshotExample(1, 1, 1, 1, None, visible(query, ddl=ddl), (missing,))
    resolved = SnapshotExample(
        2, 1, 1, 1, None, visible(query, ddl=ddl, context=["Уточнение: за 7 дней."]), ()
    )
    other_schema = SnapshotExample(
        3,
        1,
        1,
        1,
        None,
        visible(query, ddl="CREATE TABLE orders (id INTEGER);", context=["7 дней."]),
        (),
    )
    assert find_context_contrast_pairs([resolved, other_schema, ambiguous]) == ((1, 2),)
