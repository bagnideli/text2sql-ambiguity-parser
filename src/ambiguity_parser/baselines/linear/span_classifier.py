"""Бинарная регрессия для каждого класса и сборка ответа по контракту парсера."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from sklearn.linear_model import LogisticRegression

from ambiguity_parser.corpus.export import quote
from ambiguity_parser.corpus.models import ISSUE_LABELS, Finding, IssueType

from .candidate_generation import CandidateSpan
from .feature_extraction import (
    LinearFeatureExtractor,
    LinearFeatureOptions,
    PreparedQuery,
    prepare_query_features,
)
from .schema_matching import SchemaMatcher

if TYPE_CHECKING:
    from ambiguity_parser.corpus.export import VisibleInput

    from .e5_encoder import E5Encoder

CLASSES = cast(tuple[IssueType, ...], tuple(ISSUE_LABELS))
_FEATURE_FORMAT_VERSION = 2


@dataclass(frozen=True)
class SpanClassifierOptions:
    """Настройки обучения регрессий и отбора находок.

    c задаёт параметр C логистической регрессии. balanced включает балансировку
    весов классов отдельно в каждой бинарной задаче. threshold — минимальная
    оценка, с которой окно может попасть в ответ.
    """

    c: float = 1.0
    balanced: bool = True
    threshold: float = 0.5

    def __post_init__(self) -> None:
        """Проверить положительный C и порог от 0 до 1 включительно.

        При выходе параметров за допустимые пределы выбрасывается ValueError.
        """
        if self.c <= 0 or not 0 <= self.threshold <= 1:
            raise ValueError("Нужны C > 0 и порог предсказания от 0 до 1.")


@dataclass(frozen=True)
class _ScoredCandidate:
    """Окно запроса с выбранным классом label и его оценкой score для отбора."""

    candidate: CandidateSpan
    label: IssueType
    score: float


def _nearly_nested_spans(left: CandidateSpan, right: CandidateSpan) -> bool:
    """Проверить, вложены ли два окна с разницей до одного токена на каждом крае.

    left и right — кандидаты с индексами токенов в одном запросе. Проверка
    симметрична относительно порядка окон.
    """
    if left.first_word > right.first_word:
        left, right = right, left
    if left.first_word == right.first_word and left.past_last_word < right.past_last_word:
        left, right = right, left
    return (
        left.first_word <= right.first_word <= left.first_word + 1
        and left.past_last_word - 1 <= right.past_last_word <= left.past_last_word
    )


def _select_distinct_findings(
    query: PreparedQuery, scores: np.ndarray, threshold: float
) -> list[_ScoredCandidate]:
    """Отобрать по одному классу на кандидат и убрать близкие дубли.

    query содержит кандидаты. scores — матрица с кандидатами по строкам и
    классами CLASSES по столбцам. Для каждого кандидата выбирается класс с
    наибольшей оценкой. Оценка должна быть не ниже threshold.

    Вложенные окна одного класса с разницей до одного слова на край конкурируют
    по оценке, затем по минимальной длине. Возвращает список _ScoredCandidate
    в порядке координат.
    """
    if not query.candidates:
        return []
    best = scores.argmax(axis=1)
    proposed = [
        _ScoredCandidate(candidate, CLASSES[class_index], float(scores[index, class_index]))
        for index, (candidate, class_index) in enumerate(zip(query.candidates, best, strict=True))
        if scores[index, class_index] >= threshold
    ]
    proposed.sort(
        key=lambda item: (
            -item.score,
            item.candidate.past_last_word - item.candidate.first_word,
            item.candidate.start,
            item.candidate.end,
        )
    )
    selected: list[_ScoredCandidate] = []
    for item in proposed:
        if not any(
            old.label == item.label and _nearly_nested_spans(old.candidate, item.candidate)
            for old in selected
        ):
            selected.append(item)
    return sorted(selected, key=lambda item: item.candidate.span)


def _candidate_to_finding(item: _ScoredCandidate) -> Finding:
    """Вернуть внутреннюю Finding из кандидата с выбранным классом.

    Сохраняет диапазон и класс. Для missing_knowledge создаёт anchor и нейтральное
    пояснение с цитатой. Для остальных классов создаёт problem_span.
    """
    candidate = item.candidate
    is_anchor = item.label == "missing_knowledge"
    explanation = (
        f"Уточни, какого сведения не хватает для интерпретации фрагмента «{candidate.text}»."
        if is_anchor
        else None
    )
    return Finding(
        start=candidate.start,
        end=candidate.end,
        type=item.label,
        location_kind="anchor" if is_anchor else "problem_span",
        missing_information=explanation,
    )


class LinearSpanClassifier:
    """Обучает бинарную регрессию на каждый класс и собирает ответ парсера.

    Хранит параметры признаков, обученные векторизаторы и регрессии. fit принимает
    подготовленные кандидаты и координатный эталон. predict принимает видимый вход
    и при необходимости общий экземпляр E5Encoder. Для уже подготовленных запросов
    используется predict_many.
    """

    def __init__(
        self,
        feature_options: LinearFeatureOptions | None = None,
        model_options: SpanClassifierOptions | None = None,
    ) -> None:
        """Создать необученную модель для feature_options и model_options.

        При None применяются стандартные параметры признаков или регрессии.
        До прогноза нужно вызвать fit.
        """
        self.features = LinearFeatureExtractor(feature_options or LinearFeatureOptions())
        self.options = model_options or SpanClassifierOptions()
        self.classifiers: dict[str, LogisticRegression] = {}
        self.fitted = False

    @property
    def missing_classes(self) -> tuple[str, ...]:
        """Вернуть коды классов CLASSES без обученного классификатора.

        После fit сюда попадают классы, для которых в обучающей части наблюдались
        метки только одного знака. До обучения список включает все классы.
        """
        return tuple(label for label in CLASSES if label not in self.classifiers)

    def fit(
        self,
        items: Sequence[PreparedQuery],
        targets: Sequence[Sequence[Finding]],
    ) -> None:
        """Переобучить векторизаторы и бинарные регрессии на указанных примерах.

        items — подготовленные запросы, targets — последовательность эталонных
        находок в том же порядке. Кандидат получает положительную метку при точном
        совпадении диапазона и класса. Для обучения каждой регрессии нужны примеры
        обоих знаков. Метод заменяет состояние модели, сохранённое прежним fit.
        """
        self.fitted = False
        self.classifiers.clear()
        self.features.fit(items)
        matrix = self.features.transform(items)
        if matrix.shape[0] == 0:
            raise ValueError("В обучающей части нет кандидатных фрагментов.")
        labels: list[list[bool]] = []
        for item, target in zip(items, targets, strict=True):
            gold = {(finding.start, finding.end, finding.type) for finding in target}
            labels.extend(
                [(*candidate.span, label) in gold for label in CLASSES]
                for candidate in item.candidates
            )
        targets_by_class = np.asarray(labels, dtype=np.bool_)

        for index, label in enumerate(CLASSES):
            values = targets_by_class[:, index]
            if not values.any() or values.all():
                continue
            classifier = LogisticRegression(
                C=self.options.c,
                class_weight="balanced" if self.options.balanced else None,
                max_iter=1000,
            )
            classifier.fit(matrix, values)
            self.classifiers[label] = classifier
        self.fitted = True
        self.feature_format_version = _FEATURE_FORMAT_VERSION

    def score_candidates(self, items: Sequence[PreparedQuery]) -> list[np.ndarray]:
        """Оценить классы всех кандидатов в подготовленных items.

        Требует вызова fit. Возвращает список матриц, по одной на запрос, в исходном
        порядке. Строки соответствуют кандидатам, столбцы — кодам CLASSES. Значение
        -1 обозначает отсутствие обученной регрессии для данного класса.
        """
        if not self.fitted:
            raise ValueError("Сначала обучите линейный бейслайн.")
        if getattr(self, "feature_format_version", None) != _FEATURE_FORMAT_VERSION:
            raise ValueError("Модель обучена на прежнем формате признаков. Переобучите её.")
        matrix = self.features.transform(items)
        scores = np.full((matrix.shape[0], len(CLASSES)), -1.0)
        if matrix.shape[0]:
            for index, label in enumerate(CLASSES):
                classifier = self.classifiers.get(label)
                if classifier is not None:
                    scores[:, index] = classifier.predict_proba(matrix)[:, 1]
        boundaries = np.cumsum([len(item.candidates) for item in items], dtype=np.intp)
        return list(np.split(scores, boundaries[:-1])) if items else []

    def prediction_from_scores(
        self, item: PreparedQuery, scores: np.ndarray, *, threshold: float | None = None
    ) -> list[dict]:
        """Собрать внешний ответ по готовым оценкам кандидатов одного запроса.

        item содержит исходный запрос и упорядоченные кандидаты. scores содержит их
        оценки по классам CLASSES. threshold при наличии заменяет порог модели.
        Возвращает список объектов парсера с text, prefix, suffix, type,
        location_kind и missing_information. При отсутствии подходящих окон
        возвращает [].
        """
        cutoff = self.options.threshold if threshold is None else threshold
        if not 0 <= cutoff <= 1:
            raise ValueError("Порог предсказания должен быть от 0 до 1.")
        selected = _select_distinct_findings(item, scores, cutoff)
        return [quote(item.query, _candidate_to_finding(finding)) for finding in selected]

    def predict_many(
        self, items: Sequence[PreparedQuery], *, threshold: float | None = None
    ) -> list[list[dict]]:
        """Вернуть ответы для подготовленных запросов items в исходном порядке.

        Оценивает кандидаты обученной моделью и для каждого запроса вызывает
        prediction_from_scores. threshold при наличии заменяет общий порог модели
        для всего пакета. Результат содержит по одному списку находок на запрос.
        """
        return [
            self.prediction_from_scores(item, scores, threshold=threshold)
            for item, scores in zip(items, self.score_candidates(items), strict=True)
        ]

    def predict(
        self,
        item: VisibleInput,
        *,
        encoder: E5Encoder | None = None,
    ) -> list[dict]:
        """Вернуть внешний ответ на один исходный запрос с видимым контекстом.

        item — VisibleInput с полями query, ddl и context. Метод сам генерирует кандидаты
        и подготавливает признаки по сохранённой конфигурации обученной модели.
        Параметр encoder обязателен, если включено сопоставление со схемой или
        ранжирование контекста через E5.

        Возвращает список словарей с точной цитатой, окружением, классом, видом
        локализации и пояснением для якоря. Без найденных проблем возвращает [].
        """
        options = self.features.options
        if options.requires_e5 and encoder is None:
            raise ValueError("Для признаков выбранной модели нужен E5Encoder.")
        matcher = SchemaMatcher(encoder) if options.use_schema and encoder is not None else None
        prepared = prepare_query_features(
            item,
            options.max_words,
            matcher,
            context_encoder=encoder if options.context_ranker == "e5" else None,
        )
        return self.predict_many([prepared])[0]

    def feature_weight_extremes(self, limit: int = 12) -> dict:
        """Вернуть крайние коэффициенты обученных регрессий по классам.

        limit задаёт число весов с каждого края. Для каждого класса возвращает
        positive и negative, то есть списки пар (имя признака, вес) от верхнего
        и нижнего краёв сортировки. Знак отдельного веса определяется моделью.
        """
        names = self.features.feature_names()
        output = {}
        for label, model in self.classifiers.items():
            weights = model.coef_[0]
            ordered = np.argsort(weights)
            output[label] = {
                "positive": [(names[i], float(weights[i])) for i in ordered[::-1][:limit]],
                "negative": [(names[i], float(weights[i])) for i in ordered[:limit]],
            }
        return output
