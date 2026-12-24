"""Генерация числовых признаков фрагментов для линейной модели.

prepare_query_features выполняет подготовку, общую для разных фолдов.
LinearFeatureExtractor обучает словари на выбранной обучающей части и
строит разреженные матрицы из запроса, схемы и видимого контекста.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from ambiguity_parser.text_segmentation import iter_sentence_spans

from .candidate_generation import CandidateSpan, generate_candidate_spans
from .context_ranking import (
    CONTEXT_QUERY_VIEWS,
    CONTEXT_RANKERS,
    ContextCosines,
    ContextRankerName,
    e5_context_cosines,
    tfidf_context_cosines,
)
from .schema_matching import SchemaDiagnostic, SchemaMatcher, extract_schema_columns
from .tokenization import WORD_TOKENIZERS, WordTokenizerName, lexical_tokens

if TYPE_CHECKING:
    from ambiguity_parser.corpus.export import VisibleInput

    from .e5_encoder import E5Encoder

QUERY_TEXT_BLOCKS = ("fragment", "left", "right", "query")

_TEXT_MARKER_PATTERNS = {
    "number": re.compile(r"\d"),
    "comparison": re.compile(r"[<>=≤≥]"),
}


@dataclass(frozen=True)
class LinearFeatureOptions:
    """Настройки того, какие признаки получает линейный классификатор.

    max_words ограничивает длину кандидата. use_schema включает сравнение с
    колонками, schema_scores задаёт число лучших оценок, schema_cutoff — порог
    для подсчёта совпавших колонок.

    context_ranker выбирает TF-IDF или E5 для ранжирования предложений.
    context_scores и context_texts задают число оценок и текстовых векторов
    на один вид запроса. word_tokenizer действует на все
    словесные признаки TF-IDF. При E5 для схемы и контекста используется
    один энкодер.
    """

    max_words: int = 3
    schema_scores: int = 2
    schema_cutoff: float = 0.8
    context_scores: int = 2
    context_texts: int = 1
    use_schema: bool = True
    word_tokenizer: WordTokenizerName = "surface"
    context_ranker: ContextRankerName = "tfidf"

    def __post_init__(self) -> None:
        """Проверить размеры блоков, порог сходства и имена режимов.

        Неположительная длина окна или ширина блоков, недопустимый schema_cutoff
        и неизвестные режимы приводят к ValueError.
        """
        if min(self.max_words, self.schema_scores, self.context_scores, self.context_texts) < 1:
            raise ValueError("Размеры окон и число признаков должны быть положительными.")
        if not -1 <= self.schema_cutoff <= 1:
            raise ValueError("Порог косинусного сходства схемы должен быть в диапазоне [-1, 1].")
        if self.word_tokenizer not in WORD_TOKENIZERS:
            raise ValueError(f"Неизвестный словесный токенизатор {self.word_tokenizer!r}.")
        if self.context_ranker not in CONTEXT_RANKERS:
            raise ValueError(f"Неизвестный способ ранжирования {self.context_ranker!r}.")

    @property
    def requires_e5(self) -> bool:
        """Нужен ли общий энкодер для совпадений по схеме или по контексту."""
        return self.use_schema or self.context_ranker == "e5"


@dataclass(frozen=True)
class PreparedQuery:
    """Данные одного запроса до вычисления признаков по обученному словарю.

    query и candidates хранят исходный текст и фрагменты с координатами.
    context_sentences содержит отсортированные уникальные предложения контекста.
    schema_scores хранит матрицы сходства фрагмента и окна с колонками, а
    schema_diagnostics — результат диагностики DDL. При ранжировании E5 в
    context_cosines есть оценки сходства с контекстом по трём видам запроса.
    """

    query: str
    candidates: tuple[CandidateSpan, ...]
    context_sentences: tuple[str, ...]
    schema_scores: tuple[np.ndarray, ...] = ()
    schema_diagnostics: tuple[SchemaDiagnostic, ...] = ()
    context_cosines: ContextCosines | None = None


def _unique_context_sentences(parts: Sequence[str]) -> tuple[str, ...]:
    """Вернуть отсортированные непустые предложения из текстов parts.

    Краевые пробелы удаляются, точные повторы объединяются. Сортировка задаёт
    воспроизводимый порядок предложений с одинаковыми оценками сходства.
    """
    sentences = {
        part[start:end].strip()
        for part in parts
        for start, end in iter_sentence_spans(part)
        if part[start:end].strip()
    }
    return tuple(sorted(sentences, key=lambda sentence: (sentence.casefold(), sentence)))


def prepare_query_features(
    item: VisibleInput,
    max_words: int,
    matcher: SchemaMatcher | None = None,
    *,
    context_encoder: E5Encoder | None = None,
) -> PreparedQuery:
    """Подготовить кандидаты и фиксированные признаки по одному входу парсера.

    item — запрос и видимый контекст. max_words ограничивает длину фрагментов.
    matcher включает DDL-разбор и сходство с колонками. context_encoder включает
    замороженные оценки E5 по предложениям. Если переданы оба, они должны использовать
    один экземпляр энкодера, иначе возникает ValueError.

    Возвращает PreparedQuery с исходным текстом, кандидатами, предложениями
    и доступными оценками сходства. Эти данные не требуют обученного словаря
    и могут переиспользоваться в разных фолдах.
    """
    if (
        matcher is not None
        and context_encoder is not None
        and matcher.encoder is not context_encoder
    ):
        raise ValueError("Для схемы и контекста нужен один экземпляр E5Encoder.")
    query = item["query"]
    candidates = generate_candidate_spans(query, max_words)
    context_sentences = _unique_context_sentences(item["context"])
    fragments = [candidate.text for candidate in candidates]
    windows = [candidate.window for candidate in candidates]

    schema_scores: tuple[np.ndarray, ...] = ()
    diagnostics: tuple[SchemaDiagnostic, ...] = ()
    if matcher is not None:
        schema = extract_schema_columns(item["ddl"])
        schema_scores = matcher.similarities(schema, fragments, windows)
        diagnostics = schema.diagnostics

    context_cosines = None
    if context_encoder is not None:
        context_cosines = e5_context_cosines(
            context_encoder, fragments, windows, query, context_sentences
        )

    return PreparedQuery(
        query, candidates, context_sentences, schema_scores, diagnostics, context_cosines
    )


def _pad_top_scores(scores: np.ndarray, count: int) -> np.ndarray:
    """Дополнить двумерный массив scores справа нулями до count столбцов.

    Сохраняет порядок строк и значения переданных столбцов. count должен быть
    не меньше исходной ширины.
    """
    result = np.zeros((scores.shape[0], count), dtype=np.float32)
    result[:, : scores.shape[1]] = scores
    return result


def _schema_feature_block(scores: np.ndarray, options: LinearFeatureOptions) -> sparse.csr_matrix:
    """Построить разреженные признаки схемы по матрице «кандидат × колонка».

    Для каждой строки scores возвращает options.schema_scores лучших косинусов,
    разницу между двумя лучшими и число колонок строго выше schema_cutoff.
    Недостающие лучшие оценки дополняются нулями.
    """
    # Первые два поля нужны для разницы оценок, даже когда сохраняем только первое.
    head = np.sort(scores, axis=1)[:, ::-1][:, : max(2, options.schema_scores)]
    top = _pad_top_scores(head, max(2, options.schema_scores))
    gap = top[:, 0] - top[:, 1]
    matches = (scores > options.schema_cutoff).sum(axis=1)
    return sparse.csr_matrix(np.column_stack((top[:, : options.schema_scores], gap, matches)))


class LinearFeatureExtractor:
    """Обучает словари и строит признаки с одной строкой на кандидат.

    Использует одну конфигурацию LinearFeatureOptions для построения признаков.
    Сначала нужно вызвать fit на обучающих запросах, затем transform на нужных
    запросах. feature_names связывает столбцы результата с коэффициентами регрессии.
    """

    def __init__(self, options: LinearFeatureOptions) -> None:
        """Создать словесный и символьный TF-IDF для настроек options.

        Словесный блок использует униграммы и биграммы выбранного токенизатора.
        Символьный использует n-граммы длиной 3–5 по отдельным словам с учётом
        их границ. Словари обоих блоков заполняются при fit.
        """
        self.options = options
        self.word_vectorizer = TfidfVectorizer(
            tokenizer=WORD_TOKENIZERS[options.word_tokenizer],
            token_pattern=None,
            ngram_range=(1, 2),
            lowercase=False,
            dtype=np.float32,
        )
        self.character_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), dtype=np.float32
        )

    def fit(self, items: Sequence[PreparedQuery]) -> None:
        """Обучить словари и веса TF-IDF на подготовленных запросах items.

        Словесный векторизатор получает уникальные запросы и предложения контекста.
        Символьный использует нормализованные запросы. Метод меняет состояние
        экстрактора и выбрасывает ValueError, если среди запросов нет токенов.
        """
        queries = list(dict.fromkeys(item.query for item in items if lexical_tokens(item.query)))
        if not queries:
            raise ValueError("В обучающей части нет запросов со словами для TF-IDF.")
        sentences = dict.fromkeys(
            [*queries, *(s for item in items for s in item.context_sentences)]
        )
        self.word_vectorizer.fit(sentences)
        self.character_vectorizer.fit(self._normalize_chars(queries))

    @staticmethod
    def _normalize_chars(values: Sequence[str]) -> list[str]:
        """Унифицировать регистр и «ё» для символьных n-грамм."""
        return [value.casefold().replace("ё", "е") for value in values]

    def _ranked_context_feature_blocks(
        self,
        sentences: tuple[str, ...],
        word_views: tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix] | None,
        cosines: ContextCosines | None = None,
    ) -> list[sparse.csr_matrix]:
        """Собрать признаки сходства для общего видимого контекста.

        sentences содержит все предложения контекста. word_views передаёт TF-IDF
        фрагмента, окна и запроса, если готовые оценки cosines не переданы. При E5
        используются переданные cosines в том же порядке.

        Для каждого вида запроса возвращает матрицу лучших оценок и матрицы
        словесных векторов лучших предложений. Отсутствующие оценки заполняются нулями.
        При неположительном сходстве текстовый блок получает пустой вектор. Равные
        оценки сохраняют входной порядок предложений.
        """
        count = self.options.context_scores
        text_count = self.options.context_texts
        sentence_vectors = self.word_vectorizer.transform([*sentences, ""])
        if cosines is None:
            if word_views is None:
                raise ValueError("Для ранжирования контекста нужны подготовленные оценки E5.")
            cosines = tfidf_context_cosines(word_views, sentence_vectors[:-1])

        blocks = []
        for view in cosines:
            order = np.argsort(-view, axis=1, kind="stable")[:, : max(count, text_count)]
            ranked = np.take_along_axis(view, order, axis=1)
            blocks.append(sparse.csr_matrix(_pad_top_scores(ranked[:, :count], count)))
            for rank in range(text_count):
                choices = np.full(view.shape[0], len(sentences), dtype=np.intp)
                if rank < order.shape[1]:
                    choices = np.where(ranked[:, rank] > 0, order[:, rank], choices)
                blocks.append(sentence_vectors[choices, :])
        return blocks

    def _query_feature_blocks(self, item: PreparedQuery) -> list[sparse.csr_matrix]:
        """Вернуть список блоков признаков одного подготовленного запроса item.

        Собирает словесные, символьные и числовые признаки, затем признаки контекста
        и при необходимости схемы. Строки идут в порядке item.candidates, а блоки
        в порядке feature_names. Для E5 нужны подготовленные матрицы сходства.
        """
        candidates = item.candidates
        texts = (
            [candidate.text for candidate in candidates],
            [candidate.left for candidate in candidates],
            [candidate.right for candidate in candidates],
            [item.query] * len(candidates),
        )
        blocks = [self.word_vectorizer.transform(text) for text in texts]
        for text in (texts[0], texts[3]):
            blocks.append(self.character_vectorizer.transform(self._normalize_chars(text)))
        markers = [
            [bool(pattern.search(item_text)) for item_text in text]
            for text in texts
            for pattern in _TEXT_MARKER_PATTERNS.values()
        ]
        blocks.append(sparse.csr_matrix(np.asarray(markers, dtype=np.float32).T))

        if self.options.context_ranker == "tfidf":
            window = self.word_vectorizer.transform([candidate.window for candidate in candidates])
            views = (blocks[0], window, blocks[3])
            blocks.extend(self._ranked_context_feature_blocks(item.context_sentences, views))
        else:
            if item.context_cosines is None:
                raise ValueError("Для ранжирования контекста нужны подготовленные оценки E5.")
            blocks.extend(
                self._ranked_context_feature_blocks(
                    item.context_sentences, None, item.context_cosines
                )
            )

        if self.options.use_schema:
            if len(item.schema_scores) != 2:
                raise ValueError("Для прогноза нужны подготовленные признаки E5.")
            blocks.extend(
                _schema_feature_block(scores, self.options) for scores in item.schema_scores
            )
        return blocks

    def transform(self, items: Sequence[PreparedQuery]) -> sparse.csr_matrix:
        """Преобразовать подготовленные запросы в общую разреженную CSR-матрицу.

        Использует словари, построенные через fit. Строки сгруппированы по items
        и идут в порядке кандидатов каждого запроса. Столбцы соответствуют feature_names.
        Запросы без кандидатов не добавляют строк. Если весь пакет пуст, ширина матрицы
        по-прежнему соответствует обученному набору признаков.
        """
        matrices = [
            sparse.hstack(self._query_feature_blocks(item), format="csr", dtype=np.float64)
            for item in items
            if item.candidates
        ]
        if not matrices:
            return sparse.csr_matrix((0, len(self.feature_names())))
        return sparse.vstack(matrices, format="csr")

    def feature_names(self) -> list[str]:
        """Вернуть названия столбцов в порядке transform.

        Требует обученных векторизаторов. Имена включают исходный блок и вид признака,
        чтобы по коэффициенту модели можно было найти соответствующий столбец.
        """
        word_names = self.word_vectorizer.get_feature_names_out()
        char_names = self.character_vectorizer.get_feature_names_out()
        names = [f"{block}.word.{word}" for block in QUERY_TEXT_BLOCKS for word in word_names]
        names.extend(
            f"{block}.char.{gram}" for block in ("fragment", "query") for gram in char_names
        )
        names.extend(
            f"{block}.{marker}" for block in QUERY_TEXT_BLOCKS for marker in _TEXT_MARKER_PATTERNS
        )
        for view in CONTEXT_QUERY_VIEWS:
            prefix = f"context.{view}"
            names.extend(f"{prefix}.cosine.{i}" for i in range(1, self.options.context_scores + 1))
            for rank in range(1, self.options.context_texts + 1):
                names.extend(f"{prefix}.text.{rank}.{word}" for word in word_names)
        if self.options.use_schema:
            for view in CONTEXT_QUERY_VIEWS[:2]:
                prefix = f"schema.{view}"
                names.extend(
                    f"{prefix}.cosine.{i}" for i in range(1, self.options.schema_scores + 1)
                )
                names.extend((f"{prefix}.gap", f"{prefix}.count"))
        return names
