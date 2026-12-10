"""Сходство запроса с предложениями видимого контекста.

Фрагмент, окно вокруг него и полный запрос оцениваются отдельно. Результаты
в одном формате передаются экстрактору признаков независимо от способа
получения векторов.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy import sparse

if TYPE_CHECKING:
    from .e5_encoder import E5Encoder

ContextRankerName = Literal["tfidf", "e5"]
CONTEXT_RANKERS = ("tfidf", "e5")
CONTEXT_QUERY_VIEWS = ("fragment", "window", "query")

ContextCosines = tuple[np.ndarray, np.ndarray, np.ndarray]


def tfidf_context_cosines(
    query_views: tuple[sparse.csr_matrix, sparse.csr_matrix, sparse.csr_matrix],
    sentence_vectors: sparse.csr_matrix,
) -> ContextCosines:
    """Посчитать сходства фрагмента, окна и запроса с предложениями контекста.

    query_views содержит три матрицы в этом порядке, по строке на кандидата.
    sentence_vectors содержит по строке на предложение. Все векторы должны быть
    L2-нормированы и получены одним словесным TF-IDF.

    Возвращает три плотные матрицы. В каждой строка соответствует кандидату,
    столбец — предложению. Скалярное произведение этих векторов равно косинусу.
    """
    fragment, window, query = query_views
    sentence_vectors_t = sentence_vectors.T
    return (
        (fragment @ sentence_vectors_t).toarray(),
        (window @ sentence_vectors_t).toarray(),
        (query @ sentence_vectors_t).toarray(),
    )


def e5_context_cosines(
    encoder: E5Encoder,
    fragments: Sequence[str],
    windows: Sequence[str],
    query: str,
    sentences: Sequence[str],
) -> ContextCosines:
    """Оценить сходство запросов и контекста замороженным E5.

    encoder кодирует исходные тексты. fragments и windows содержат фрагменты
    и соответствующие окна в одном порядке. Полный текст query кодируется один
    раз. Каждый из этих входов получает роль query, предложения из sentences
    получают роль passage.

    Возвращает три матрицы в порядке фрагмент, окно, полный запрос. В каждой
    матрице строки соответствуют кандидатам, столбцы — предложениям. Оценки
    полного запроса общие для всех кандидатов. При пустых входах матрицы
    сохраняют форму (число кандидатов, число предложений).
    """
    candidate_count = len(fragments)
    if not candidate_count or not sentences:
        shape = (candidate_count, len(sentences))
        return (
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.float32),
            np.zeros(shape, dtype=np.float32),
        )

    query_vectors = encoder.encode([*fragments, *windows, query], "query")
    passage_vectors = encoder.encode(sentences, "passage")
    cosines = query_vectors @ passage_vectors.T
    return (
        cosines[:candidate_count],
        cosines[candidate_count : 2 * candidate_count],
        np.broadcast_to(cosines[-1:], (candidate_count, len(sentences))),
    )
