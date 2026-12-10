"""Полный перебор коротких кандидатных фрагментов в запросе.

Кандидаты строятся до вычисления признаков по схеме и контексту. Точные
символьные границы используются в обучении, прогнозе и оценке покрытия.
"""

from dataclasses import dataclass

from ambiguity_parser.text_segmentation import find_word_spans, iter_sentence_spans


@dataclass(frozen=True)
class CandidateSpan:
    """Точный фрагмент запроса и его локальное окружение.

    start и end задают полуоткрытый диапазон символов, text содержит исходный
    срез. first_word и past_last_word — диапазон по токенам всего запроса,
    который используется при сравнении вложенных кандидатов.

    left и right — срезы по сторонам фрагмента с обрезанными краевыми пробелами.
    window — исходный срез от начала левого окружения до конца правого.
    """

    start: int
    end: int
    first_word: int
    past_last_word: int
    text: str
    left: str
    right: str
    window: str

    @property
    def span(self) -> tuple[int, int]:
        """Вернуть пару индексов для среза исходного текста."""
        return self.start, self.end


def generate_candidate_spans(
    query: str, max_words: int = 3, context_words: int = 4
) -> tuple[CandidateSpan, ...]:
    """Построить кандидаты для классификатора по исходному тексту query.

    max_words ограничивает длину фрагмента в токенах. context_words ограничивает
    окружение с каждой стороны. Фрагмент и окружение остаются в одном предложении.

    Возвращает кортеж CandidateSpan в порядке исходных позиций. При одинаковом
    начале короткие кандидаты идут первыми. Запрос без токенов даёт пустой кортеж.
    При max_words < 1 или context_words < 0 выбрасывается ValueError.
    """
    if max_words < 1 or context_words < 0:
        raise ValueError(
            "Максимум слов должен быть положительным, размер окружения — неотрицательным."
        )
    candidates = []
    word_offset = 0
    for sentence_start, sentence_end in iter_sentence_spans(query):
        tokens = find_word_spans(query, sentence_start, sentence_end)
        for first, word in enumerate(tokens):
            left_start = tokens[max(0, first - context_words)].start
            for last in range(first, min(first + max_words, len(tokens))):
                end = tokens[last].end
                right_end = tokens[min(last + context_words, len(tokens) - 1)].end
                candidates.append(
                    CandidateSpan(
                        start=word.start,
                        end=end,
                        first_word=word_offset + first,
                        past_last_word=word_offset + last + 1,
                        text=query[word.start : end],
                        left=query[left_start : word.start].strip(),
                        right=query[end:right_end].strip(),
                        window=query[left_start:right_end],
                    )
                )
        word_offset += len(tokens)
    return tuple(candidates)
