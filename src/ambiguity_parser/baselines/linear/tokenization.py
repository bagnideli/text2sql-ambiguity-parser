"""Варианты словесной токенизации для TF-IDF линейного бейслайна."""

import re
from functools import cache, lru_cache
from typing import Literal

from ambiguity_parser.text_segmentation import find_word_spans

WordTokenizerName = Literal["surface", "lemma"]

_RUSSIAN_WORD = re.compile(r"[а-яё]+(?:[-‑][а-яё]+)*")


def lexical_tokens(text: str) -> list[str]:
    """Выделить словесные токены из исходной строки text для режима surface.

    Использует границы генератора кандидатов и нормализует регистр и «ё».
    Словоформы сохраняют окончания, а даты и числа с внутренними разделителями
    остаются едиными токенами. Возвращает список в порядке появления, с повторами
    и короткими словами.
    """
    return [
        text[span.start : span.end].casefold().replace("ё", "е") for span in find_word_spans(text)
    ]


@cache
def _russian_morph_analyzer():
    """Вернуть общий русский MorphAnalyzer из pymorphy3.

    Анализатор создаётся при первом запросе леммы русского слова и переиспользуется.
    В режиме surface зависимость от pymorphy3 при токенизации не загружается.
    """
    from pymorphy3 import MorphAnalyzer

    return MorphAnalyzer(lang="ru")


@lru_cache(maxsize=16384)
def _russian_normal_form(token: str) -> str:
    """Вернуть нормальную форму одного токена после lexical_tokens.

    Для русского слова берётся первый морфологический разбор pymorphy3. Другие
    токены возвращаются как есть. Результаты сохраняются в ограниченном кэше.
    """
    if not _RUSSIAN_WORD.fullmatch(token):
        return token
    return _russian_morph_analyzer().parse(token)[0].normal_form.casefold().replace("ё", "е")


def lemmatized_tokens(text: str) -> list[str]:
    """Преобразовать исходный text в список токенов для режима lemma.

    Сначала вызывается lexical_tokens. Русские словоформы приводятся к начальной
    форме, например «остатку» и «остаткам» дают «остаток». Даты, числа и токены
    с латинскими буквами сохраняют вид после lexical_tokens. Порядок и повторы
    сохраняются. Разбор каждого слова выполняется отдельно, поэтому у омонимов
    берётся первый словарный вариант.
    """
    return [_russian_normal_form(token) for token in lexical_tokens(text)]


WORD_TOKENIZERS = {"surface": lexical_tokens, "lemma": lemmatized_tokens}
