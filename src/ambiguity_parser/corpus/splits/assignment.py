"""Воспроизводимое распределение целых групп с сохранением прежних назначений."""

from collections import Counter
from random import Random

from .models import PARTS, Split, SplitPlan
from .statistics import Profile
from .validation import group_assignments

# Веса штрафов за отклонения от долей. Число примеров важнее каждого частного
# признака. Одно наблюдение редкого признака не должно перевешивать целую группу.
WEIGHTS = {
    "records": 80,
    "clear": 12,
    "class": 8,
    "context": 7,
    "findings": 3,
    "batch": 3,
    "source": 3,
    "query": 1,
    "ddl": 1,
    "effect": 1,
    "repeated_schema": 2,
}


def assign(data: dict[int, Profile], groups: dict[int, int], previous: SplitPlan) -> SplitPlan:
    """Распределить новые группы и присоединить родственников к существующим.

    Для нескольких порядков обхода минимизируем взвешенную сумму квадратов
    отклонений счётчиков от цели. Жадный шаг оценивает только изменение штрафа
    затронутых признаков. Возвращаем лучший план без записи на диск.
    """
    fixed = group_assignments(previous, groups)
    vectors: dict[int, Counter[str]] = {}
    totals: Counter[str] = Counter()
    for family in sorted(data):
        counts = data[family].counts
        vectors.setdefault(groups[family], Counter()).update(counts)
        totals.update(counts)
    pending = sorted(set(vectors) - fixed.keys())
    # Приводим вклад счётчиков разных порядков к сопоставимому масштабу.
    weights = {k: WEIGHTS[k.split("/")[0]] / max(v, 9) for k, v in totals.items()}
    offsets = {
        part: {k: -n * ratio / sum(previous.ratios) for k, n in totals.items()}
        for part, ratio in zip(PARTS, previous.ratios, strict=True)
    }
    for group, part in fixed.items():
        for key, count in vectors.get(group, Counter()).items():
            offsets[part][key] += count

    rng = Random(previous.seed)
    best = fixed.copy()
    minimum = float("inf")
    for trial in range(32 if pending else 1):
        choices = fixed.copy()
        differences = {part: dict(values) for part, values in offsets.items()}
        rng.shuffle(pending)
        if trial % 2 == 0:
            pending.sort(key=lambda g: -vectors[g]["records"])
        for group in pending:
            vector = vectors[group]
            cost = {
                part: sum(
                    weights[k] * n * (2 * differences[part][k] + n) for k, n in vector.items()
                )
                for part in PARTS
            }
            chosen: Split = min(PARTS, key=cost.__getitem__)
            choices[group] = chosen
            for key, count in vector.items():
                differences[chosen][key] += count
        score = sum(weights[k] * v * v for delta in differences.values() for k, v in delta.items())
        if score < minimum:
            minimum, best = score, choices

    _refine(best, pending, offsets, vectors, weights, rng)
    result = previous.assignments.copy()
    for family in sorted(data):
        result[family] = best[groups[family]]
    return previous.model_copy(update={"assignments": dict(sorted(result.items()))})


def _refine(
    best: dict[int, Split],
    pending: list[int],
    offsets: dict[Split, dict[str, float]],
    vectors: dict[int, Counter[str]],
    weights: dict[str, float],
    rng: Random,
) -> None:
    """Улучшить жадный план обменами пар новых групп без переноса старых семейств."""
    differences = {part: dict(values) for part, values in offsets.items()}
    for group in pending:
        for key, count in vectors[group].items():
            differences[best[group]][key] += count
    for _ in range(6):
        improved = False
        rng.shuffle(pending)
        for i, left in enumerate(pending):
            a = best[left]
            # Ограничиваем число соседей для крупных пополнений корпуса.
            neighbors = pending[i + 1 : i + 101]
            for right in neighbors:
                b = best[right]
                if a == b:
                    continue
                delta = vectors[left].copy()
                delta.subtract(vectors[right])
                # При переносе d из A в B меняется сумма двух квадратов.
                change = sum(
                    weights[k] * n * (differences[b][k] - differences[a][k] + n)
                    for k, n in delta.items()
                    if n
                )
                if change < -1e-9:
                    for k, n in delta.items():
                        differences[a][k] -= n
                        differences[b][k] += n
                    best[left], best[right] = b, a
                    improved = True
                    break
        if not improved:
            break
