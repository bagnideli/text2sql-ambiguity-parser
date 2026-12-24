"""Признаки баланса и сводки без текстов запросов и эталонных ответов."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import TypedDict, cast

from ..export import VisibleInput, assemble_input
from ..models import ISSUE_LABELS, Corpus, Record
from .models import SELECTIONS, SplitPlan
from .validation import approved_records


@dataclass
class Profile:
    """Счётчики записей и наборы исходных схем для одного семейства."""

    counts: Counter[str]
    schemas: set[str]


def _signature(record: Record) -> set[tuple]:
    """Получить множество находок без внутренних комментариев."""
    return {(f.type, f.start, f.end, f.location_kind) for f in record.target or []}


def _length_band(length: int, limits: tuple[int, ...]) -> str:
    """Назвать интервал длины в символах по возрастающим нижним границам."""
    start = 0
    for limit in limits:
        if length < limit:
            return f"{start}–{limit - 1}" if start else f"до {limit - 1}"
        start = limit
    return f"{start}+"


def profiles(corpus: Corpus, batches: dict[int, str]) -> dict[int, Profile]:
    """Собрать признаки по принятым редакциям. Класс считаем раз на запрос.

    Эффект контекста измеряем только для пары с тем же текстом и DDL в одном
    семействе. Для остальных записей с контекстом оставляем отдельную категорию.
    """
    sources = {
        f.family_id: {ref.source_id for ref in f.references if ref.relation_status == "confirmed"}
        for f in corpus.families
    }
    rows: list[tuple[Record, VisibleInput]] = []
    for record in approved_records(corpus):
        entry = assemble_input(record, corpus)
        if "ddl" not in entry:
            raise ValueError(f"У записи №{record.record_id} устаревший формат входа.")
        rows.append((record, cast(VisibleInput, entry)))
    bare = {(r.family_id, v["query"], v["ddl"]): _signature(r) for r, v in rows if not v["context"]}
    result: dict[int, Profile] = {}
    for r, visible in rows:
        profile = result.setdefault(r.family_id, Profile(Counter(), set()))
        ddl = visible["ddl"]
        query = visible["query"]
        profile.schemas.add(ddl)
        counts = profile.counts
        counts["records"] += 1
        counts["clear"] += int(not r.target)
        counts["context"] += int(bool(visible["context"]))
        counts.update(sorted({f"class/{f.type}" for f in r.target or []}))
        counts[f"findings/{len(r.target or [])}"] += 1
        counts[f"batch/{batches.get(r.record_id, 'неизвестно')}"] += 1
        counts.update("source/" + s for s in sorted(sources[r.family_id] or {"без ссылки"}))
        counts["query/" + _length_band(len(query), (50, 100, 150))] += 1
        counts["ddl/" + _length_band(len(ddl), (500, 1000, 2000))] += 1
        if visible["context"]:
            base = bare.get((r.family_id, query, ddl))
            current = _signature(r)
            effect = "без пары"
            if base is not None:
                if current == base:
                    effect = "без изменений"
                elif current < base:
                    effect = "частичное разрешение" if current else "полное разрешение"
                else:
                    effect = "другие изменения"
            counts["effect/" + effect] += 1
    # Для повторяемых DDL учитываем концентрацию записей на одной схеме.
    frequency = Counter(s for profile in result.values() for s in profile.schemas)
    for r, v in rows:
        if frequency[v["ddl"]] > 1:
            result[r.family_id].counts["repeated_schema"] += 1
    return result


class Summary(TypedDict):
    """Счётчики по выборкам и число общих текстов DDL у Development и Test."""

    parts: dict[str, dict[str, int]]
    overlap: int


def summarize(data: dict[int, Profile], plan: SplitPlan) -> Summary:
    """Сравнить состав частей, включая ещё не назначенные принятые семейства."""
    parts: dict[str, dict[str, int]] = {}
    schemas: dict[str, set[str]] = defaultdict(set)
    for name in (*SELECTIONS, "unassigned", "total"):
        counts: Counter[str] = Counter()
        for family, profile in data.items():
            if (
                name == "total"
                or (name == "unassigned" and family not in plan.assignments)
                or (name in SELECTIONS and plan.includes(family, name))
            ):
                counts.update(profile.counts)
                counts["families"] += 1
                schemas[name].update(profile.schemas)
        counts["schemas"] = len(schemas[name])
        for key in [
            "records",
            "families",
            "clear",
            "context",
            *("class/" + c for c in ISSUE_LABELS),
        ]:
            counts.setdefault(key, 0)
        parts[name] = dict(sorted(counts.items()))
    return {"parts": parts, "overlap": len(schemas["development"] & schemas["test"])}
