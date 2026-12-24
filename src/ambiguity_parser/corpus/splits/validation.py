"""Инварианты разбиения и отбор актуальных принятых редакций."""

from ..models import Corpus, Record
from .models import Reviewer, Selection, Split, SplitPlan


def approved_records(corpus: Corpus) -> list[Record]:
    """Отобрать актуальные принятые редакции без возврата к прошлой разметке."""
    return [r for r in corpus.latest() if r.metadata.status == "approved"]


def group_assignments(plan: SplitPlan, groups: dict[int, int]) -> dict[int, Split]:
    """Проверить принадлежность семейства реестру и единственность части у группы."""
    result: dict[int, Split] = {}
    owners: dict[int, int] = {}
    for family, part in plan.assignments.items():
        if family not in groups:
            raise ValueError(f"В разбиении есть неизвестное семейство №{family}.")
        group = groups[family]
        if result.setdefault(group, part) != part:
            raise ValueError(
                f"Связанные семейства №{owners[group]} ({result[group]}) и №{family} "
                f"({part}) попали в разные выборки. Нужен ручной разбор."
            )
        owners[group] = family
    return result


def require_reviewed(corpus: Corpus) -> None:
    """Разрешить назначение только после завершения ревью партии."""
    pending = sum(r.metadata.status not in {"approved", "rejected"} for r in corpus.latest())
    if pending:
        raise ValueError(f"Сначала завершите ревью. Осталось записей: {pending}.")


def select_records(
    corpus: Corpus, plan: SplitPlan, selection: Selection, reviewer: Reviewer
) -> list[Record]:
    """Отобрать примеры после проверки полноты разбиения, затем фильтровать по ревью."""
    records = approved_records(corpus)
    missing = {r.family_id for r in records}.difference(plan.assignments)
    if missing:
        raise ValueError(f"Сначала распределите принятые семейства: {sorted(missing)}.")
    return [
        r
        for r in records
        if plan.includes(r.family_id, selection)
        and (reviewer == "all" or r.metadata.reviews[-1].reviewer_type == reviewer)
    ]
