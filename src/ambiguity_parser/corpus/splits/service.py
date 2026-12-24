"""Общие операции интерфейса ревью, CLI, экспорта и обучения."""

import hashlib
import json
from typing import Any

from ..export import export_examples
from ..models import Corpus, Record
from ..service import ensure_valid
from ..storage import ConflictError, Store
from .assignment import assign
from .grouping import group_related_families
from .models import Reviewer, Selection, SplitPlan
from .statistics import profiles, summarize
from .storage import batch_names, read_plan, save_plan
from .validation import group_assignments, require_reviewed, select_records


def inspect_splits(
    store: Store, *, preview: bool = False, confirm: str | None = None, seed: int | None = None
) -> dict[str, Any]:
    """Показать текущее распределение либо предложение по всему корпусу.

    confirm содержит отпечаток проверенного предпросмотра. Перед записью повторно
    вычисляем предложение под блокировкой и сверяем оба состояния и статистику.
    Выбор seed разрешён только при первом распределении.
    """
    if confirm is not None and not preview:
        raise ValueError("Для сохранения нужен предпросмотр.")
    with store.locked():
        corpus = store.load()
        ensure_valid(corpus, store)
        token = store.token()
        plan = read_plan(store)
        if seed is not None:
            if plan.assignments and seed != plan.seed:
                raise ValueError("Менять seed сохранённого разбиения нельзя.")
            plan = SplitPlan(seed=seed, assignments=plan.assignments, ratios=plan.ratios)
        groups = group_related_families(corpus)
        group_assignments(plan, groups)
        data = profiles(corpus, batch_names(store.paths.corpus.parent / "batches"))
        result: dict[str, Any] = {
            "corpus_token": token,
            "groups": len(set(groups.values())),
            "current": summarize(data, plan),
            "plan": plan.model_dump(mode="json"),
            "unassigned": sorted(set(data) - plan.assignments.keys()),
        }
        if preview:
            require_reviewed(corpus)
            if not data:
                raise ValueError("Нет принятых записей для распределения.")
            proposed = assign(data, groups, plan)
            group_assignments(proposed, groups)
            result["proposed"] = proposed.model_dump(mode="json")
            result["after"] = summarize(data, proposed)
            raw = json.dumps(result, sort_keys=True, ensure_ascii=False).encode()
            result["confirmation"] = hashlib.sha256(raw).hexdigest()
            if confirm is not None:
                if confirm != result["confirmation"]:
                    raise ConflictError("Предпросмотр устарел. Повторите проверку распределения.")
                if plan != proposed:
                    save_plan(store, proposed)
                result["saved"] = True
        return result


def selection_data(
    store: Store, selection: Selection, reviewer: Reviewer = "all"
) -> tuple[Corpus, str, SplitPlan, dict[int, int], list[Record]]:
    """Прочитать согласованный корпус и назначения, проверить связи и выбрать записи."""
    with store.locked():
        corpus = store.load()
        token = store.token()
        plan = read_plan(store)
    ensure_valid(corpus, store)
    groups = group_related_families(corpus)
    group_assignments(plan, groups)
    return corpus, token, plan, groups, select_records(corpus, plan, selection, reviewer)


def export_selection(store: Store, selection: Selection, reviewer: Reviewer = "all") -> str:
    """Сформировать модельный JSONL только с input и target выбранных записей."""
    corpus, _, _, _, records = selection_data(store, selection, reviewer)
    selected = corpus.model_copy(update={"records": records})
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in export_examples(selected))
