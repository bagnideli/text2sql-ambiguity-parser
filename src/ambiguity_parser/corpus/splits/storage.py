"""Хранение разбиения рядом с корпусом. Все операции выполняются под Store.locked."""

import json
from pathlib import Path

from ..storage import Store, atomic_write
from .models import SplitPlan


def read_plan(store: Store) -> SplitPlan:
    """Прочитать назначения. Только отсутствующий файл означает первое разбиение."""
    path = store.paths.corpus / "splits.json"
    if not path.exists():
        return SplitPlan(assignments={})
    return SplitPlan.model_validate_json(path.read_bytes(), strict=True)


def save_plan(store: Store, plan: SplitPlan) -> None:
    """Атомарно записать проверенное разбиение без изменения редакций и реестров."""
    atomic_write(
        store.paths.corpus / "splits.json", (plan.model_dump_json(indent=2) + "\n").encode()
    )


def batch_names(directory: Path) -> dict[int, str]:
    """Восстановить партию по ID первых редакций в соседнем каталоге batches.

    При переносе без партий статистика покажет неизвестное происхождение.
    Дополнительные поля партии и исторические форматы входа не используются.
    """
    names: dict[int, str] = {}
    for path in sorted(directory.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            continue
        rows = data.get("records")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if (
                isinstance(row, dict)
                and row.get("revision") == 1
                and isinstance(row.get("record_id"), int)
            ):
                key = row["record_id"]
                if names.setdefault(key, path.stem) != path.stem:
                    names[key] = "несколько партий"
    return names
