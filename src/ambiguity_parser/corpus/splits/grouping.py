"""Единое определение родственных групп для разбиения и фолдов."""

import json
from collections import defaultdict

from ..export import assemble_input
from ..models import Corpus


def group_related_families(corpus: Corpus) -> dict[int, int]:
    """Построить отображение family_id в общую группу для разбиения.

    Для последних редакций corpus связывает семейства по подтверждённым исходным
    ситуациям, derived_from и полностью одинаковому видимому входу. Подтверждённая
    ссылка только на схему исключается. Возвращает ID группы для каждого семейства.
    """
    parents = {family.family_id: family.family_id for family in corpus.families}

    def group_root(family_id: int) -> int:
        """Найти корень группы по family_id, сокращая путь в parents."""
        while parents[family_id] != family_id:
            parents[family_id] = parents[parents[family_id]]
            family_id = parents[family_id]
        return family_id

    def merge_groups(left: int, right: int) -> None:
        """Объединить группы двух семейств, выбрав меньший ID корня."""
        a, b = sorted((group_root(left), group_root(right)))
        parents[b] = a

    records = corpus.latest()
    uses: dict[tuple[int, int], set[str]] = defaultdict(set)
    for record in records:
        for use in record.metadata.source_uses:
            uses[record.family_id, use.ref_id].update(use.used_for)
    by_reference: dict[tuple[object, ...], int] = {}
    for family in corpus.families:
        for ref in family.references:
            if (
                ref.relation_status != "confirmed"
                or ref.locator.field in ("db_id", "database_id")
                or uses[family.family_id, ref.ref_id] == {"schema"}
            ):
                continue
            key = (
                ref.source_id,
                ref.file,
                ref.locator.kind,
                ref.locator.field,
                ref.locator.value,
                tuple(ref.locator.path),
            )
            previous = by_reference.setdefault(key, family.family_id)
            merge_groups(previous, family.family_id)

    records_by_id = {record.record_id: record for record in records}
    inputs: dict[str, int] = {}
    for record in records:
        if record.metadata.derived_from is not None:
            relative = records_by_id.get(record.metadata.derived_from.record_id)
            if relative is not None:
                merge_groups(record.family_id, relative.family_id)
        visible = assemble_input(record, corpus)
        input_key = json.dumps(visible, ensure_ascii=False, sort_keys=True)
        previous = inputs.setdefault(input_key, record.family_id)
        merge_groups(previous, record.family_id)
    return {family_id: group_root(family_id) for family_id in parents}
