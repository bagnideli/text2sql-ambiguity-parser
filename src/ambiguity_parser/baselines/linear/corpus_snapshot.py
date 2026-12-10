"""Подготовка воспроизводимой выборки для обучения и оценки бейслайна.

Снимок хранит принятые примеры, эталонные находки, видимый вход и группы
родственных семейств. Из него также можно получить контрастные пары
для проверки реакции парсера на контекст.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import cast

from ambiguity_parser.corpus.export import (
    HistoricalVisibleInput,
    VisibleInput,
    assemble_input,
    quote,
)
from ambiguity_parser.corpus.models import Corpus, Finding
from ambiguity_parser.corpus.service import ensure_valid
from ambiguity_parser.corpus.storage import Store
from ambiguity_parser.evaluation.prediction_validation import parse_prediction_output


@dataclass(frozen=True)
class SnapshotExample:
    """Видимый вход и эталон одной конкретной редакции.

    record_id и revision указывают на запись корпуса. family_id сохраняет исходное
    семейство. group_id объединяет связанные семейства для совместного разбиения.
    visible содержит запрос, схему и контекст. gold хранит Finding с координатами.
    description_profile сохранён для чтения отчётов о прежнем формате входа.
    """

    record_id: int
    revision: int
    family_id: int
    group_id: int
    description_profile: str | None
    visible: VisibleInput | HistoricalVisibleInput
    gold: tuple[Finding, ...]

    def as_json(self) -> dict:
        """Вернуть JSON-совместимый словарь одного примера снимка.

        В словарь входят идентификаторы, готовый вход input и массив
        target. Находки в target представлены цитатами с окружением по контракту
        парсера. Координаты можно восстановить по input.query.
        """
        row = {
            "record_id": self.record_id,
            "revision": self.revision,
            "family_id": self.family_id,
            "group_id": self.group_id,
            "input": self.visible,
            "target": [quote(self.visible["query"], issue) for issue in self.gold],
        }
        if "ddl" not in self.visible:
            row["description_profile"] = self.description_profile
        return row

    def current_input(self) -> VisibleInput:
        """Вернуть вход для обучения либо сообщить, что снимок исторический."""
        if "ddl" not in self.visible:
            raise ValueError(
                f"Запись №{self.record_id} в снимке прежнего формата. "
                "Соберите новый снимок корпуса для обучения."
            )
        return cast(VisibleInput, self.visible)


@dataclass(frozen=True)
class CorpusSnapshot:
    """Принятые примеры и отпечаток состояния корпуса, из которого они собраны.

    examples хранит последовательность SnapshotExample с группами для разбиения.
    corpus_token связывает выгрузку с конкретным состоянием файлов корпуса.
    """

    corpus_token: str
    examples: tuple[SnapshotExample, ...]

    def write(self, path: Path) -> None:
        """Записать снимок в UTF-8 JSON по пути path.

        В файл попадают corpus_token и список примеров с метаданными, входом
        и эталонными цитатами. Родительская папка path должна существовать.
        """
        payload = {
            "corpus_token": self.corpus_token,
            "examples": [example.as_json() for example in self.examples],
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    @classmethod
    def read(cls, path: Path) -> CorpusSnapshot:
        """Загрузить UTF-8 JSON, созданный CorpusSnapshot.write.

        Восстанавливает координаты целевых находок по видимому запросу и цитатам.
        Возвращает CorpusSnapshot. Ошибки разбора эталонной находки приводят
        к ValueError с номером записи.
        """
        data = json.loads(path.read_text(encoding="utf-8"))
        examples = []
        for row in data["examples"]:
            visible = row["input"]
            gold = parse_prediction_output(visible["query"], row["target"])
            if gold.errors:
                raise ValueError(f"Некорректный эталон в снимке для записи {row['record_id']}.")
            examples.append(
                SnapshotExample(
                    row["record_id"],
                    row["revision"],
                    row["family_id"],
                    row["group_id"],
                    row.get("description_profile"),
                    visible,
                    gold.findings,
                )
            )
        return cls(data["corpus_token"], tuple(examples))


def _group_related_families(corpus: Corpus) -> dict[int, int]:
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
    by_reference = {}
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
    inputs = {}
    for record in records:
        if record.metadata.derived_from is not None:
            relative = records_by_id.get(record.metadata.derived_from.record_id)
            if relative is not None:
                merge_groups(record.family_id, relative.family_id)
        visible = assemble_input(record, corpus)
        key = json.dumps(visible, ensure_ascii=False, sort_keys=True)
        previous = inputs.setdefault(key, record.family_id)
        merge_groups(previous, record.family_id)
    return {family_id: group_root(family_id) for family_id in parents}


def capture_approved_snapshot(store: Store) -> CorpusSnapshot:
    """Собрать снимок принятых человеком записей из хранилища store.

    Читает согласованные файлы корпуса и их отпечаток через Store.read, затем
    проверяет прочитанное состояние и вычисляет группы. В итог входят последние
    редакции со статусом approved и последним ревью человека.

    Возвращает CorpusSnapshot с видимым входом и эталоном каждого примера.
    """
    corpus, token = store.read()
    ensure_valid(corpus, store)
    grouped = _group_related_families(corpus)
    approved = [
        record
        for record in corpus.latest()
        if record.metadata.status == "approved"
        and record.metadata.reviews[-1].reviewer_type == "human"
    ]
    examples = []
    for record in approved:
        if record.target is None:
            raise ValueError(f"Нет эталона принятой записи {record.record_id}.")
        examples.append(
            SnapshotExample(
                record.record_id,
                record.revision,
                record.family_id,
                grouped[record.family_id],
                None,
                assemble_input(record, corpus),
                tuple(record.target),
            )
        )
    return CorpusSnapshot(token, tuple(examples))


def _finding_signature(example: SnapshotExample) -> tuple:
    """Вернуть отсортированные границы, классы и виды локализации эталона.

    Так можно сравнить наборы находок двух SnapshotExample без учёта порядка
    и текста пояснений.
    """
    return tuple(
        sorted((item.start, item.end, item.location_kind, item.type) for item in example.gold)
    )


def find_context_contrast_pairs(examples: Sequence[SnapshotExample]) -> tuple[tuple[int, int], ...]:
    """Вернуть пары ID примеров, где смена контекста меняет набор находок.

    examples — записи снимка. Сравниваются все пары с общим family_id, одинаковым
    запросом и одинаковым DDL. Пара входит в результат, если различается список
    сведений и меняется сигнатура находок. Для сохранённых исторических отчётов
    используется прежняя структура входа.
    Возвращает кортеж пар (record_id, record_id) с меньшим ID первым.
    """
    groups = defaultdict(list)
    for item in sorted(examples, key=lambda x: x.record_id):
        visible = item.visible
        current = "ddl" in visible
        schema_text = visible["ddl"] if current else visible["context"]["database"]
        groups[item.family_id, visible["query"], current, schema_text].append(item)
    return tuple(
        (left.record_id, right.record_id)
        for group in groups.values()
        for left, right in combinations(group, 2)
        if left.visible["context"] != right.visible["context"]
        and _finding_signature(left) != _finding_signature(right)
    )
