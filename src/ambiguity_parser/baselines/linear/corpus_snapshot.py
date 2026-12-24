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
from ambiguity_parser.corpus.models import Finding
from ambiguity_parser.corpus.splits.models import Reviewer, SplitPlan
from ambiguity_parser.corpus.splits.service import selection_data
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
        row: dict[str, object] = {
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
    corpus_token связывает выгрузку с состоянием файлов корпуса. split_plan
    фиксирует назначения на момент обучения, reviewer — фильтр по последнему
    принятию. Исторический снимок без назначений доступен только для чтения.
    """

    corpus_token: str
    examples: tuple[SnapshotExample, ...]
    split_plan: SplitPlan | None = None
    reviewer: Reviewer = "all"

    def check_development(self) -> None:
        """Запретить обучение на тесте, смешанных группах и непроверенном снимке."""
        if self.split_plan is None:
            raise ValueError("Для обучения нужен снимок с распределением семейств.")
        seen: set[int] = set()
        groups: dict[int, int] = {}
        for example in self.examples:
            if self.split_plan.assignments.get(example.group_id) == "test":
                raise ValueError(f"Группа №{example.group_id} вне Development.")
            if not self.split_plan.includes(example.family_id, "development"):
                raise ValueError(f"Семейство №{example.family_id} вне Development.")
            if example.record_id in seen:
                raise ValueError(f"Повтор записи №{example.record_id} в снимке.")
            seen.add(example.record_id)
            if groups.setdefault(example.family_id, example.group_id) != example.group_id:
                raise ValueError(f"Семейство №{example.family_id} разделено между группами.")

    def write(self, path: Path) -> None:
        """Записать снимок в UTF-8 JSON по пути path.

        В файл попадают corpus_token и список примеров с метаданными, входом
        и эталонными цитатами. Родительская папка path должна существовать.
        """
        payload = {
            "corpus_token": self.corpus_token,
            "examples": [example.as_json() for example in self.examples],
            "split_plan": self.split_plan.model_dump(mode="json") if self.split_plan else None,
            "reviewer": self.reviewer,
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
        plan = data.get("split_plan")
        if data.get("reviewer", "all") not in ("all", "human", "llm"):
            raise ValueError("В снимке указан неизвестный фильтр принятия.")
        return cls(
            data["corpus_token"],
            tuple(examples),
            SplitPlan.model_validate(plan) if plan is not None else None,
            data.get("reviewer", "all"),
        )


def capture_approved_snapshot(store: Store, *, reviewer: Reviewer = "all") -> CorpusSnapshot:
    """Собрать только принятые примеры Development с планом и текущими группами.

    По умолчанию учитывает все принятия. human и llm фильтруют по последнему
    решению о текущей редакции. Неполное или конфликтующее разбиение блокирует снимок.
    """
    corpus, token, plan, grouped, approved = selection_data(store, "development", reviewer)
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
    return CorpusSnapshot(token, tuple(examples), plan, reviewer)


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
        schema_text = (
            item.current_input()["ddl"]
            if current
            else cast(HistoricalVisibleInput, visible)["context"]["database"]
        )
        groups[item.family_id, visible["query"], current, schema_text].append(item)
    return tuple(
        (left.record_id, right.record_id)
        for group in groups.values()
        for left, right in combinations(group, 2)
        if left.visible["context"] != right.visible["context"]
        and _finding_signature(left) != _finding_signature(right)
    )
